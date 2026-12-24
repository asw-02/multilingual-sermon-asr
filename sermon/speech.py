"""Local speech processing. Internal positions are 16 kHz sample offsets."""
import gc
import logging
import os
import subprocess
from pathlib import Path
from . import voices

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / ".models"
RATE = 16000


def decode(path):
    # No playlist or external URL resolution from uploaded media.
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "pipe",
           "-i", "pipe:0", "-vn", "-t", "10801", "-ac", "1", "-ar", str(RATE),
           "-f", "s16le", "-"]
    with path.open("rb") as f:
        p = subprocess.run(cmd, stdin=f, capture_output=True, timeout=300)
    if p.returncode or not p.stdout:
        raise ValueError("No readable audio. Try WAV, MP3 or FLAC.")
    if len(p.stdout) > 10800 * RATE * 2:
        raise ValueError("The maximum duration is three hours per file.")
    return np.frombuffer(p.stdout, "<i2").astype("float32") / 32768


_cudnn_handles = {}


def _whisper_device():
    device = os.getenv("SERMON_DEVICE", "cpu")
    directory = os.getenv("SERMON_CUDNN_DIR")
    if os.name == "nt" and device == "cuda" and directory and directory not in _cudnn_handles:
        # CTranslate2 can abort the process on delayed cuDNN load failures.
        import ctypes
        try:
            handle = os.add_dll_directory(directory)
            libs = [ctypes.WinDLL(str(Path(directory) / f"cudnn{part}64_9.dll"))
                    for part in ("", "_ops", "_cnn", "_graph")]
            _cudnn_handles[directory] = (handle, libs)
        except OSError:
            logging.warning("cuDNN unavailable. Running Whisper on CPU.", exc_info=True)
            return "cpu"
    return device


def whisper(name):
    device = _whisper_device()
    from faster_whisper import WhisperModel
    cache = MODELS / ("models--Systran--faster-whisper-" + name) / "snapshots"
    local = next(cache.glob("*/model.bin"), None)
    return WhisperModel(str(local.parent) if local else name, device=device,
                        compute_type="int8" if device == "cpu" else "int8_float16",
                        cpu_threads=4, local_files_only=True)


def language_scores(x, spans, progress):
    model = whisper(os.getenv("SERMON_LID", "small"))
    scores = []
    for i in range(0, len(spans), 6):
        group = spans[i:i+6]
        feats = [model.feature_extractor(x[a:b], padding=0) for a,b in group]
        width = min(3000, max(f.shape[-1] for f in feats) + 100)
        batch = np.stack([np.pad(f, ((0,0),(0,width-f.shape[-1]))) for f in feats])
        for (a,b),result in zip(group,model.model.detect_language(model.encode(batch))):
            probs = dict(result)
            pair = [probs.get("<|ta|>", 0.), probs.get("<|de|>", 0.)]
            if len(spans)<25 and max(pair)<.65:
                # Short recordings may not have enough anchors for a voice profile.
                full = dict(model.detect_language(audio=x[a:b])[2])
                extra = [full.get("ta",0.),full.get("de",0.)]
                if max(extra)>max(pair):
                    pair = extra
            scores.append(pair)
        progress(6 + int(16*(i+len(group))/len(spans)), "Detecting languages")
    return np.asarray(scores)


def speaker_features(x, spans):
    """WeSpeaker log Mel features, 25 ms windows with 10 ms stride."""
    path = MODELS / "wespeaker.onnx"
    if not path.exists():
        return None
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    providers=["CPUExecutionProvider"]
    if os.getenv("SERMON_DEVICE")=="cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(0,"CUDAExecutionProvider")
    net = ort.InferenceSession(str(path), opts, providers=providers)
    mel = lambda hz: 1127*np.log1p(hz/700)
    points = np.linspace(mel(20), mel(8000), 82)
    filters = np.maximum(0, 1-abs(mel(np.arange(257)*RATE/512)[:,None]-points[1:-1])/
                         (points[1]-points[0])).astype("float32")
    vectors = np.empty((len(spans),256),dtype="float32")
    pending = {}
    def flush(group):
        indices,features=zip(*group)
        v=net.run(None,{"input_features":np.stack(features)})[0]
        vectors[list(indices)]=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
        group.clear()
    for i,(a,b) in enumerate(spans):
        frames = np.lib.stride_tricks.sliding_window_view(x[a:b],400)[::160]*32768
        frames -= frames.mean(1,keepdims=True)
        frames[:,1:] -= .97*frames[:,:-1]
        frames[:,0] *= .03
        power = abs(np.fft.rfft(frames*np.hamming(400),512))**2
        f = np.log(np.maximum(power.astype("float32") @ filters,1e-7))
        group=pending.setdefault(len(f),[])
        group.append((i,f-f.mean(0)))
        if len(group)>=12:
            flush(group)
    for group in pending.values():
        if group:
            flush(group)
    return vectors


def dense_windows(spans):
    for i,(a,b) in enumerate(spans):
        if b-a >= 1.65*RATE:
            width = round((1.2 if b-a >= 2*RATE else .85)*RATE)
            count = 1+int(np.ceil((b-a-width)/(.30*RATE)))
            for t in np.linspace(a,b-width,count,dtype=int):
                yield i,int(t),int(t)+width


def voice_windows(spans):
    width = int(1.5*RATE)
    for i,(a,b) in enumerate(spans):
        if b-a < 2.4*RATE:
            continue
        n = 1+int(np.ceil((b-a-width)/(.6*RATE)))
        for start in np.linspace(a,b-width,n,dtype=int):
            yield (i,int(start),int(start)+width)


def prototypes(spans, scores, vectors):
    # Derive a voice prototype for each language only from clear, long turns.
    anchors = [np.array([b-a >= 2*RATE for a,b in spans]) & (scores[:,j]>.75)
               for j in range(2)]
    if vectors is not None and all(mask.sum() >= 2 for mask in anchors):
        centers = np.stack([vectors[m].mean(0) for m in anchors])
        centers /= np.maximum(1e-8,np.linalg.norm(centers,axis=1,keepdims=True))
        if centers[0] @ centers[1] < .8:
            return centers
    return None


def voice_cuts(x, a, b, windows):
    """Interpolate speaker crossings, then move cuts to quiet 60 ms valleys."""
    strong = [(t,d) for t,d in windows if abs(d) >= .18]
    cuts = []
    for k,((left,u),(right,v)) in enumerate(zip(strong,strong[1:])):
        if u*v >= 0 or right-left > 2.2*RATE:
            continue
        # Ignore isolated excursions except at the ends of the speech interval.
        if k and strong[k-1][1]*u<0 and abs(u)<.38:
            continue
        if k+2<len(strong) and strong[k+2][1]*v<0 and abs(v)<.38:
            continue
        guess = int(left+(right-left)*u/(u-v))
        lo=max((cuts[-1] if cuts else a)+int(.65*RATE),guess-int(.47*RATE))
        hi=min(b-int(.65*RATE),guess+int(.47*RATE))
        if hi<=lo:
            continue
        indices = np.arange(lo,hi,160)
        energy = np.array([np.mean(x[t-480:t+480]**2) for t in indices])
        cost = np.log(energy+1e-8) + ((indices-guess)/(.31*RATE))**2
        cuts.append(int(indices[cost.argmin()]))
    return cuts


def refine(x,spans,centers,windows,features):
    tracks = [[] for _ in spans]
    for (i,start,end),pair in zip(windows,features @ centers.T):
        if max(pair)>.32:
            tracks[i].append(((start+end)//2,float(pair[0]-pair[1])))
    output = []
    for (a,b),track in zip(spans,tracks):
        boundaries = [a,*voice_cuts(x,a,b,track),b]
        output.extend(zip(boundaries,boundaries[1:]))
    return output


def assign(spans, scores, vectors, centers=None, audio=None, profiles=None):
    from .routing import windows, resolve, turns
    if centers is None:
        centers = prototypes(spans,scores,vectors)
    affinity = vectors @ centers.T if centers is not None else None
    if profiles is not None:
        speakers, affinity = voices.evidence(vectors,profiles,spans,scores,RATE)
    context = {}
    if audio is not None:
        candidates = dict(windows(spans, scores, affinity, RATE))
        if candidates:
            model = whisper(os.getenv("SERMON_WHISPER", "large-v3"))
            unique = list(dict.fromkeys(candidates.values()))
            lookup = {}
            for offset in range(0,len(unique),4):
                group = unique[offset:offset+4]
                feats = np.stack([model.feature_extractor(audio[a:b], padding=30*RATE)[:,:3000] for a,b in group])
                for span, result in zip(group,model.model.detect_language(model.encode(feats))):
                    probs = dict(result)
                    lookup[span] = [probs.get("<|ta|>",0.),probs.get("<|de|>",0.)]
            context = {i:lookup[span] for i,span in candidates.items()}
    parts = resolve(spans, scores, affinity, context, RATE)
    if profiles is not None:
        for part,speaker in zip(parts,speakers):
            part["speaker"] = None if part["decision"]=="confirmed" else speaker
    return turns(parts)


def rescore(x, spans, scores, vectors, updated):
    index = {span:i for i,span in enumerate(spans)}
    extra = [s for s in updated if s not in index]
    if not extra:
        return spans,scores,vectors
    index.update({s:len(spans)+i for i,s in enumerate(extra)})
    order = [index[s] for s in updated]
    scores = np.vstack([scores,language_scores(x,extra,lambda *_:None)])[order]
    if vectors is not None:
        vectors = np.vstack([vectors,speaker_features(x,extra)])[order]
    return updated,scores,vectors


def rapid_switches(x, spans, scores, vectors, centers):
    """Check mixed voice embeddings again at 250 ms intervals."""
    if centers is None:
        return spans,scores,vectors
    width = int(1.1*RATE)
    windows = [(i,t,t+width) for i,((a,b),v) in enumerate(zip(spans,vectors@centers.T))
               if b-a >= 3.5*RATE and max(v)>.38 and abs(v[0]-v[1])<.17
               for t in range(a,b-width+1,RATE//4)]
    if not windows:
        return spans,scores,vectors
    features = speaker_features(x,[(a,b) for _,a,b in windows])
    refined = refine(x,spans,centers,windows,features)
    return rescore(x,spans,scores,vectors,refined)


def recover_gaps(x, spans, scores, vectors, centers, profiles=None):
    """Retry long internal gaps with a fresh VAD state for quiet, distant readers."""
    from faster_whisper.vad import get_speech_timestamps, VadOptions
    options = VadOptions(threshold=.25, neg_threshold=.125, min_speech_duration_ms=350,
                         min_silence_duration_ms=420, speech_pad_ms=100, max_speech_duration_s=12)
    extra = []
    for (_,a),(b,_) in zip(spans, spans[1:]):
        if b-a < 1.2*RATE:
            continue
        for part in get_speech_timestamps(x[a:b], options):
            start, end = a+int(part["start"]), a+int(part["end"])
            if end-start >= .4*RATE:
                extra.append((start,end))
    spans,scores,vectors = rescore(x,spans,scores,vectors,sorted(spans+extra))
    if profiles is None:
        spans,scores,vectors = rapid_switches(x,spans,scores,vectors,centers)
    return assign(spans,scores,vectors,centers,x,profiles)


def segment(x, progress):
    from faster_whisper.vad import get_speech_timestamps, VadOptions
    vad = VadOptions(min_speech_duration_ms=230,min_silence_duration_ms=210,
                     speech_pad_ms=100,max_speech_duration_s=12)
    spans = [(int(s["start"]),int(s["end"])) for s in get_speech_timestamps(x,vad)]
    if not spans:
        raise ValueError("No speech detected.")
    scores = language_scores(x, spans, progress)
    progress(23,"Comparing speakers")
    vectors=speaker_features(x,spans)
    centers=prototypes(spans,scores,vectors)
    profiles=voices.profiles(spans,scores,vectors,RATE)
    if profiles is not None or centers is not None:
        windows=list(dense_windows(spans) if profiles is not None else voice_windows(spans))
        if windows:
            progress(24,"Finding speaker changes within segments")
            features=speaker_features(x,[(a,b) for _,a,b in windows])
            refined = (voices.changes(x,spans,windows,features,profiles[0],RATE)
                       if profiles is not None else refine(x,spans,centers,windows,features))
            if len(refined)>len(spans):
                progress(26,"Checking language at new boundaries")
                spans,scores,vectors = rescore(x,spans,scores,vectors,refined)
    progress(27,"Checking quiet speech, rapid turns and context")
    return recover_gaps(x,spans,scores,vectors,centers,profiles)


def clip(x,r):
    return x[round(r["start"]*RATE):round(r["end"]*RATE)]


def vocabulary():
    import json
    from .analysis import NAMES
    terms = json.loads(Path(__file__).with_name("vocabulary.json").read_text("utf8"))
    pairs = list(NAMES.values()) + terms["names"]
    return terms, pairs


def decode_whisper(model, audio, lang, terms, pairs, history):
    options = {}
    if os.getenv("SERMON_VOCAB", "1") != "0":
        index = int(lang=="ta")
        recent = " ".join(history[-5:]).casefold()
        active = [pair[index] for pair in pairs if pair[index].casefold() in recent]
        options["hotwords"] = ", ".join(active[-4:] + terms[lang][:8])
        if lang == "de":
            options["initial_prompt"] = "Eine christliche Predigt mit Bibelzitaten."
    parts, _ = model.transcribe(audio, language=lang, beam_size=5,
                              condition_on_previous_text=False, temperature=0,
                              word_timestamps=True, repetition_penalty=1.1, **options)
    parts = list(parts)
    text = " ".join(p.text.strip() for p in parts).strip()
    words = [w for p in parts for w in (p.words or []) if w.word.strip()]
    starts = [w.start for w in words]
    if [w.word.strip() for w in words] != text.split():
        starts = []
    return text, starts


def parakeet():
    import onnx_asr
    import onnxruntime as rt
    options = rt.SessionOptions()
    options.intra_op_num_threads = 4
    return onnx_asr.load_model(path=MODELS/"parakeet-v3",quantization="int8",
                               sess_options=options,providers=["CPUExecutionProvider"]).with_timestamps()


def decode_parakeet(model, audio):
    result = model.recognize(audio)
    times = [round(t,3) for i,(piece,t) in enumerate(zip(result.tokens or [],result.timestamps or []))
             if i==0 or piece.startswith(" ")]
    text = result.text.strip()
    return text, times if len(times)==len(text.split()) else []


def needs_retry(row, audio):
    return not row["text"] or len(audio) <= (3 if row["review"] else 1.5)*RATE


def recheck(row, audio, decode_again):
    """Retry a weak short clip with silence at both edges, never another voice."""
    if needs_retry(row,audio):
        apply_retry(row,len(audio),*decode_again(np.pad(audio,RATE//4)))


def apply_retry(row, samples, text, times):
    row["rechecked"] = True
    if text and not row["text"]:
        row["first_pass"] = ""
        row.update(text=text, starts=[round(max(0,min(t-.25,samples/RATE)),3) for t in times],
                   review=True)
    elif text and text != row["text"]:
        row.update(alternative=text,review=True)


def transcribe(x, rows, progress, indic, backend=None, tamil_backend=None):
    prefer = (backend or os.getenv("SERMON_GERMAN","parakeet"))=="parakeet"
    items = [r for r in rows if r["lang"]=="de" or not indic]
    model = german = None
    if prefer and any(r["lang"]=="de" for r in items):
        try:
            german = parakeet()
        except Exception:
            logging.exception("Parakeet unavailable. Switching to Whisper for this recording.")
    terms, pairs = vocabulary()
    history = {"de": [], "ta": []}
    for i,r in enumerate(items):
        lang = r["lang"]
        alternate = german is not None and lang=="de"
        engine = "Parakeet" if alternate else "Whisper"
        progress(28+int(30*i/len(items)),f"{engine} · {i+1}/{len(items)}")
        previous = history[lang]
        audio = clip(x,r)
        if alternate:
            candidate = r.copy()
            try:
                candidate["text"], candidate["starts"] = decode_parakeet(german, audio)
                recheck(candidate, audio, lambda padded: decode_parakeet(german,padded))
            except Exception:
                logging.exception("Parakeet failed. Switching to Whisper for this recording.")
                german = None
            else:
                if candidate["text"].strip():
                    r.update(candidate,asr_engine="parakeet")
                    previous.append(r["text"])
                    continue
        if model is None:
            model = whisper(os.getenv("SERMON_WHISPER","large-v3"))
        if lang=="de":
            r["asr_engine"] = "whisper"
        r["text"], r["starts"] = decode_whisper(model, audio, lang, terms, pairs, previous)
        recheck(r, audio, lambda padded: decode_whisper(model,padded,lang,terms,pairs,previous))
        previous.append(r["text"])
    del model, german
    gc.collect()
    tamil = [r for r in rows if r["lang"]=="ta"]
    if tamil and indic and tamil_backend=="v11":
        from .tamil import transcribe_v11
        transcribe_v11(x,tamil,progress)
    elif tamil and indic:
        from app import IndicConformer
        progress(58,"Starting IndicConformer")
        os.environ.setdefault("INDIC_CHECKPOINT",str(MODELS/"indic-v8.nemo"))
        worker = IndicConformer()
        try:
            for i,r in enumerate(tamil):
                progress(59+int(16*i/len(tamil)),f"IndicConformer · {i+1}/{len(tamil)}")
                r["text"] = worker.transcribe(clip(x,r)).strip()
                r["starts"] = worker.word_starts
                recheck(r, clip(x,r), lambda padded: (worker.transcribe(padded).strip(),worker.word_starts))
        finally:
            worker.close()
    for r in rows:
        r["raw"] = r["text"]
        r["review"] |= not bool(r["text"])
