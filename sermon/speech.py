"""Local speech processing. Internal positions are 16 kHz sample offsets."""
import gc
import os
import subprocess
from pathlib import Path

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


def whisper(name):
    from faster_whisper import WhisperModel
    device = os.getenv("SERMON_DEVICE", "cpu")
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


def assign(spans, scores, vectors, centers=None):
    if centers is None:
        centers = prototypes(spans,scores,vectors)
    affinity = vectors @ centers.T if centers is not None else None
    rows = []
    for i,(a,b) in enumerate(spans):
        p = scores[i]
        j = int(p.argmax())
        voice = None
        if affinity is not None and abs(np.diff(affinity[i])[0]) > .12 and affinity[i].max() > .25:
            voice = int(affinity[i].argmax())
        conflict = voice is not None and voice != j
        if conflict and p[j] < .8:
            j = voice
        lang = ("ta","de")[j]
        reliable_voice = (voice is not None and affinity[i,voice]>.53
                          and abs(affinity[i,0]-affinity[i,1])>.30)
        flag = bool((conflict and p[1-j]>.2) or (p[j]<.60 and not reliable_voice)
                    or (conflict and voice!=j))
        speaker = None if voice is None else ("A","B")[voice]
        if (rows and rows[-1]["lang"] == lang and a-rows[-1]["b"] < RATE*.65
                and b-rows[-1]["a"] < 18*RATE and rows[-1]["speaker"] == speaker):
            rows[-1].update(b=b, review=rows[-1]["review"] or flag,
                            confidence=min(rows[-1]["confidence"], round(float(p[j]),3)))
        else:
            rows.append(dict(a=a,b=b,lang=lang,speaker=speaker,review=flag,
                             confidence=round(float(p[j]),3)))
    for i,row in enumerate(rows):
        row["review"] |= bool(row["b"]-row["a"] < RATE)
        row.update(id=i+1,start=round(row.pop("a")/RATE,3),end=round(row.pop("b")/RATE,3))
    return rows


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
    if centers is not None:
        windows=list(voice_windows(spans))
        if windows:
            progress(24,"Finding speaker changes within segments")
            features=speaker_features(x,[(a,b) for _,a,b in windows])
            refined=refine(x,spans,centers,windows,features)
            if len(refined)>len(spans):
                progress(26,"Checking language at new boundaries")
                index={s:i for i,s in enumerate(spans)}
                extra=[s for s in refined if s not in index]
                index.update({s:len(spans)+i for i,s in enumerate(extra)})
                order=[index[s] for s in refined]
                scores=np.vstack([scores,language_scores(x,extra,lambda *_:None)])[order]
                vectors=np.vstack([vectors,speaker_features(x,extra)])[order]
                spans=refined
    return assign(spans,scores,vectors,centers)


def clip(x,r):
    return x[round(r["start"]*RATE):round(r["end"]*RATE)]


def transcribe(x, rows, progress, indic):
    model = whisper(os.getenv("SERMON_WHISPER","large-v3"))
    items = [r for r in rows if r["lang"]=="de" or not indic]
    for i,r in enumerate(items):
        progress(28+int(30*i/len(items)),f"Whisper · {i+1}/{len(items)}")
        parts,_ = model.transcribe(clip(x,r), language=r["lang"], beam_size=3,
                                   condition_on_previous_text=False,temperature=0,
                                   without_timestamps=True, repetition_penalty=1.1)
        r["text"] = " ".join(p.text.strip() for p in parts).strip()
    del model
    gc.collect()
    tamil = [r for r in rows if r["lang"]=="ta"]
    if tamil and indic:
        from app import IndicConformer
        progress(58,"Starting IndicConformer")
        worker = IndicConformer()
        try:
            for i,r in enumerate(tamil):
                progress(59+int(16*i/len(tamil)),f"IndicConformer · {i+1}/{len(tamil)}")
                r["text"] = worker.transcribe(clip(x,r)).strip()
        finally:
            worker.close()
    for r in rows:
        r["raw"] = r["text"]
        r["review"] |= not bool(r["text"])
