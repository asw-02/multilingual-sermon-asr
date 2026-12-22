"""V11 E3 Sermon Only with the pinned Hugging Face decoder and word alignment."""
import hashlib
import json
import os
from pathlib import Path
import sys
import unicodedata

import numpy as np

if __package__:
    from .alignment import word_starts
else:
    from alignment import word_starts

HASHES = {
    "model.onnx": "d5bf25ea64a366a608fa41662bad7cc806552fc8b60e8d057561836e86f2222a",
    "tokenizer.model": "c5ecae28fd2727fd2817070af26ace86b25bb98b9282bc255a8383a9fe8954f9",
    "decoder/model.arpa": "80a5a7983fc219093f8b834e57761481e1755a6e41b5e19b8969ebe64e887070",
    "portable_beam.py": "5aa5c8eea28f7d6c8f0804d00c6f67947d4a2d4a6a2d24265e9edf92baa598d5",
}

def normalize(text):
    out = []
    for c in unicodedata.normalize("NFC", text.casefold()):
        kind = unicodedata.category(c)
        if kind == "Cf":
            continue
        if kind == "Nd":
            c = str(unicodedata.decimal(c))
        out.append(" " if kind[0] in "PS" else c)
    return " ".join("".join(out).split())


def session(root):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    gpu = os.getenv("SERMON_DEVICE","cpu") == "cuda"
    providers = ["CPUExecutionProvider"]
    if gpu and "CUDAExecutionProvider" in ort.get_available_providers():
        if os.name=="nt" and hasattr(ort,"preload_dlls"):
            ort.preload_dlls()
        providers.insert(0,"CUDAExecutionProvider")
    net = ort.InferenceSession(str(root/"model.onnx"),sess_options=opts,providers=providers)
    return net, "cuda" if "CUDAExecutionProvider" in net.get_providers() else "cpu"


class Tokenizer:
    def __init__(self, path):
        import sentencepiece
        self.tok = sentencepiece.SentencePieceProcessor(model_proto=path.read_bytes())

    def ids_to_text(self, ids):
        return normalize(self.tok.decode(ids))


def infer(net, tokenizer, directory, clips, progress):
    scores = []
    for i, audio in enumerate(clips):
        if audio.ndim != 1 or not 1600 <= len(audio) <= 480000 or not np.isfinite(audio).all():
            raise ValueError("V11 needs 0.1–30 seconds of mono 16 kHz audio")
        z = net.run(None,{"audio":audio[None]})[0][0]
        if z.ndim!=2 or z.shape[1]!=257 or not 0<len(z)<5000 or not np.isfinite(z).all():
            raise ValueError("Invalid CTC frames")
        scores.append(z)
        progress(i+1)
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location("sermon_beam", directory.parent / "portable_beam.py")
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    results = []
    for audio, z in zip(clips, scores, strict=True):
        ids = mod.decode(z)
        results.append(dict(text=tokenizer.ids_to_text(ids), decoder="sermon",
                            starts=word_starts(z, ids, tokenizer, len(audio))))
    return results


def main():
    root = Path(sys.argv[1]).resolve()
    for name,expected in HASHES.items():
        with (root/name).open("rb") as file:
            if hashlib.file_digest(file,"sha256").hexdigest()!=expected:
                raise RuntimeError(f"V11 E3 checksum mismatch: {name}")
    from contextlib import redirect_stdout
    with redirect_stdout(sys.stderr):
        net, device = session(root)
    tok = Tokenizer(root/"tokenizer.model")
    def send(data):
        print(json.dumps(data),flush=True)
    send(dict(device=device))
    for line in sys.stdin:
        path = Path(json.loads(line))
        with np.load(path,allow_pickle=False) as archive:
            clips = [archive[k] for k in archive.files]
        send(dict(results=infer(net,tok,root/"decoder",clips,lambda i:send(dict(progress=i)))))


if __name__=="__main__":
    main()
