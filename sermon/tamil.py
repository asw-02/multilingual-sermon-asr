"""Tamil backends for archive jobs. Configuration is per job, never process-global."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from indic.v11_worker import HASHES

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"v11":"IndicConformer V11 E3 · Sermon Only",
          "whisper":"Whisper"}


def v11_root():
    return Path(os.getenv("SERMON_V11_DIR",ROOT/".models/indic-v11-sermon")).resolve()


def installed():
    root = v11_root()
    return all((root/name).is_file() for name in HASHES)


def options(models):
    result = {}
    if installed():
        result["v11"] = LABELS["v11"]
    checkpoint = Path(os.getenv("INDIC_CHECKPOINT",models/"indic-v8.nemo"))
    if checkpoint.is_file():
        result["checkpoint"] = "IndicConformer · "+checkpoint.stem
    result["whisper"] = LABELS["whisper"]
    return result


def selection(models, requested=None):
    choices = options(models)
    preferred = os.getenv("SERMON_TAMIL")
    if os.getenv("INDIC_CHECKPOINT") and "checkpoint" in choices and not preferred:
        preferred = "checkpoint"
    selected = requested if requested is not None else (preferred or next(iter(choices)))
    if selected not in choices:
        raise ValueError("Tamil model is unavailable")
    return selected,choices


def worker_command(root):
    private = root/"venv"/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    python = str(private) if private.is_file() else sys.executable
    return [python,"-X","utf8","-u",str(ROOT/"indic/v11_worker.py"),str(root)]


def receive(proc):
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("V11 worker stopped. Check model files, decoder and Python dependencies.")
    return json.loads(line)


def run_batch(proc, path, clips, progress):
    np.savez(path,*clips)
    proc.stdin.write(json.dumps(str(path))+"\n")
    proc.stdin.flush()
    while True:
        reply = receive(proc)
        if "progress" in reply:
            progress(reply["progress"])
        else:
            results = reply["results"]
            if len(results)!=len(clips):
                raise ValueError("Incomplete V11 batch")
            return results


def transcribe_v11(audio, rows, progress):
    from .speech import clip, needs_retry, apply_retry, RATE
    if not rows:
        return
    root = v11_root()
    progress(58,"IndicConformer V11 E3 · Sermon Only")
    with tempfile.TemporaryDirectory() as tmp, subprocess.Popen(
            worker_command(root),stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            text=True,encoding="utf8",env={**os.environ,"HF_HUB_OFFLINE":"1"}) as proc:
        try:
            device = receive(proc)["device"]
            path = Path(tmp)/"batch.npz"
            for offset in range(0,len(rows),256):
                group = rows[offset:offset+256]
                clips = [clip(audio,r) for r in group]
                def update(i):
                    progress(59+int(15*(offset+i)/len(rows)),
                             f"V11 E3 · {device.upper()} · {offset+i}/{len(rows)}")
                first = run_batch(proc,path,clips,update)
                retry = []
                for r,a,decoded in zip(group,clips,first,strict=True):
                    r.update(decoded,device=device)
                    if len(a) <= 472000 and needs_retry(r,a):
                        retry.append((r,np.pad(a,RATE//4),len(a)))
                if retry:
                    follow = run_batch(proc,path,[a for _,a,_ in retry],
                                       lambda i:progress(59+int(15*(offset+len(group))/len(rows)),
                                                         f"V11 E3 · ↻ {i}/{len(retry)}"))
                    for (r,_,samples),decoded in zip(retry,follow,strict=True):
                        r["retry_decoder"] = decoded["decoder"]
                        apply_retry(r,samples,decoded["text"],decoded["starts"])
                        if "first_pass" in r:
                            r["decoder"] = decoded["decoder"]
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
