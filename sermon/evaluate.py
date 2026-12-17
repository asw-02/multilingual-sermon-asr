"""Check routing against existing aligned Tamil words, optionally German ASR probes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def generate_probes(source,target):
    """German control windows on a regular grid, unrelated to proposed boundaries."""
    import os
    from .speech import decode, language_scores, RATE
    x=decode(next(source.glob("source.*")))
    spans=[(a,a+RATE*2) for a in range(0,len(x)-2*RATE,2*RATE)]
    previous=os.environ.get("SERMON_LID")
    try:
        os.environ["SERMON_LID"]="large-v3"
        scores=language_scores(x,spans,lambda *_:None)
    finally:
        if previous is None:
            del os.environ["SERMON_LID"]
        else:
            os.environ["SERMON_LID"]=previous
    np.savez(target,spans=spans,scores=scores)


def metrics(rows, duration, tamil, german=()):
    # Millisecond timeline. Silence/unassigned remains 0 in both runs.
    timeline=np.zeros(duration,dtype=np.uint8)
    previous=0
    for r in rows:
        a,b=round(r["start"]*1000),round(r["end"]*1000)
        if not previous<=a<b<=duration:
            raise ValueError(f"Invalid interval {a}–{b} ms after {previous} ms")
        timeline[a:b]={"ta":1,"de":2}[r["lang"]]
        previous=b
    report={"segments":len(rows),"review":sum(r["review"] for r in rows)}
    for k,i in (("ta",1),("de",2)):
        report[k+"_seconds"]=int(np.sum(timeline==i))/1000
        report[k+"_segments"]=sum(r["lang"]==k for r in rows)
    for key,intervals in [("tamil",tamil),("german_probes",german)]:
        mask=np.zeros(duration,dtype=bool)
        for a,b in intervals:
            mask[a:b]=True
        if not mask.any():
            continue
        dist=np.bincount(timeline[mask],minlength=3)
        report[key]={k:int(n)/1000 for k,n in zip(("unassigned","ta","de"),dist)}
        report[key]["total_seconds"]=int(dist.sum())/1000
    return report


def compare(before,after,source,probes=None):
    def fingerprint(folder):
        return hashlib.sha256(next(folder.glob("source.*")).read_bytes()).hexdigest()
    if fingerprint(before)!=fingerprint(after):
        raise ValueError("Audio differs")
    duration=round(json.loads((before/"result.json").read_text(encoding="utf8"))["duration"]*1000)
    words=[(a,b) for r in lines(source/"candidate.jsonl") for a,b,_ in r["word_spans"]]
    german=[]
    if probes:
        # Keep high-confidence German clips away from all aligned Tamil speech.
        dataset=np.load(probes)
        blocked=np.zeros(duration,dtype=bool)
        for r in lines(source/"transcript.jsonl"):
            a=r.get("aligned_start_ms") or r["start_ms"]
            b=r.get("aligned_end_ms") or r["end_ms"]
            blocked[max(0,a-400):b+400]=True
        for (start,end),(_,de) in zip(dataset["spans"],dataset["scores"]):
            if de>=.97 and end-start>=16000:
                for a in range(int(start//16)+200,int(end//16)-200,100):
                    if not blocked[a:a+100].any():
                        german.append((a,a+100))
    out={"sha256":fingerprint(before),"reference_words":len(words)}
    for label,d in [("before",before),("after",after)]:
        rows=json.loads((d/"segments.json").read_text(encoding="utf8"))
        out[label]=metrics(rows,duration,words,german)
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ["before","after","source"]:
        parser.add_argument(key,type=Path)
    parser.add_argument("--probes",type=Path)
    args=parser.parse_args()
    if args.probes and not args.probes.exists():
        if args.probes.suffix!=".npz":
            parser.error("--probes requires a .npz path")
        generate_probes(args.before,args.probes)
    print(json.dumps(compare(**vars(args)),indent=2))
