"""Cadence-Fast inference. Only insert marks at existing word boundaries."""
import sys
import re
from .speech import MODELS
from .sentences import groups


def restore(text, offsets, labels):
    marks = {1:".", 2:",", 3:"?", 7:"!", 14:":"}
    by_end = {end: marks.get(label,"") for (_,end),label in zip(offsets,labels)}
    return re.sub(r"\S+",lambda m: m[0]+by_end.get(m.end(),""),text)


def punctuate(rows, progress):
    if sys.platform != "win32":
        return _punctuate(rows,progress)
    # Isolate CPU PyTorch from the GPU libraries loaded for ASR on Windows.
    import json
    import subprocess
    progress(76, "Cadence-Fast")
    output = subprocess.run([sys.executable,"-X","utf8","-m","sermon.punctuation"],
                            input=json.dumps(rows),encoding="utf8",stdout=subprocess.PIPE,
                            check=True,timeout=1800)
    restored = json.loads(output.stdout)
    for row,marked in zip(rows,restored,strict=True):
        row.update(marked)
    progress(82, "Cadence-Fast")


def _punctuate(rows, progress):
    if (MODELS/"cadence-runtime").exists():
        sys.path.insert(0,str(MODELS/"cadence-runtime"))
    import torch
    from transformers import AutoTokenizer
    from cadence import Gemma3ForTokenClassification
    torch.set_num_threads(4)
    path = MODELS/"cadence-models"/"Cadence-Fast"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = Gemma3ForTokenClassification.from_pretrained(
        path, local_files_only=True, attn_implementation="eager",
        torch_dtype=torch.float32).eval()
    def apply(group):
        text = " ".join(r["raw"] for r in group)
        tokens = tokenizer(text, return_offsets_mapping=True,return_tensors="pt")
        ids = tokens.input_ids
        # Transformers 4.53 builds causal masks without calling Cadence's
        # _update_causal_mask. Supply both bidirectional masks explicitly.
        n = ids.shape[1]
        if n>512:
            if len(group)>1:
                mid = len(group)//2
                apply(group[:mid])
                apply(group[mid:])
            else:
                group[0].update(review=True,punctuation_rejected=True)
            return
        mask = torch.zeros(1,1,n,n)
        with torch.inference_mode():
            result = model(input_ids=ids, attention_mask={
                "full_attention":mask,"sliding_attention":mask})
        marked = restore(text,tokens.offset_mapping[0].tolist(),
                            result.logits[0].argmax(-1).tolist())
        # Only distribute punctuation, leaving words and raw timestamps untouched.
        words = iter(marked.split())
        for row in group:
            row["text"] = " ".join(next(words) for _ in row["raw"].split())

    i = 0
    for group in groups(rows):
        progress(76+int(7*i/len(rows)), "Restoring Tamil punctuation")
        i += len(group)
        if group[0]["lang"]=="ta" and group[0]["raw"]:
            apply(group)

if __name__=="__main__":
    import json
    rows = json.load(sys.stdin)
    _punctuate(rows,lambda *_:None)
    json.dump(rows,sys.stdout)
