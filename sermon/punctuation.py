"""Cadence-Fast inference. Only insert marks at existing word boundaries."""
import sys
import re
from .speech import MODELS


def restore(text, offsets, labels):
    marks = {1:".", 2:",", 3:"?", 7:"!", 14:":"}
    by_end = {end: marks.get(label,"") for (_,end),label in zip(offsets,labels)}
    return re.sub(r"\S+",lambda m: m[0]+by_end.get(m.end(),""),text)


def punctuate(rows, progress):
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
    items = [r for r in rows if r["lang"]=="ta" and r["raw"]]
    for i,r in enumerate(items):
        progress(76+int(7*i/len(items)), "Restoring Tamil punctuation")
        tokens = tokenizer(r["raw"], return_offsets_mapping=True,return_tensors="pt")
        ids = tokens.input_ids
        # Transformers 4.53 builds causal masks without calling Cadence's
        # _update_causal_mask. Supply both bidirectional masks explicitly.
        n = ids.shape[1]
        if n>512:
            r.update(review=True,punctuation_rejected=True)
            continue
        mask = torch.zeros(1,1,n,n)
        with torch.inference_mode():
            result = model(input_ids=ids, attention_mask={
                "full_attention":mask,"sliding_attention":mask})
        r["text"] = restore(r["raw"],tokens.offset_mapping[0].tolist(),
                            result.logits[0].argmax(-1).tolist())
