"""Optional local translation of a German abstract with existing NLLB weights."""
import os
import re
from .speech import MODELS

MODEL="nllb-200-distilled-1.3B"


def available():
    return (os.getenv("SERMON_TRANSLATOR","qwen")=="nllb" and
            (MODELS/(MODEL+"-int8")/"model.bin").is_file())


def tamil(title,paragraph):
    import ctranslate2
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained("facebook/"+MODEL,src_lang="deu_Latn",
                                      cache_dir=str(MODELS),local_files_only=True)
    net=ctranslate2.Translator(str(MODELS/(MODEL+"-int8")),device="cpu",
                               compute_type="int8",intra_threads=4)
    texts=[title]+re.split(r"(?<=[.!?])\s+(?=[A-ZÄÖÜ])",paragraph)
    sources=[tok.convert_ids_to_tokens(tok(s)["input_ids"]) for s in texts]
    predictions=net.translate_batch(sources,target_prefix=[["tam_Taml"] for _ in texts],
                                     beam_size=4,max_decoding_length=300)
    out=[tok.decode(tok.convert_tokens_to_ids(p.hypotheses[0]),skip_special_tokens=True).strip()
         for p in predictions]
    if not all(re.search("[஀-௿]",s) for s in out):
        raise ValueError("No Tamil translation returned.")
    return out[0]," ".join(out[1:])
