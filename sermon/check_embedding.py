"""Exercise the actual local embedding model with synthetic Tamil and German text."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import httpx

from .embeddings import MODEL, local_embeddings
from .exchange import decode_vector


def main():
    digest = os.getenv("LOCAL_EMBEDDING_WEIGHTS_SHA256", "")
    started = perf_counter()
    try:
        # A fresh cache ensures a real /api/embed call for both inputs.
        with TemporaryDirectory() as folder, local_embeddings(digest, Path(folder)) as embed:
            for language, text in [("ta", "இது ஒரு சோதனை."), ("de", "Dies ist eine Testaufnahme.")]:
                vector = embed(text)
                length = len(decode_vector(vector))
                if embed(text) != vector:
                    raise ValueError("Cache verification failed")
                print(f"{language}: {length} dimensions, norm and cache OK")
    except (ValueError, KeyError, TypeError, OSError, httpx.HTTPError) as error:
        raise SystemExit(f"Embedding check failed ({type(error).__name__}). "
                         "Check SERMON_OLLAMA, the model digest and the local Ollama logs.") from None
    print(f"{MODEL} ready in {perf_counter() - started:.1f} s")


if __name__ == "__main__":
    main()
