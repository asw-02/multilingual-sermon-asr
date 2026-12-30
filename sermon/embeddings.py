"""Document embeddings from the archive's local Ollama instance."""
from contextlib import contextmanager
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import httpx

from .exchange import PROFILE, decode_vector, encode_vector, sha256

MODEL = "qwen3-embedding:8b"
CACHE = Path(__file__).resolve().parents[1] / ".sermons" / ".embeddings"


def local_endpoint():
    url = httpx.URL(os.getenv("SERMON_OLLAMA", "http://127.0.0.1:11438"))
    if (url.scheme not in ("http", "https") or url.host not in ("127.0.0.1", "localhost", "::1")
            or url.userinfo or url.path != "/" or url.query or url.fragment):
        raise ValueError("Only a local Ollama endpoint is allowed.")
    return url


def check_model(client, digest):
    response = client.get("/api/tags")
    response.raise_for_status()
    for model in response.json()["models"]:
        if model.get("name") == MODEL and model.get("digest", "").removeprefix("sha256:") == digest:
            return
    raise ValueError("Local embedding model missing or digest mismatch")


def write_atomic(path, data, *, replace=True):
    temp = NamedTemporaryFile(dir=path.parent, delete=False)
    scratch = Path(temp.name)
    try:
        with temp:
            temp.write(data)
        if replace:
            scratch.replace(path)
        elif os.name == "nt":
            # Windows rename already fails if the destination exists.
            scratch.rename(path)
        else:
            # A second export must not overwrite a file created after the initial check.
            os.link(scratch, path)
    finally:
        scratch.unlink(missing_ok=True)


@contextmanager
def local_embeddings(digest, cache=CACHE):
    if not re.fullmatch("[0-9a-f]{64}", digest) or digest == "0" * 64:
        raise ValueError("Configure the local model digest before exporting")
    directory = cache / PROFILE / digest
    with httpx.Client(base_url=local_endpoint(), trust_env=False, timeout=600) as client:
        check_model(client, digest)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)

        def embed(text):
            path = directory / sha256(text)
            if path.exists():
                try:
                    value = path.read_text(encoding="ascii")
                    decode_vector(value)
                    return value
                except ValueError:
                    pass  # Replace a damaged cache entry after successful inference.
            response = client.post("/api/embed", json={
                "model": MODEL, "input": text, "truncate": False,
            })
            response.raise_for_status()
            [values] = response.json()["embeddings"]
            result = encode_vector(values)
            check_model(client, digest)
            write_atomic(path, result.encode("ascii"))
            return result

        yield embed
