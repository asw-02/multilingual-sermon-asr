from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient

from indic import v11_worker as worker
from sermon import server, speech, tamil


def test_tamil_backend_per_upload(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "ARCHIVE", tmp_path/"jobs")
    monkeypatch.setattr(speech, "MODELS", tmp_path)
    root = tmp_path/"models"
    monkeypatch.setenv("SERMON_V11_DIR", str(root))
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.delenv("INDIC_CHECKPOINT", raising=False)
    monkeypatch.delenv("SERMON_TAMIL", raising=False)
    assert server.settings()["tamil"] == "whisper"
    for name in worker.HASHES:
        (root/name).parent.mkdir(exist_ok=True, parents=True)
        (root/name).touch()
    assert server.settings()["tamil"] == "v11"
    seen = []
    monkeypatch.setattr(server, "enqueue", lambda d,name,backend,tamil: seen.append(tamil))
    with TestClient(server.app,base_url="http://127.0.0.1",headers={"X-Sermon":"local"}) as c:
        assert c.get("/api").json()["tamil"] == "v11"
        for model in ["v11", "whisper", "v9", "unknown"]:
            reply = c.post("/api?name=a.wav&tamil="+model,content=b"audio")
            assert reply.status_code == (200 if model in ("v11", "whisper") else 400)
        assert seen == ["v11", "whisper"]
    monkeypatch.setenv("SERMON_TAMIL", "whisper")
    assert server.settings()["tamil"] == "whisper"
    assert server.settings(tamil="v11")["tamil"] == "v11"
    assert server.settings()["tamil"] == "whisper"


def test_tamil_only_uses_v11_without_whisper(monkeypatch):
    def decode(audio, rows, progress):
        assert len(rows)==1
        rows[0].update(text="வணக்கம்",starts=[0.1],decoder="sermon")
    monkeypatch.setattr(tamil,"transcribe_v11",decode)
    monkeypatch.setattr(speech,"whisper",lambda *a:pytest.fail("Unexpected Whisper call"))
    rows = [dict(lang="ta",start=0.,end=1.,review=False)]
    speech.transcribe(np.zeros(16000),rows,lambda *a:None,True,"whisper","v11")
    assert rows[0]["raw"] == "வணக்கம்"
    assert rows[0]["decoder"] == "sermon"


def test_pinned_release_matches_worker():
    from setup_v11 import HASHES
    assert {k: HASHES[k] for k in worker.HASHES} == worker.HASHES
    assert "decoder/model.arpa" in worker.HASHES
    assert "portable_beam.py" in worker.HASHES
    assert not any("selector" in k for k in HASHES)
