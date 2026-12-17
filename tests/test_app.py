import numpy as np
import pytest
import io
import wave
from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient

import app


def test_file_transcription_upload(monkeypatch):
    received = []
    class FakeModel:
        def transcribe(self, audio):
            received.append(len(audio))
            return "வணக்கம்"
        def close(self):
            pass
    class FakeWhisper:
        def transcribe(self, audio, **kwargs):
            received.append(len(audio))
            assert kwargs["language"] == "ta"
            return [type("Segment", (), {"text": " தமிழ்"})()], None

    monkeypatch.setattr(app, "state", app.State())
    monkeypatch.setattr(app, "IndicConformer", FakeModel)
    monkeypatch.setattr(app.Models, "load_whisper", lambda model_id: FakeModel() if model_id == "indicconformer-finetuned" else FakeWhisper())
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(np.zeros(16000 * 21, dtype="<i2").tobytes())
    with TestClient(app.app) as client:
        assert client.get("/transkription").status_code == 200
        assert "Transcribe audio" in client.get("/transcription").text
        assert "Live captions" in client.get("/").text
        assert client.post("/api/transcribe", content=b"").status_code == 400
        assert client.post("/api/transcribe", content=buffer.getvalue(), headers={"origin": "https://elsewhere.example"}).status_code == 403
        response = client.post("/api/transcribe", content=buffer.getvalue())
        assert response.status_code == 200
        assert response.json()["text"] == "வணக்கம் வணக்கம்"
        assert received == [16000 * 20, 16000]
        response = client.post("/api/transcribe", content=buffer.getvalue(), headers={"x-asr-model": "whisper-large-v3-predigt"})
        assert response.status_code == 200
        assert response.json()["text"] == "தமிழ் தமிழ்"
        assert client.post("/api/transcribe", content=buffer.getvalue(), headers={"x-asr-model": "invalid"}).status_code == 400


def until(ws, kind, condition=lambda message: True):
    for _ in range(15):
        msg = ws.receive_json()
        if msg["type"] == kind and condition(msg):
            return msg
    raise AssertionError(kind)


def test_segmenter_ignores_silence_and_splits_speech():
    segmenter = app.AudioSegmenter()
    silence = np.zeros(4000, dtype="<i2").tobytes()
    voice = np.full(4000, 3000, dtype="<i2").tobytes()
    assert segmenter.feed(silence) is None
    assert segmenter.feed(voice) is None
    assert segmenter.feed(voice) is None
    for _ in range(3):
        assert segmenter.feed(silence) is None
    segment = segmenter.feed(silence)
    assert segment is not None and len(segment) == 28000
    assert segmenter.flush() is None


def test_process_translates_only_requested_languages():
    class Whisper:
        def transcribe(self, *args, **kwargs):
            return [type("Segment", (), {"text": "வணக்கம்"})()], None

    class Tokenizer:
        def __call__(self, text, return_tensors):
            return {"input_ids": [1]}
        def convert_ids_to_tokens(self, ids):
            return ["source"]
        def convert_tokens_to_ids(self, tokens):
            return [1]
        def decode(self, ids, skip_special_tokens):
            return "translated"

    class Translator:
        def __init__(self):
            self.targets = []
        def translate_batch(self, source, target_prefix, **kwargs):
            self.targets.append(target_prefix[0][0])
            return [type("Result", (), {"hypotheses": [[target_prefix[0][0], "word"]]})()]

    models = app.Models()
    models.whisper, models.tokenizer, models.translator = Whisper(), Tokenizer(), Translator()
    result = models.process(np.zeros(16000, dtype=np.float32), ("de",))
    assert models.translator.targets == ["deu_Latn"]
    assert set(result["translations"]) == {"de"}


def test_speaker_exclusivity_and_shared_subtitles(monkeypatch):
    monkeypatch.setattr(app.Models, "load", lambda self, selection, previous, active: None)
    processed_languages = []
    def process(self, audio, languages):
        processed_languages.append(languages)
        return {"tamil": "வணக்கம்", "translations": {key: {"de": "Hallo", "en": "Hello", "es": "Hola"}[key] for key in languages}}
    monkeypatch.setattr(app.Models, "process", process)
    monkeypatch.setattr(app, "state", app.State())
    with TestClient(app.app) as client:
        with pytest.raises(WebSocketDisconnect) as rejected:
            with client.websocket_connect("/ws", headers={"origin": "https://other.example"}):
                pass
        assert rejected.value.code == 1008
        with client.websocket_connect("/ws", headers={"origin": "http://testserver"}) as one, client.websocket_connect("/ws") as two:
            initial = until(one, "status")
            until(two, "status")
            two.send_json({"type": "set_language", "language": "es"})
            two.send_json({"type": "set_models", **initial["defaults"], "whisper": "invalid"})
            assert until(two, "models_result")["ok"] is False
            one.send_json({"type": "start"})
            assert until(one, "start_result")["ok"] is False
            one.send_json({"type": "set_models", **initial["defaults"]})
            until(two, "status", lambda message: message["model"] == "ready")
            one.send_json({"type": "start"})
            assert until(one, "start_result")["ok"] is True
            two.send_json({"type": "start"})
            assert until(two, "start_result")["ok"] is False
            two.send_json({"type": "set_models", **initial["defaults"]})
            assert until(two, "models_result")["ok"] is False
            voice = np.full(8000, 3000, dtype="<i2").tobytes()
            one.send_bytes(voice)
            one.send_bytes(np.zeros(16000, dtype="<i2").tobytes())
            assert until(one, "subtitle")["translations"]["de"] == "Hallo"
            assert until(two, "subtitle")["translations"]["es"] == "Hola"
            assert processed_languages == [("de", "es")]
            one.send_json({"type": "stop"})
            assert until(one, "clear")["type"] == "clear"
            assert until(two, "clear")["type"] == "clear"


def test_model_switch_and_failed_load_preserve_active_pair(monkeypatch):
    attempts = []

    def load(self, selection, previous, active):
        attempts.append(selection)
        if selection["whisper"] == "tiny":
            raise OSError("download unavailable")

    monkeypatch.setattr(app.Models, "load", load)
    monkeypatch.setattr(app, "state", app.State())
    first = {"whisper": "small", "nllb": "nllb-200-distilled-600M"}
    second = {"whisper": "medium", "nllb": "nllb-200-distilled-1.3B"}
    failing = {**second, "whisper": "tiny"}

    with TestClient(app.app) as client, client.websocket_connect("/ws") as ws:
        assert until(ws, "status")["model"] == "idle"
        ws.send_json({"type": "set_models", **first, "whisper": "arbitrary/repo"})
        assert until(ws, "models_result")["ok"] is False
        for selection in [first, second]:
            ws.send_json({"type": "set_models", **selection})
            ready = until(ws, "status", lambda message: message["model"] == "ready")
            assert ready["active_models"] == selection
        ws.send_json({"type": "set_models", **failing})
        failed = until(ws, "status", lambda message: message["model"] == "error")
        assert failed["model_target"] == failing
        assert failed["active_models"] == second
        ws.send_json({"type": "start"})
        assert until(ws, "start_result")["ok"] is True

    assert attempts == [first, second, failing]
