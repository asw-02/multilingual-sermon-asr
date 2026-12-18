"""CPU-only Tamil transcription and subtitle broadcast prototype."""
import asyncio
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / ".models"))
WHISPER_MODELS = {
    "indicconformer-finetuned": {"label": "IndicConformer · Sermon fine-tune", "hint": "Custom Tamil CTC model running on the CPU."},
    "whisper-large-v3-predigt": {"label": "Whisper Large v3 · Sermon fine-tune", "hint": "Custom Whisper model trained on sermons, running on the CPU."},
    "tiny": {"label": "Tiny", "hint": "Smallest model for quick tests."},
    "base": {"label": "Base", "hint": "Compact multilingual model."},
    "small": {"label": "Small", "hint": "A good starting point for CPU inference."},
    "medium": {"label": "Medium", "hint": "Larger model with higher compute requirements."},
    "large-v2": {"label": "Large v2", "hint": "Large model for comparison with Large v3."},
    "large-v3": {"label": "Large v3", "hint": "Large model with higher memory and compute requirements."},
    "large-v3-turbo": {"label": "Large v3 Turbo", "hint": "Faster version of Large v3."},
}
NLLB_MODELS = {
    "nllb-200-distilled-600M": {"label": "Distilled 600M", "hint": "Smallest NLLB model for CPU inference."},
    "nllb-200-distilled-1.3B": {"label": "Distilled 1.3B", "hint": "Larger distilled model that needs more memory."},
    "nllb-200-1.3B": {"label": "1.3B", "hint": "Full model with 1.3 billion parameters."},
}
WHISPER_ALIASES = {"large": "large-v3", "turbo": "large-v3-turbo"}
DEFAULT_WHISPER = os.getenv("WHISPER_MODEL", "large-v3")
DEFAULT_WHISPER = WHISPER_ALIASES.get(DEFAULT_WHISPER, DEFAULT_WHISPER)
DEFAULT_MODELS = {
    "whisper": DEFAULT_WHISPER if DEFAULT_WHISPER in WHISPER_MODELS else "large-v3",
    "nllb": "nllb-200-distilled-600M",
}
LANGUAGES = {"de": "deu_Latn", "en": "eng_Latn", "es": "spa_Latn"}
SAMPLE_RATE = 16000
MAX_QUEUE = 5
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("sermon")


class AudioSegmenter:
    """Accumulate 16 kHz PCM and split at pauses or after a maximum length."""
    def __init__(self):
        self.parts = []
        self.samples = 0
        self.silence = 0
        self.speech = False
        self.preroll = np.empty(0, dtype=np.float32)

    def feed(self, data):
        if not data or len(data) % 2 or len(data) > SAMPLE_RATE * 2:
            return None
        chunk = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
        active = np.sqrt(np.mean(chunk * chunk)) >= 0.012
        if not self.speech and not active:
            self.preroll = np.concatenate((self.preroll, chunk))[-int(SAMPLE_RATE * 0.3):]
            return None
        if active and not self.speech and self.preroll.size:
            self.parts.append(self.preroll)
            self.samples += len(self.preroll)
            self.preroll = np.empty(0, dtype=np.float32)
        self.speech |= active
        self.parts.append(chunk)
        self.samples += len(chunk)
        self.silence = 0 if active else self.silence + len(chunk)
        if self.samples >= SAMPLE_RATE * 8 or self.silence >= SAMPLE_RATE * 0.8:
            return self.flush()
        return None

    def flush(self):
        result = np.concatenate(self.parts) if self.speech and self.samples >= SAMPLE_RATE * 0.35 else None
        self.__init__()
        return result


class Models:
    def load(self, selection, previous=None, active=None):
        whisper_id = selection["whisper"]
        nllb_id = selection["nllb"]
        if active and active["whisper"] == whisper_id:
            self.whisper = previous.whisper
        else:
            self.whisper = self.load_whisper(whisper_id)
        if active and active["nllb"] == nllb_id:
            self.tokenizer = previous.tokenizer
            self.translator = previous.translator
        else:
            self.tokenizer, self.translator = self.load_nllb(nllb_id)

    @staticmethod
    def load_whisper(model_id):
        if model_id == "indicconformer-finetuned":
            return IndicConformer()
        from faster_whisper import WhisperModel

        if model_id == "whisper-large-v3-predigt":
            model_path = MODEL_DIR / "whisper-large-v3-predigt-int8"
            if not (model_path / "model.bin").is_file():
                raise RuntimeError("Converted Whisper fine-tune not found.")
            return WhisperModel(str(model_path), device="cpu", compute_type="int8")
        return WhisperModel(model_id, device="cpu", compute_type="int8", download_root=str(MODEL_DIR))

    @staticmethod
    def load_nllb(model_id):
        import ctranslate2
        from transformers import AutoTokenizer

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        converted = MODEL_DIR / f"{model_id}-int8"
        repo = f"facebook/{model_id}"
        if not ctranslate2.contains_model(str(converted)):
            # Publish a converted model only once the converter succeeds.
            with tempfile.TemporaryDirectory(prefix="nllb-", dir=MODEL_DIR) as workdir:
                target = Path(workdir) / "model"
                subprocess.run(
                    [
                        sys.executable, "-m", "ctranslate2.converters.transformers",
                        "--model", repo, "--output_dir", str(target), "--quantization", "int8",
                    ],
                    check=True,
                    timeout=1800,
                )
                target.rename(converted)
        tokenizer = AutoTokenizer.from_pretrained(repo, src_lang="tam_Taml", cache_dir=str(MODEL_DIR))
        translator = ctranslate2.Translator(str(converted), device="cpu", compute_type="int8")
        return tokenizer, translator

    def process(self, audio, languages):
        if isinstance(self.whisper, IndicConformer):
            text = self.whisper.transcribe(audio).strip()
        else:
            segments, _ = self.whisper.transcribe(audio, language="ta", beam_size=5, vad_filter=True, condition_on_previous_text=False)
            text = " ".join(s.text.strip() for s in segments).strip()
        if not text:
            return None
        encoded = self.tokenizer(text, return_tensors=None)
        source = self.tokenizer.convert_ids_to_tokens(encoded["input_ids"])
        translations = {}
        for key in languages:
            target = LANGUAGES[key]
            result = self.translator.translate_batch([source], target_prefix=[[target]], beam_size=4, max_decoding_length=256)[0]
            tokens = result.hypotheses[0]
            if tokens and tokens[0] == target:
                tokens = tokens[1:]
            translations[key] = self.tokenizer.decode(self.tokenizer.convert_tokens_to_ids(tokens), skip_special_tokens=True).strip()
        return {"tamil": text, "translations": translations}


class IndicConformer:
    def __init__(self):
        checkpoint = os.getenv("INDIC_CHECKPOINT", str(MODEL_DIR / "indicconformer-predigt-v2.nemo"))
        self.process = subprocess.Popen(
            ["docker", "run", "--rm", "-i", "--network", "none", "--mount",
             f"type=bind,source={checkpoint},target=/model/best.nemo,readonly",
             "--mount", f"type=bind,source={ROOT / 'indic' / 'worker.py'},target=/opt/worker.py,readonly", "sermon-indicconformer:local"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1,
        )
        response = self.process.stdout.readline()
        if not response or not json.loads(response).get("ready"):
            self.close()
            raise RuntimeError("Could not start IndicConformer. Check Docker and the model path.")

    def transcribe(self, audio):
        self.process.stdin.write(json.dumps({"audio": audio.tolist()}) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("The IndicConformer process stopped.")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(response["error"])
        self.word_starts = response.get("starts", [])
        return response["text"]

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()


class State:
    def __init__(self):
        self.clients = set()
        self.client_languages = {}
        self.speaker = None
        self.queue = asyncio.Queue(maxsize=MAX_QUEUE)
        self.models = None
        self.model_status = "idle"
        self.active_models = None
        self.model_target = None
        self.load_task = None
        self.processing = False
        self.generation = 0
        self.file_model = None
        self.file_model_id = None
        self.file_lock = asyncio.Lock()

    async def clear_session(self):
        self.generation += 1
        while not self.queue.empty():
            self.queue.get_nowait()
            self.queue.task_done()
        await self.broadcast({"type": "clear"})

    def status(self):
        return {
            "type": "status",
            "model": self.model_status,
            "active_models": self.active_models,
            "model_target": self.model_target,
            "speaker": self.speaker is not None,
            "queue": self.queue.qsize(),
            "processing": self.processing,
        }

    def select_models(self, whisper, nllb):
        if not isinstance(whisper, str) or whisper not in WHISPER_MODELS:
            return "Choose an available speech recognition model."
        if not isinstance(nllb, str) or nllb not in NLLB_MODELS:
            return "Choose an available NLLB model."
        if self.model_status == "loading":
            return "A model change is already in progress."
        if self.speaker or self.processing or not self.queue.empty():
            return "Stop the microphone and wait for the remaining captions."
        selection = {"whisper": whisper, "nllb": nllb}
        if selection == self.active_models:
            self.model_status = "ready"
            self.model_target = selection
            return None
        self.model_status = "loading"
        self.model_target = selection
        self.load_task = asyncio.create_task(self.load_models(selection))
        return None

    async def load_models(self, selection):
        candidate = Models()
        try:
            await asyncio.to_thread(candidate.load, selection, self.models, self.active_models)
        except Exception:
            if hasattr(candidate, "whisper") and isinstance(candidate.whisper, IndicConformer) and (self.models is None or candidate.whisper is not self.models.whisper):
                await asyncio.to_thread(candidate.whisper.close)
            log.exception("Could not load models: %s", selection)
            self.model_status = "error"
        else:
            if self.models and isinstance(getattr(self.models, "whisper", None), IndicConformer) and self.models.whisper is not getattr(candidate, "whisper", None):
                await asyncio.to_thread(self.models.whisper.close)
            self.models = candidate
            self.active_models = selection
            self.model_status = "ready"
        await self.publish_status()

    async def broadcast(self, message):
        for client in list(self.clients):
            try:
                await client.send_json(message)
            except Exception:
                self.clients.discard(client)
                self.client_languages.pop(client, None)

    async def publish_status(self):
        await self.broadcast(self.status())

    async def enqueue(self, audio):
        if audio is None:
            return
        if self.queue.full():
            await self.broadcast({"type": "notice", "message": "Processing fell behind. One audio segment was dropped."})
            return
        self.queue.put_nowait((audio, time.monotonic(), self.generation))
        await self.publish_status()

    async def worker(self):
        while True:
            audio, queued, generation = await self.queue.get()
            self.processing = True
            await self.publish_status()
            try:
                languages = tuple(sorted(set(self.client_languages.values())))
                result = await asyncio.to_thread(self.models.process, audio, languages)
                if result and generation == self.generation:
                    await self.broadcast({"type": "subtitle", **result, "delay": round(time.monotonic() - queued, 1)})
            except Exception:
                log.exception("Processing failed")
                await self.broadcast({"type": "notice", "message": "Could not process an audio segment."})
            finally:
                self.queue.task_done()
                self.processing = False
                await self.publish_status()


state = State()


@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(state.worker())
    try:
        yield
    finally:
        tasks = [task]
        if state.load_task is not None:
            tasks.append(state.load_task)
        for running in tasks:
            running.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if state.models and isinstance(getattr(state.models, "whisper", None), IndicConformer):
            await asyncio.to_thread(state.models.whisper.close)
        if isinstance(state.file_model, IndicConformer):
            await asyncio.to_thread(state.file_model.close)


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
async def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/transkription", include_in_schema=False)
@app.get("/transcription")
async def transcription_page():
    return FileResponse(ROOT / "static" / "transcription.html")


def transcribe_file(file):
    import av

    file.seek(0)
    texts = []
    pending = np.empty(0, dtype=np.float32)
    total_samples = 0
    chunk_samples = SAMPLE_RATE * 20
    def transcribe_chunk(samples):
        if isinstance(state.file_model, IndicConformer):
            return state.file_model.transcribe(samples).strip()
        segments, _ = state.file_model.transcribe(
            samples, language="ta", beam_size=5, vad_filter=True, condition_on_previous_text=False
        )
        return " ".join(segment.text.strip() for segment in segments).strip()

    with av.open(file, mode="r") as container:
        if not container.streams.audio:
            raise ValueError("No audio track in this file.")
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)

        def consume(frames):
            nonlocal pending, total_samples
            for frame in frames:
                samples = frame.to_ndarray().reshape(-1)
                total_samples += len(samples)
                pending = np.concatenate((pending, samples))
                while len(pending) >= chunk_samples:
                    text = transcribe_chunk(pending[:chunk_samples])
                    if text:
                        texts.append(text)
                    pending = pending[chunk_samples:]

        for frame in container.decode(audio=0):
            consume(resampler.resample(frame))
        consume(resampler.resample(None))
    if not total_samples:
        raise ValueError("This file contains no audio samples.")
    if len(pending):
        # Very short files can be shorter than the model's convolutional receptive field.
        if len(pending) < SAMPLE_RATE // 2:
            pending = np.pad(pending, (0, SAMPLE_RATE // 2 - len(pending)))
        text = transcribe_chunk(pending)
        if text:
            texts.append(text)
    return " ".join(texts)


@app.post("/api/transcribe")
async def transcribe_upload(request: Request):
    origin, host = request.headers.get("origin"), request.headers.get("host")
    if origin is not None and origin not in (f"http://{host}", f"https://{host}"):
        raise HTTPException(status_code=403, detail="Invalid origin.")
    model_id = request.headers.get("x-asr-model", "indicconformer-finetuned")
    if model_id not in ("indicconformer-finetuned", "whisper-large-v3-predigt"):
        raise HTTPException(status_code=400, detail="This model is unavailable.")
    if state.file_lock.locked():
        raise HTTPException(status_code=409, detail="Another transcription is in progress. Wait for it to finish.")
    async with state.file_lock:
        with tempfile.TemporaryFile() as file:
            size = 0
            async for chunk in request.stream():
                size += len(chunk)
                if size > 500 * 1024 * 1024:
                    raise HTTPException(status_code=413, detail="The file exceeds 500 MB.")
                file.write(chunk)
            if not size:
                raise HTTPException(status_code=400, detail="The file is empty.")
            try:
                if state.file_model is None or state.file_model_id != model_id:
                    candidate = await asyncio.to_thread(Models.load_whisper, model_id)
                    if isinstance(state.file_model, IndicConformer):
                        await asyncio.to_thread(state.file_model.close)
                    state.file_model = candidate
                    state.file_model_id = model_id
                text = await asyncio.to_thread(transcribe_file, file)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                log.exception("Transcription failed")
                raise HTTPException(status_code=500, detail="Could not transcribe the file. Check the audio format and make sure Docker Desktop is running.") from exc
            return {"text": text}


@app.websocket("/ws")
async def websocket(ws: WebSocket):
    # Browsers on other sites must not be able to control the local app.
    origin = ws.headers.get("origin")
    host = ws.headers.get("host")
    if origin is not None and origin not in (f"http://{host}", f"https://{host}"):
        await ws.close(code=1008)
        return
    await ws.accept()
    state.clients.add(ws)
    state.client_languages[ws] = "de"
    segmenter = AudioSegmenter()
    owns_mic = False
    try:
        await ws.send_json({
            **state.status(),
            "catalog": {"whisper": WHISPER_MODELS, "nllb": NLLB_MODELS},
            "defaults": DEFAULT_MODELS,
        })
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                if owns_mic:
                    await state.enqueue(segmenter.feed(msg["bytes"]))
                continue
            try:
                payload = json.loads(msg.get("text") or "{}")
            except (ValueError, TypeError):
                continue
            if not isinstance(payload, dict):
                continue
            action = payload.get("type")
            if action == "set_language":
                selected = payload.get("language")
                if isinstance(selected, str) and selected in LANGUAGES:
                    state.client_languages[ws] = selected
            elif action == "set_models":
                error = state.select_models(payload.get("whisper"), payload.get("nllb"))
                if error is None:
                    await state.publish_status()
                await ws.send_json({"type": "models_result", "ok": error is None, "message": error})
            elif action == "start":
                if state.models is None or state.model_status == "loading":
                    await ws.send_json({"type": "start_result", "ok": False, "message": "The models are still loading."})
                elif state.speaker is not None and state.speaker is not ws:
                    await ws.send_json({"type": "start_result", "ok": False, "message": "The microphone is already in use."})
                else:
                    state.speaker, owns_mic = ws, True
                    await ws.send_json({"type": "start_result", "ok": True})
                    await state.publish_status()
            elif action == "stop" and owns_mic:
                segmenter.flush()
                state.speaker, owns_mic = None, False
                await state.clear_session()
                await state.publish_status()
    except WebSocketDisconnect:
        pass
    finally:
        if owns_mic and state.speaker is ws:
            state.speaker = None
            await state.clear_session()
        state.clients.discard(ws)
        state.client_languages.pop(ws, None)
        await state.publish_status()
