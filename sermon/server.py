"""Single-process, localhost-only sermon archive."""
import asyncio
import importlib.util
import json
import logging
import os
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import speech, analysis, punctuation, translate
from .export import render
from .exchange import LIMIT as EXCHANGE_LIMIT, compact, parse_request, sha256, song_result
from .embeddings import local_embeddings
from .website_export import export_job
from .sentences import sentences
from . import reading, tamil as tamil_models

ARCHIVE = speech.ROOT/".sermons"
WEB = Path(__file__).parent/"web"
POOL = ThreadPoolExecutor(max_workers=1)
LIMIT = 512*1024**2
app = FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=["127.0.0.1","localhost","[::1]"])
app.mount("/assets",StaticFiles(directory=WEB),name="assets")
active = set()
exchange_running = False


def save(path,data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False),encoding="utf8")
    # On Windows a reader may briefly hold the destination without FILE_SHARE_DELETE.
    for delay in (.01,.02,.04,.08,.16,.32,.64):
        try:
            temp.replace(path)
            return
        except PermissionError:
            time.sleep(delay)
    temp.replace(path)


def read(path):
    if not path.is_file():
        raise HTTPException(404,"No result yet.")
    return json.loads(path.read_text(encoding="utf8"))


def parakeet_available():
    return importlib.util.find_spec("onnx_asr") is not None and all(
        (speech.MODELS/"parakeet-v3"/name).is_file()
        for name in ("config.json","vocab.txt","nemo128.onnx","encoder-model.int8.onnx","decoder_joint-model.int8.onnx"))


def settings(backend=None,tamil=None):
    available = parakeet_available()
    backend = backend or ("parakeet" if available and os.getenv("SERMON_GERMAN","parakeet")=="parakeet" else "whisper")
    selected,choices = tamil_models.selection(speech.MODELS,tamil)
    indic = selected!="whisper"
    has_cadence = (speech.MODELS/"cadence-models/Cadence-Fast/model.safetensors").exists()
    cadence = indic and has_cadence
    german = os.getenv("SERMON_WHISPER","large-v3")
    engine = "Parakeet TDT 0.6B v3" if backend=="parakeet" else "Whisper "+german
    return dict(backend=backend,parakeet=available,whisper=german,
                tamil=selected,tamil_models=choices,has_cadence=has_cadence,
                indic=indic,cadence=cadence,voice=(speech.MODELS/"wespeaker.onnx").is_file(),
                models=" · ".join(filter(None,[engine,
                  choices[selected] if indic else "Tamil via Whisper",
                  "Cadence-Fast" if cadence else None,"NLLB" if translate.available() else None,
                  os.getenv("SERMON_QWEN","qwen3:14b-q4_K_M")])))


def process(d,name,retry=False,backend=None,tamil=None):
    last=None
    def progress(p,t):
        nonlocal last
        if last==(p,t):
            return
        save(d/"status.json",dict(name=name,progress=p,stage=t,state="running"))
        last=(p,t)
    try:
        if retry:
            result = read(d/"result.json")
            result["warnings"] = [s for s in result["warnings"] if not s.startswith("Qwen3")]
            result["models"] = result["models"].rsplit(" · ",1)[0]+" · "+os.getenv("SERMON_QWEN","qwen3:14b-q4_K_M")
        else:
            config = settings(backend,tamil)
            progress(2,"Preparing audio")
            x = speech.decode(next(d.glob("source.*")))
            progress(5,"Detecting pauses")
            rows = speech.segment(x,progress)
            save(d/"segments.json",rows)
            speech.transcribe(x,rows,progress,config["indic"],config["backend"],config["tamil"])
            result = dict(name=name,models=config["models"],duration=len(x)/speech.RATE,
                          tamil_backend=config["tamil"],
                          rows=rows,warnings=[],summary=None,references=analysis.references(rows))
            if config["backend"]=="parakeet":
                engines = [r.get("asr_engine") for r in rows if r["lang"]=="de"]
                fallbacks = engines.count("whisper")
                if fallbacks:
                    label = "Whisper "+config["whisper"]
                    if "parakeet" in engines:
                        label = "Parakeet TDT 0.6B v3 + "+label
                    result["models"] = result["models"].replace("Parakeet TDT 0.6B v3",label,1)
                    result["warnings"].append(f"Whisper transcribed {fallbacks} German segments as a fallback for Parakeet.")
            save(d/"result.json",result)
            if config["cadence"]:
                try:
                    punctuation.punctuate(rows,progress)
                except Exception:
                    logging.exception("Cadence")
                    result["warnings"].append("Cadence-Fast stopped early. Raw text is still available.")
            elif config["indic"]:
                result["warnings"].append("Cadence-Fast is missing. Tamil text has no punctuation.")
            result.update(sentences=sentences(rows), pipeline=3)
            result["references"] = analysis.references(rows)
            save(d/"result.json",result)
        if result.get("pipeline")==3 and not result.get("editor",{}).get("complete"):
            result["reading"],result["editor"] = reading.edit(result["sentences"],progress)
            result["paragraphs"] = reading.paragraphs(result["reading"])
            if not result["editor"]["complete"]:
                result["warnings"].append("Qwen3 could only check some sentence boundaries. Unchecked lines are unchanged.")
            save(d/"result.json",result)
        try:
            progress(84,"Starting Qwen3")
            result["summary"],_ = analysis.summarize(result.get("reading") or result["rows"],progress)
            result.pop("summary_stale",None)
        except Exception:
            logging.exception("Qwen3")
            result["warnings"].append("Qwen3 could not complete the summary. Check Ollama and the model, then try again.")
        save(d/"result.json",result)
        save(d/"status.json",dict(name=name,progress=100,stage="Done",state="done"))
    except Exception as e:
        logging.exception("Sermon")
        save(d/"status.json",dict(name=name,progress=0,stage=str(e)[:400] or type(e).__name__,state="error"))
    finally:
        active.discard(d.name)


def enqueue(d,name,retry=False,backend=None,tamil=None):
    if d.name in active:
        raise HTTPException(409,"Already processing.")
    active.add(d.name)
    save(d/"status.json",dict(name=name,state="queued",stage="Queued",progress=0))
    POOL.submit(process,d,name,retry,backend,tamil)
    return dict(id=d.name)


def job(key:str):
    if len(key)!=32 or any(c not in "0123456789abcdef" for c in key) or not (ARCHIVE/key).is_dir():
        raise HTTPException(404,"Recording not found.")
    return ARCHIVE/key


@app.middleware("http")
async def local(request:Request,call_next):
    if request.method not in ("GET","HEAD") and request.headers.get("x-sermon")!="local":
        return Response(status_code=403)
    resp = await call_next(request)
    resp.headers["Cache-Control"]="no-store"
    resp.headers["Content-Security-Policy"]="default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'"
    resp.headers["X-Content-Type-Options"]="nosniff"
    return resp


@app.get("/")
async def home():
    return FileResponse(WEB/"index.html")


@app.get("/api")
async def archive():
    jobs = []
    for path in sorted(ARCHIVE.glob("*/status.json"),key=lambda p:p.stat().st_mtime,reverse=True):
        info = read(path)
        key = path.parent.name
        if info["state"] in ("running","queued") and key not in active:
            info.update(state="error",stage="Processing interrupted.")
        result_path = path.parent/"result.json"
        jobs.append(dict(id=key,available=result_path.exists(),
                         version=str(result_path.stat().st_mtime_ns) if result_path.exists() else "",**info))
    return dict(jobs=jobs,**settings())


@app.post("/api")
async def upload(request:Request,name:str,backend:str|None=None,tamil:str|None=None):
    if tamil is not None and tamil not in tamil_models.options(speech.MODELS):
        raise HTTPException(400,"Tamil model unavailable.")
    if backend not in (None,"whisper","parakeet") or (backend=="parakeet" and not parakeet_available()):
        raise HTTPException(400,"This German speech model is unavailable.")
    ext = Path(name).suffix.lower()
    if ext not in (".mp3",".wav",".flac",".ogg",".m4a",".webm",".aac",".opus") or len(name)>240:
        raise HTTPException(400,"Unsupported audio format or file name too long.")
    d = ARCHIVE/uuid.uuid4().hex
    d.mkdir(mode=0o700,parents=True)
    try:
        with (d/("source"+ext)).open("xb") as f:
            async for data in request.stream():
                if f.tell()+len(data)>LIMIT:
                    raise HTTPException(413,"Maximum file size is 512 MB.")
                f.write(data)
            if not f.tell():
                raise HTTPException(400,"Empty file.")
        return enqueue(d,name,backend=backend,tamil=tamil)
    except BaseException:
        shutil.rmtree(d)
        raise


def for_review(record):
    # The browser must confirm the same version it actually displayed.
    return {**record, "websiteVersion": sha256(compact(record))}


@app.get("/api/{key}")
def result(d=Depends(job)):
    return for_review(read(d/"result.json"))


@app.get("/api/{key}/audio")
def audio(d=Depends(job)):
    return FileResponse(next(d.glob("source.*")))


@app.get("/api/{key}/export/{kind}")
def export(kind:str,d=Depends(job)):
    if kind not in ("md","json","ta.srt","de.srt","srt","ta.txt","de.txt"):
        raise HTTPException(404)
    return Response(render(read(d/"result.json"),kind),media_type="text/plain",
                    headers={"Content-Disposition":f'attachment; filename="Sermon.{kind}"'})


@app.post("/api/{key}/summary")
async def retry(d=Depends(job)):
    record=read(d/"result.json")
    if record.get("edited"):
        raise HTTPException(409,"Cannot overwrite an edited summary.")
    return enqueue(d,record["name"],True)


@app.put("/api/{key}/rows/{row_id}")
async def edit_row(row_id:int, fields:dict[str,str], d=Depends(job)):
    if d.name in active:
        raise HTTPException(409,"Still processing.")
    record = read(d/"result.json")
    row = next((r for r in record["rows"] if r["id"]==row_id),None)
    if row is None:
        raise HTTPException(404)
    text = fields.get("text","").strip()
    if not text or len(text)>5000:
        raise HTTPException(400,"Enter 1 to 5,000 characters.")
    if row["text"] != fields.get("original"):
        raise HTTPException(409,"Text changed. Reload the page.")
    if text != row["text"]:
        row.setdefault("automatic_text",row["text"])
        row.update(text=text, edited=True)
        old_lines = record.get("sentences",[])
        record["sentences"] = sentences(record["rows"])
        if "reading" in record:
            # Sentence IDs may shift after an edit. Invalidate affected labels.
            previous = record["editor"]["decisions"]
            keep = {}
            old = {(a["start"],a["text"],b["start"],b["text"]):previous[str(a["id"])]
                   for a,b in zip(old_lines,old_lines[1:]) if str(a["id"]) in previous}
            lines = record["sentences"]
            for a,b in zip(lines,lines[1:]):
                key = (a["start"],a["text"],b["start"],b["text"])
                if key in old and reading.candidate(a,b):
                    keep[str(a["id"])] = old[key]
            record["reading"] = reading.build(lines,keep)
            record["paragraphs"] = reading.paragraphs(record["reading"])
            count = sum(reading.candidate(a,b) for a,b in zip(lines,lines[1:]))
            record["editor"] = dict(candidates=count,decisions=keep,complete=len(keep)==count)
        record["references"] = analysis.references(record["rows"])
        record["summary_stale"] = bool(record["summary"])
        save(d/"result.json",record)
    return for_review(record)


@app.put("/api/{key}/summary")
async def edit(fields:dict[str,str],d=Depends(job)):
    if d.name in active:
        raise HTTPException(409,"Processing in progress.")
    if set(fields)!={"de","ta","topic_de","topic_ta"} or any(
            not value.strip() or len(value)>5000 for value in fields.values()):
        raise HTTPException(400,"Complete all four fields with up to 5,000 characters each.")
    record=read(d/"result.json")
    record.setdefault("automatic_summary",record["summary"])
    record.update(summary=fields,edited=True,summary_stale=False)
    save(d/"result.json",record)
    return for_review(record)


@app.delete("/api/{key}")
async def remove(d=Depends(job)):
    if d.name in active:
        raise HTTPException(409,"Processing in progress.")
    shutil.rmtree(d)
    return {"deleted":True}


async def website_download(work, filename, directory=None):
    """Use the archive's single worker so speech and embedding models run in sequence."""
    global exchange_running
    if exchange_running or (directory and directory.name in active):
        raise HTTPException(409, "An export or transcription is already running. Try again when it finishes.")
    exchange_running = True
    if directory:
        active.add(directory.name)

    def complete(_):
        global exchange_running
        exchange_running = False
        if directory:
            active.discard(directory.name)

    future = asyncio.get_running_loop().run_in_executor(POOL, work)
    future.add_done_callback(complete)
    try:
        # Keep the job reserved until the worker stops, even on a disconnected browser.
        content = await asyncio.shield(future)
    except httpx.HTTPError:
        raise HTTPException(503, "Check the local Ollama service and model input length.") from None
    except (ValueError, KeyError, TypeError, RecursionError, OSError) as exc:
        # Errors from parsers or filesystem calls can contain private text and local paths.
        message = str(exc) if type(exc) is ValueError else ""
        if not message.startswith(("Local ", "Only a local", "Configure ", "The transcript ", "Review ",
                                   "Archive changed", "Correct ", "Different embedding", "Check text", "Wait until")):
            message = "Check the website file, model profile, transcript and references."
        raise HTTPException(422, message) from None
    return Response(content, media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@app.post("/api/{key}/website")
async def website_sermon(version: str, reviewed: bool = False, d=Depends(job)):
    if not reviewed or len(version) != 64:
        raise HTTPException(400, "Review this version before exporting.")
    if read(d/"status.json").get("state") != "done":
        raise HTTPException(409, "Finish transcription first.")
    digest = os.getenv("LOCAL_EMBEDDING_WEIGHTS_SHA256", "")

    def work():
        with local_embeddings(digest) as embed:
            return compact(export_job(d, digest, embed, reviewed_version=version)).encode("utf-8")

    return await website_download(work, "sermon.json", d)


@app.post("/api/website/songs")
async def website_songs(request: Request):
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        raise HTTPException(415, "Choose a JSON request.")
    raw = bytearray()
    async for part in request.stream():
        if len(raw) + len(part) > EXCHANGE_LIMIT:
            raise HTTPException(413, "Maximum request size is 8 MiB.")
        raw.extend(part)
    digest = os.getenv("LOCAL_EMBEDDING_WEIGHTS_SHA256", "")

    def work():
        batch = parse_request(raw, digest)
        with local_embeddings(digest) as embed:
            return compact(song_result(batch, embed)).encode("utf-8")

    return await website_download(work, "songs-result.json")
