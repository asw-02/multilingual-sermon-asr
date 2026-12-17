"""Single-process, localhost-only sermon archive."""
import json
import logging
import os
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import speech, analysis, punctuation, translate
from .export import render

ARCHIVE = speech.ROOT/".sermons"
WEB = Path(__file__).parent/"web"
POOL = ThreadPoolExecutor(max_workers=1)
LIMIT = 512*1024**2
app = FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=["127.0.0.1","localhost","[::1]"])
app.mount("/assets",StaticFiles(directory=WEB),name="assets")
active = set()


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


def settings():
    checkpoint = Path(os.getenv("INDIC_CHECKPOINT",speech.MODELS/"indic-v8.nemo"))
    indic = checkpoint.is_file()
    cadence = indic and (speech.MODELS/"cadence-models/Cadence-Fast/model.safetensors").exists()
    german = os.getenv("SERMON_WHISPER","large-v3")
    return dict(indic=indic,cadence=cadence,voice=(speech.MODELS/"wespeaker.onnx").is_file(),
                models=" · ".join(filter(None,["Whisper "+german,
                  "IndicConformer "+checkpoint.stem if indic else "Tamil via Whisper",
                  "Cadence-Fast" if cadence else None,"NLLB" if translate.available() else None,
                  os.getenv("SERMON_QWEN","qwen3:14b-q4_K_M")])))


def process(d,name,retry=False):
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
            config = settings()
            progress(2,"Preparing audio")
            x = speech.decode(next(d.glob("source.*")))
            progress(5,"Detecting pauses")
            rows = speech.segment(x,progress)
            save(d/"segments.json",rows)
            if config["indic"]:
                os.environ.setdefault("INDIC_CHECKPOINT",str(speech.MODELS/"indic-v8.nemo"))
            speech.transcribe(x,rows,progress,config["indic"])
            result = dict(name=name,models=config["models"],duration=len(x)/speech.RATE,
                          rows=rows,warnings=[],summary=None,references=analysis.references(rows))
            save(d/"result.json",result)
            if config["cadence"]:
                try:
                    punctuation.punctuate(rows,progress)
                except Exception:
                    logging.exception("Cadence")
                    result["warnings"].append("Cadence-Fast stopped early. Raw text is still available.")
            elif config["indic"]:
                result["warnings"].append("Cadence-Fast is missing. Tamil text has no punctuation.")
            result["references"] = analysis.references(rows)
            save(d/"result.json",result)
        try:
            progress(84,"Starting Qwen3")
            result["summary"],result["references"] = analysis.summarize(result["rows"],progress)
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


def enqueue(d,name,retry=False):
    if d.name in active:
        raise HTTPException(409,"Already processing.")
    active.add(d.name)
    save(d/"status.json",dict(name=name,state="queued",stage="Queued",progress=0))
    POOL.submit(process,d,name,retry)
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
        jobs.append(dict(id=key,available=(path.parent/"result.json").exists(),**info))
    return dict(jobs=jobs,**settings())


@app.post("/api")
async def upload(request:Request,name:str):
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
        return enqueue(d,name)
    except BaseException:
        shutil.rmtree(d)
        raise


@app.get("/api/{key}")
def result(d=Depends(job)):
    return read(d/"result.json")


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


@app.put("/api/{key}/summary")
async def edit(fields:dict[str,str],d=Depends(job)):
    if d.name in active:
        raise HTTPException(409,"Processing in progress.")
    if set(fields)!={"de","ta","topic_de","topic_ta"} or any(
            not value.strip() or len(value)>5000 for value in fields.values()):
        raise HTTPException(400,"Complete all four fields with up to 5,000 characters each.")
    record=read(d/"result.json")
    record.setdefault("automatic_summary",record["summary"])
    record.update(summary=fields,edited=True)
    save(d/"result.json",record)
    return record


@app.delete("/api/{key}")
async def remove(d=Depends(job)):
    if d.name in active:
        raise HTTPException(409,"Processing in progress.")
    shutil.rmtree(d)
    return {"deleted":True}
