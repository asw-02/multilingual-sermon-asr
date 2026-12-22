import numpy as np
import pytest
from fastapi.testclient import TestClient
from sermon import server, analysis, speech
from sermon.punctuation import restore
from sermon.export import stamp


def row(text, i=1, lang="de"):
    return dict(id=i,lang=lang,raw=text,text=text,start=i+.291,end=i+.95,review=False)


def test_timeline():
    spans=[(0,32000),(34000,66000),(70000,90000)]
    result=speech.assign(spans,np.array([[.9,.05],[.83,.08],[.1,.7]]),None)
    assert [r["lang"] for r in result]==["ta","de"]
    assert result[0]["end"]==4.125 and result[1]["start"]==4.375
    assert stamp(59.9999,True)=="00:01:00,000"


def test_voice_conflict():
    spans=[(i*64000,i*64000+48000) for i in range(5)]
    scores=np.array([[.95,.02]]*2+[[.02,.96]]*2+[[.1,.42]])
    voices=np.array([[1.,0.]]*2+[[0.,1.]]*2+[[1.,0.]])
    r=speech.assign(spans,scores,voices)[-1]
    assert r["review"] and r["speaker"]=="A" and r["lang"]=="ta"


def test_switch_inside_unbroken_speech():
    rate = speech.RATE
    spans = [(0, 6*rate)]
    audio = np.ones(6*rate, dtype="float32")
    audio[3*rate+800:3*rate+2400] = 0
    windows = list(speech.voice_windows(spans))
    vectors = np.array([[1.,0.] if (a+b)/2 < 3*rate else [0.,1.]
                        for _,a,b in windows])
    revised = speech.refine(audio, spans, np.eye(2), windows, vectors)
    assert len(revised)==2
    first,second = revised
    assert first[0]==0 and second[1]==6*rate
    assert first[1]==second[0] and 3*rate+800 < first[1] < 3*rate+2400


def test_no_false_cut_for_weak_voice_excursion():
    audio = np.zeros(5*speech.RATE)
    assert speech.voice_cuts(audio,0,len(audio),[(16000,.6),(30000,-.21),(44000,.7)])==[]
    assert list(speech.voice_windows([(0, speech.RATE)]))==[]


def test_language_switch_overrides_familiar_voice():
    rows=speech.assign([(0,32000)],np.array([[.01,.95]]),np.array([[1.,0.]]),np.eye(2))
    assert rows[0]["lang"]=="de" and rows[0]["review"]


def test_reference_durations_and_no_double_counting():
    from sermon.evaluate import metrics
    rows=[dict(start=0,end=1,lang="ta",review=False),
          dict(start=1.1,end=2,lang="de",review=True)]
    actual=metrics(rows,2000,[(100,1150),(200,800)],[(1200,1600)])
    assert actual["tamil"]==dict(ta=.9,de=.05,unassigned=.1,total_seconds=1.05)
    assert actual["german_probes"]["de"]==.4
    with pytest.raises(ValueError):
        metrics(rows[::-1],2000,[])


def test_cadence_no_interior_punctuation():
    assert restore("தேவன் அன்பு",[(0,2),(2,5),(6,11)],[1,2,1])=="தேவன், அன்பு."


def test_references():
    refs=analysis.references([row("Johannes 3,16"),row("யோவான் 3:16",2,"ta"),
        row("Johannes 3,60",3),row("Psalm 23,1–4",4),row("Johannes Kapitel drei Vers sechzehn",5),
        row("மாற்கு பதினாலு இருபத்தெட்டு இருபத்தொன்பது முப்பது முப்பத்தொரு",6,"ta")])
    assert refs[0]["evidence"]==[1,2,5] and refs[0]["valid"]
    assert not refs[1]["valid"]
    assert refs[2]["de"]=="Psalm 23,1–4"
    assert refs[-1]["de"]=="Markus 14,28–31"


def test_split_tamil_ordinal_and_repeated_chapter():
    refs=analysis.references([row("லூக்கா இருபத்த இரண்டாம் அதிகாரம் முப்பத்தொன்று முப்பத்திரண்டு",1,"ta"),
                              row("யோபு இரண்டு நான்காம் இரண்டாம் அதிகாரம் நான்காம் வசனம்",2,"ta")])
    assert [r["de"] for r in refs]==["Lukas 22,31–32","Hiob 2,4"]


def test_status_update_retries_transient_windows_lock(tmp_path,monkeypatch):
    path=tmp_path/"status.json"
    original=type(path).replace
    calls=[]
    def replace(src,target):
        calls.append(target)
        if len(calls)==1:
            raise PermissionError
        return original(src,target)
    monkeypatch.setattr(type(path),"replace",replace)
    server.save(path,{"stage":"test"})
    assert server.read(path)=={"stage":"test"} and len(calls)==2


def test_summary(monkeypatch):
    monkeypatch.setattr(analysis.translate,"available",lambda:False)
    def answer(prompt,data,lang="de",last=False):
        return "தமிழ்" if lang=="ta" else "Text"
    monkeypatch.setattr(analysis,"ask",answer)
    out,refs=analysis.summarize([row("Johannes 3,16")],lambda *a:None)
    assert out["de"]=="Text" and len(refs)==1
    assert [*analysis.chunks(["a","bb","cc"],4)]==["a\nbb\n","cc\n"]


def test_default_summary_uses_14b_for_both_languages(monkeypatch):
    monkeypatch.delenv("SERMON_QWEN",raising=False)
    monkeypatch.delenv("SERMON_TRANSLATOR",raising=False)
    monkeypatch.setenv("SERMON_OLLAMA","http://127.0.0.1:11438")
    models=[]
    def reply(client,url,json):
        models.append(json["model"])
        text="விசுவாசம்" if "மொழிபெயர்க்கவும்" in json["messages"][0]["content"] else "Glaube"
        return analysis.httpx.Response(200,request=analysis.httpx.Request("POST",url),
                                       json={"message":{"content":text}})
    monkeypatch.setattr(analysis.httpx.Client,"post",reply)
    summary,_=analysis.summarize([row("Text")],lambda *a:None)
    assert models==["qwen3:14b-q4_K_M"]*5
    assert summary["ta"]=="விசுவாசம்" and summary["de"]=="Glaube"


@pytest.fixture
def api(tmp_path,monkeypatch):
    monkeypatch.setattr(server,"ARCHIVE",tmp_path)
    monkeypatch.setattr(server.POOL,"submit",lambda fn,*args:fn(*args))
    with TestClient(server.app,base_url="http://127.0.0.1",headers={"X-Sermon":"local"}) as c:
        yield c


def test_reject(api):
    assert "One sermon, two languages." in api.get("/").text
    assert "Bible references" in api.get("/assets/app.js").text
    assert api.get("/api",headers={"host":"remote.example"}).status_code==400
    assert api.post("/api?name=a.mp3",headers={"X-Sermon":""}).status_code==403
    assert api.post("/api?name=a.mp3",content=b"").status_code==400
    assert api.post("/api?name=a.exe",content=b"x").status_code==400
    assert api.delete("/api/unknown").status_code==404
    assert api.get("/api").json()["jobs"]==[]


def test_archive(api,monkeypatch):
    monkeypatch.setenv("SERMON_TAMIL", "whisper")
    monkeypatch.setattr(speech,"decode",lambda path:np.zeros(48000))
    monkeypatch.setattr(speech,"segment",lambda *a:[row("Johannes 3,16"),row("தமிழ்",2,"ta")])
    monkeypatch.setattr(speech,"transcribe",lambda *a:None)
    monkeypatch.setattr(server.punctuation,"punctuate",lambda *a:None)
    def fail(*a):
        raise ConnectionError
    monkeypatch.setattr(analysis,"summarize",fail)
    key=api.post("/api?name=a.wav",content=b"fake").json()["id"]
    url="/api/"+key
    assert api.get(url).json()["warnings"]
    assert "தமிழ்" in api.get(url+"/export/ta.srt").text
    assert "தமிழ்" not in api.get(url+"/export/de.srt").text
    assert "00:00:01,291" in api.get(url+"/export/srt").text
    assert api.get(url+"/audio",headers={"Range":"bytes=0-1"}).content==b"fa"
    monkeypatch.setattr(analysis,"summarize",lambda *a: (dict(de="Hallo",ta="தமிழ்",
        topic_de="Titel",topic_ta="தமிழ்"),[]))
    assert api.post(url+"/summary").is_success
    assert "Hallo" in api.get(url+"/export/md").text
    assert not api.get(url).json()["warnings"]
    fields=dict(topic_de="Titel",topic_ta="தமிழ்",ta="தமிழ்",de="Korrektur")
    assert api.put(url+"/summary",json=fields).json()["automatic_summary"]["de"]=="Hallo"
    assert "Korrektur" in api.get(url+"/export/md").text
    assert api.post(url+"/summary").status_code==409
    assert api.delete(url).is_success
    assert api.get(url).status_code==404
