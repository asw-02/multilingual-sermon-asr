import numpy as np
from fastapi.testclient import TestClient
from sermon import routing, server, speech
from sermon.sentences import sentences
from sermon.export import render


def test_context_overrides_weak_guess_but_not_confident_language():
    spans=[(0,1200),(1920,4420),(4490,6590)]
    scores=np.array([[.23,.001],[.01,.38],[.01,.98]])
    parts=routing.resolve(spans,scores,None,{1:[.78,.01],2:[.95,0.]},1000)
    rows=routing.turns(parts)
    assert [r["lang"] for r in rows]==["ta","de"]
    assert rows[0]["parts"][1]["decision"]=="context"
    assert rows[0]["review"] and rows[0]["end"]==4.42


def test_window_barriers_and_speaker_mismatch():
    spans=[(0,2000),(2100,3000),(3100,5000)]
    scores=np.array([[.99,0.],[.05,.001],[0.,.99]])
    windows=dict(routing.windows(spans,scores,None,1000))
    assert windows[1] in [(0,3000),(2100,5000)]
    assert not routing.compatible(dict(lang="ta",speaker="A",end=2),
                                  dict(lang="ta",speaker="B",start=2.1))


def test_sentences_preserve_timing_and_words():
    rows=[dict(id=1,lang="ta",speaker=None,start=0,end=2,text="முதல்",starts=[0],confidence=.5,review=True),
          dict(id=2,lang="ta",speaker="A",start=2.7,end=5,text="கேள்வி? ஆமென்.",starts=[.1,1.3],confidence=.9,review=False),
          dict(id=3,lang="de",speaker="B",start=5,end=7,text="Ja.",starts=[],confidence=.9,review=False)]
    lines=sentences(rows)
    assert [r["text"] for r in lines]==["முதல் கேள்வி?","ஆமென்.","Ja."]
    assert lines[0]["end"]==lines[1]["start"]==4
    assert lines[0]["review"] and lines[0]["sources"]==[1,2]
    assert "முதல் கேள்வி?" in render(dict(rows=rows,sentences=lines),"ta.srt")
    assert render(dict(rows=rows),"de.txt")=="Ja."


def test_vocabulary_and_word_times(monkeypatch):
    from types import SimpleNamespace
    class Decoder:
        def transcribe(self,audio,**kwargs):
            assert "Jakobus" in kwargs["hotwords"] and kwargs["word_timestamps"]
            word=SimpleNamespace(word=" Hallo!",start=.21)
            return [SimpleNamespace(text="Hallo!",words=[word])],None
    monkeypatch.delenv("SERMON_VOCAB",raising=False)
    assert speech.decode_whisper(Decoder(),None,"de",*speech.vocabulary(),["Jakobus 2"])==("Hallo!",[.21])


def test_edit_retains_source_and_protects_stale_saves(tmp_path,monkeypatch):
    monkeypatch.setattr(server,"ARCHIVE",tmp_path)
    folder=tmp_path/("a"*32)
    folder.mkdir()
    row=dict(id=1,lang="de",speaker=None,start=0,end=2,text="Hallo.",raw="Hallo",confidence=.6,review=False)
    server.save(folder/"result.json",dict(rows=[row],summary={"de":"Text"}))
    url="/api/"+folder.name+"/rows/1"
    with TestClient(server.app,base_url="http://127.0.0.1",headers={"X-Sermon":"local"}) as c:
        fields=dict(text="Jakobus 2,1",original="Hallo.")
        saved=c.put(url,json=fields).json()
        assert saved["rows"][0]["raw"]=="Hallo" and saved["summary_stale"]
        assert saved["references"][0]["de"]=="Jakobus 2,1"
        assert saved["sentences"][0]["text"]==fields["text"]
        assert c.put(url,json=fields).status_code==409


def test_german_selection_validated_per_job(tmp_path,monkeypatch):
    monkeypatch.setattr(server,"ARCHIVE",tmp_path)
    monkeypatch.setattr(server,"parakeet_available",lambda:False)
    with TestClient(server.app,base_url="http://127.0.0.1",headers={"X-Sermon":"local"}) as c:
        assert c.post("/api?name=a.mp3&backend=parakeet",content=b"x").status_code==400
        assert c.post("/api?name=a.mp3&backend=other",content=b"x").status_code==400
        seen=[]
        monkeypatch.setattr(server,"parakeet_available",lambda:True)
        monkeypatch.setattr(server,"enqueue",lambda d,name,backend,tamil=None:seen.append(backend))
        for engine in ("parakeet","whisper"):
            assert c.post("/api?name=a.mp3&backend="+engine,content=b"audio").is_success
        assert seen==["parakeet","whisper"]


def test_punctuation_and_words_counted_separately():
    from sermon.evaluate import tokenize
    words,ends=tokenize("என் சகோதரரே, கேளுங்கள். ஆமென்!")
    assert words==["என்","சகோதரரே","கேளுங்கள்","ஆமென்"]
    assert ends=={2,3}


def test_parakeet_word_starts():
    from types import SimpleNamespace
    result=SimpleNamespace(text="Guten Morgen",tokens=[" Gu","ten"," Morgen"],timestamps=[.12,.33,.52])
    net=SimpleNamespace(recognize=lambda audio:result)
    assert speech.decode_parakeet(net,None)==("Guten Morgen",[.12,.52])
    result.timestamps=[]
    assert speech.decode_parakeet(net,None)==("Guten Morgen",[])


def test_controlled_short_clip_with_conflicting_context():
    spans=[(0,1200),(1300,2700)]
    scores=np.array([[.02,.74],[.02,.93]])
    context={0:[.92,.001],1:[.92,.001]}
    parts=routing.resolve(spans,scores,None,context,1000)
    assert parts[0]["lang"]=="ta" and parts[0]["review"]
    assert parts[1]["lang"]=="de"


def test_recover_quiet_gap_preserves_timeline(monkeypatch):
    from faster_whisper import vad
    rate=speech.RATE
    monkeypatch.setattr(vad,"get_speech_timestamps",lambda audio,opts:[{"start":0,"end":len(audio)}])
    monkeypatch.setattr(speech,"language_scores",lambda *a:np.array([[.99,0.]]))
    rows=speech.recover_gaps(np.zeros(7*rate),[(0,2*rate),(5*rate,7*rate)],
                             np.array([[.95,.01],[.89,.01]]),None,None)
    assert len(rows)==1 and rows[0]["parts"][1]["start"]==2
    assert rows[0]["end"]==7


def test_spoken_psalms_and_ranges_agree_across_languages():
    from sermon.analysis import references
    rows=[dict(id=i,text=t) for i,t in enumerate([
        "Psalm hundert sechsundvierzig, Vers sieben.",
        "சங்கீதம் நூற்றில் நாற்பத்தி ஆறு ஏழாம் வசனம்.",
        "சங்கீதம் நூற்ற நாற்பத்த ஆறுாவது அதிகாரம் ஏழாவது வசனம்.",
        "யாக்கோபு இரண்டாம் அதிகாரம் முதலாம் வசனத்திலிருந்து பதிமூன்றாம் வசனம்.",
        "சங்கீதம் ஒன்பதாம் அதிகாரம் பத்தாவது வசனம்."])]
    refs=references(rows)
    assert [r["de"] for r in refs]==["Psalm 146,7","Jakobus 2,1–13","Psalm 9,10"]
    assert refs[0]["evidence"]==[0,1,2]


def test_summary_rejects_new_verse_numbers(monkeypatch):
    from sermon import analysis
    source="சங்கீதம் நூற்றில் நாற்பத்தி ஆறு ஏழாம் வசனம்."
    assert not analysis.invented_reference(source,"Psalm 146,7")
    assert analysis.invented_reference(source,"Psalm 72,7")
    assert analysis.invented_reference("Psalm 146,7","Psalm 146,55")
    prompts=[]
    def reply(client,url,json):
        prompts.append(json["messages"][0]["content"])
        output = "Psalm 72,7" if len(prompts)==1 else "Gott sorgt für die Armen."
        return analysis.httpx.Response(200,request=analysis.httpx.Request("POST",url),
                                       json={"message":{"content":output}})
    monkeypatch.setattr(analysis.httpx.Client,"post",reply)
    assert analysis.ask("Summarize",source)=="Gott sorgt für die Armen."
    assert len(prompts)==2 and "Omit all verse numbers" in prompts[1]


def test_german_default_and_override(monkeypatch):
    monkeypatch.delenv("SERMON_GERMAN", raising=False)
    monkeypatch.setattr(server, "parakeet_available", lambda: True)
    assert server.settings()["backend"] == "parakeet"
    assert server.settings("whisper")["backend"] == "whisper"
    monkeypatch.setenv("SERMON_GERMAN", "whisper")
    assert server.settings()["backend"] == "whisper"
    assert server.settings("parakeet")["backend"] == "parakeet"
    monkeypatch.delenv("SERMON_GERMAN")
    monkeypatch.setattr(server, "parakeet_available", lambda: False)
    assert server.settings()["backend"] == "whisper"


def test_german_recovery(monkeypatch):
    monkeypatch.delenv("SERMON_GERMAN", raising=False)
    loads = []
    def fail(*args):
        raise RuntimeError("model unavailable")

    def run(backend=None):
        rows = [dict(lang="de",start=i*2,end=i*2+2,review=False) for i in range(2)]
        speech.transcribe(np.zeros(4*speech.RATE),rows,lambda *args: None,True,backend)
        return [(r["asr_engine"],r["raw"]) for r in rows]

    monkeypatch.setattr(speech,"whisper",lambda name: loads.append(name) or object())
    monkeypatch.setattr(speech,"decode_whisper",lambda *args: ("W",[]))
    monkeypatch.setattr(speech,"parakeet",object)
    monkeypatch.setattr(speech,"decode_parakeet",lambda *args: ("P",[]))
    assert run() == [("parakeet","P")]*2
    assert not loads
    replies = iter(["","","P"])
    monkeypatch.setattr(speech,"decode_parakeet",lambda *args: (next(replies),[]))
    assert run() == [("whisper","W"),("parakeet","P")]
    monkeypatch.setattr(speech,"decode_parakeet",fail)
    assert run() == [("whisper","W")]*2
    monkeypatch.setattr(speech,"parakeet",fail)
    assert run() == [("whisper","W")]*2
    assert run("whisper") == [("whisper","W")]*2
    assert len(loads) == 4
