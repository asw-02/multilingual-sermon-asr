import numpy as np
import pytest
from sermon import reading, voices, speech, server
from sermon.export import render
from fastapi.testclient import TestClient


def line(i,text,lang="de",speaker="B"):
    return dict(id=i,start=i*2,end=i*2+2,lang=lang,speaker=speaker,review=False,
                confidence=.9,text=text,sources=[i],raw=text)


def test_two_tamil_voices_and_a_german_voice():
    spans=[(i*3000,i*3000+2000) for i in range(9)]
    scores=np.array([[.9,.05]]*6+[[.02,.92]]*3)
    vectors=np.repeat(np.eye(3),3,axis=0)
    profiles=voices.profiles(spans,scores,vectors,1000)
    speakers,affinity=voices.evidence(vectors,profiles,spans,scores,1000)
    assert len(set(speakers))==3
    assert list(affinity.argmax(1))==[0]*6+[1]*3
    assert voices.profiles(spans,scores,None,1000) is None


def test_same_language_voice_boundary():
    rate=speech.RATE
    sp=[(0,6*rate)]
    ws=list(speech.dense_windows(sp))
    features=np.array([np.eye(3)[int(a+b>=6*rate)] for _,a,b in ws])
    audio=np.ones(6*rate)
    audio[3*rate-800:3*rate+800]=0
    cuts=voices.changes(audio,sp,ws,features,np.eye(3),rate)
    assert len(cuts)==2 and cuts[0][1]==cuts[1][0]
    assert abs(cuts[0][1]-3*rate)<800


def test_join_keeps_sources():
    lines=[line(1,"Wenn wir beten."),line(2,"Dann hören wir."),line(3,"Amen.")]
    result=reading.build(lines,{"1":"COMMA","2":"SPACE"})
    assert result[0]["text"]=="Wenn wir beten, dann hören wir."
    assert result[0]["sources"]==[1,2] and result[0]["marks"]==[2,4]
    assert result[1]["text"]=="Amen." and lines[0]["text"]=="Wenn wir beten."
    assert "dann" in render(dict(rows=lines,reading=result),"de.txt")
    assert "Dann" in render(dict(rows=lines,reading=result),"de.srt")


@pytest.mark.parametrize("next_line",[line(2,"Hallo."),line(2,"Text","ta"),line(2,"Text",speaker="C"),
                                         line(2,"Text",speaker=None),line(7,"Text")])
def test_barriers(next_line):
    assert not reading.candidate(line(1,"Wir"),next_line)


def test_fragments(monkeypatch):
    lines=[line(1,"வேத வசனம்.","ta","A"),line(2,"பார்க்கிறோம்.","ta","A")]
    monkeypatch.setattr(reading,"classify",lambda batch:{"1":"SPACE"})
    out,info=reading.edit(lines,lambda *a:None)
    assert info["complete"] and out[0]["text"]=="வேத வசனம் பார்க்கிறோம்."
    assert reading.combine("Glaubens-","leben","WORD")=="Glaubensleben"
    assert reading.combine("Glauben","und","WORD") is None


def test_invalid_generation_preserves_source(monkeypatch):
    def bad(*a,**kw):
        import httpx
        return httpx.Response(200,request=httpx.Request("POST","http://localhost"),
                              json={"message":{"content":'{"1":"add Psalm 72"}'}})
    monkeypatch.setattr(reading.httpx.Client,"post",bad)
    rows=[line(1,"Wir."),line(2,"Glauben.")]
    view,info=reading.edit(rows,lambda *a:None)
    assert len(view)==2 and not info["complete"]


def test_edit_invalidates_local_joins(tmp_path,monkeypatch):
    monkeypatch.setattr(server,"ARCHIVE",tmp_path)
    d=tmp_path/("a"*32)
    d.mkdir()
    rows=[line(1,"Wenn."),line(2,"Wir beten."),line(3,"Dann."),line(4,"Hören wir.")]
    decisions={"1":"SPACE","3":"SPACE"}
    server.save(d/"result.json",dict(rows=rows,sentences=rows,summary=None,
                reading=reading.build(rows,decisions),editor=dict(decisions=decisions)))
    with TestClient(server.app,base_url="http://localhost",headers={"X-Sermon":"local"}) as api:
        res=api.put("/api/"+d.name+"/rows/1",json=dict(original="Wenn.",text="Hört auf."))
    assert res.json()["editor"]["decisions"]=={"3":"SPACE"}
    assert res.json()["rows"][0]["raw"]=="Wenn."


def test_track_paragraphs_preserve_non_contiguous_audio():
    rows=[line(1,"முதல்.","ta","A"),line(2,"Erstens."),line(3,"இரண்டு.","ta","A"),line(4,"Zweitens.")]
    out=reading.paragraphs(reading.build(rows,{}))
    assert len(out)==2 and out[0]["ranges"]==[[2,4],[6,8]]
    assert out[1]["marks"]==[4,8] and out[1]["sources"]==[2,4]
    rows[2]["speaker"]="C"
    assert len(reading.paragraphs(reading.build(rows,{})))==4


def test_context_and_local_detection_agree_over_weak_voice():
    from sermon.routing import resolve
    result=resolve([(0,1100)],np.array([[.001,.65]]),np.array([[.45,.29]]),
                   {0:[.01,.94]},1000)
    assert result[0]["lang"]=="de" and result[0]["decision"]=="confirmed"
    assert result[0]["review"]


def test_retry_retains_primary_and_does_not_add_neighbour_audio():
    row=line(1,"Hören.")
    def second(x):
        assert len(x)==24000 and not x[:4000].any() and not x[-4000:].any()
        return "Hört.",[.3]
    speech.recheck(row,np.ones(16000),second)
    assert row["text"]=="Hören." and row["alternative"]=="Hört." and row["review"]
    row["text"]=""
    speech.recheck(row,np.ones(16000),second)
    assert row["text"]=="Hört." and row["starts"]==[.05]


def test_summary_title_guard():
    from sermon.analysis import short_title
    assert short_title("ஒரு தலைப்பு. அடுத்த வாக்கியம்.")=="ஒரு தலைப்பு"
    with pytest.raises(ValueError):
        short_title("தலைப்பு "*14)
