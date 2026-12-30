import json
from contextlib import nullcontext

import httpx
import pytest

from sermon import embeddings, website_export
from sermon.exchange import (
    CONTRACT, LIMIT, decode_vector, encode_vector, read_request, sha256, song_result, validate_shape,
)
from sermon.website_export import export_job, passages, segment, sermon_result

EXAMPLES = CONTRACT / "examples"
TEST_DIGEST = "0" * 64


def example(name):
    return json.loads((EXAMPLES / (name + ".json")).read_bytes())


def unit(index):
    values = [0.] * 4096
    values[index] = 2.
    values[-1] = 1.
    return encode_vector(values)


def archive():
    # Noncontiguous row IDs and archive-only metadata must not escape.
    rows = []
    for i, s in enumerate(example("sermon")["segments"]):
        rows.append(dict(id=42 + 2*i, lang=s["lang"], text=s["text"],
                         start=s["startMs"]/1000, end=s["endMs"]/1000,
                         starts=[n/1000 for n in s.get("wordStartsMs", [])], raw="not for export"))
    return dict(pipeline=3, rows=rows[::-1], duration=11., models="synthetic-ta-de",
                references=[dict(de="Psalm 23", valid=True, evidence=[42])], summary=None)


def test_contract_and_roundtrip():
    for name in ("sermon", "songs-request", "songs-result"):
        validate_shape(example(name))
    request = read_request(EXAMPLES / "songs-request.json", TEST_DIGEST)
    texts = []
    result = song_result(request, lambda text: texts.append(text) or unit(len(texts)))
    assert result == example("songs-result")
    assert texts == [item["text"] for item in request["songs"][0]["variants"]]
    sermon = example("sermon")
    sermon["summary"] = None
    assert sermon_result(archive(), sha256("cgm-test-audio-v1"), TEST_DIGEST, lambda _: unit(0)) == sermon


def test_reject_request_before_inference(tmp_path):
    path = tmp_path / "request.json"
    raw = (EXAMPLES / "songs-request.json").read_bytes()
    for payload in (raw.replace(b'"type":', b'"type":"duplicate","type":'),
                    raw.replace(b'"version": 1', b'"version": 2'),
                    raw.replace(b'"original"', b'"de"'),
                    raw.replace(b'Testeintrag', b'Changed'),
                    raw.replace(b'"nr"', b'"unknown"'),
                    b' ' * (LIMIT + 1)):
        path.write_bytes(payload)
        with pytest.raises(ValueError):
            read_request(path, TEST_DIGEST)
    with pytest.raises(ValueError, match="profile"):
        read_request(EXAMPLES / "songs-request.json", "a" * 64)


def test_times_and_review():
    row = dict(id=1, lang="de", text="Zwei  Wörter", start=12, end=13, starts=[0, .4])
    assert segment(row)["wordStartsMs"] == [12000, 12400]
    for patch in (dict(edited=True), dict(starts=[0]), dict(starts=[0, 0]), dict(starts=[0, 1])):
        assert "wordStartsMs" not in segment({**row, **patch})
    with pytest.raises(ValueError, match="row"):
        segment({**row, "text": " "})
    for change in (dict(summary_stale=True), dict(references=[dict(valid=False)]),
                   dict(references=[dict(valid=True, evidence=[7])])):
        with pytest.raises(ValueError):
            sermon_result({**archive(), **change}, sha256("audio"), TEST_DIGEST, lambda _: pytest.fail())


def test_overlaps_and_boundaries():
    def row(start, end, text):
        return dict(startMs=start, endMs=end, text=text, lang="ta")
    rows = [row(0, 5000, "x" * 890), row(1000, 2000, "a"), row(3000, 90000, "z"), row(91000, 95000, "w")]
    assert [(first, count) for first, count, _ in passages(rows)] == [(0, 2), (2, 1), (3, 1)]


def test_export_detects_edits(tmp_path):
    (tmp_path / "source.mp3").write_bytes(b"fixture")
    (tmp_path / "status.json").write_text('{"state":"done"}')
    path = tmp_path / "result.json"
    path.write_text(json.dumps(archive()))

    def edit(_):
        path.write_text("{}")
        return unit(0)

    with pytest.raises(ValueError, match="changed"):
        export_job(tmp_path, TEST_DIGEST, edit)


def test_reviewed_export_cli(monkeypatch, tmp_path):
    source = tmp_path / "job"
    source.mkdir()
    (source / "source.mp3").write_bytes(b"fixture")
    (source / "status.json").write_text('{"state":"done"}')
    record = archive()
    record.update(edited=True, summary=dict(topic_de="Titel", topic_ta="தலைப்பு", de="Beispiel", ta="மாதிரி"))
    (source / "result.json").write_text(json.dumps(record))
    out = tmp_path / "sermon.json"
    digest = "a" * 64
    monkeypatch.setenv("LOCAL_EMBEDDING_WEIGHTS_SHA256", digest)
    monkeypatch.setattr(website_export, "local_embeddings", lambda _: nullcontext(lambda _: unit(0)))
    args = ["website_export", "sermon", str(source), str(out)]
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit):
        website_export.main()
    assert not out.exists()
    args.append("--reviewed")
    website_export.main()
    data = json.loads(out.read_bytes())
    assert data["summary"]["model"] == "manual" and data["summary"]["ta"] == "மாதிரி"
    assert data["audioSha256"] == sha256("fixture")
    assert data["profile"]["weightsSha256"] == digest
    with pytest.raises(FileExistsError):
        embeddings.write_atomic(out, b"overwrite", replace=False)
    assert json.loads(out.read_bytes()) == data


def test_local_model_cache_and_digest(monkeypatch, tmp_path):
    digest = "a" * 64
    calls = []

    def respond(request):
        assert request.url.host == "127.0.0.1"
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": embeddings.MODEL, "digest": digest}]})
        assert request.url.path == "/api/embed"
        payload = json.loads(request.content)
        assert payload["truncate"] is False
        calls.append(payload["input"])
        return httpx.Response(200, json={"embeddings": [[1.] + [0.] * 4095]})

    client = httpx.Client
    monkeypatch.setattr(embeddings.httpx, "Client", lambda **kw: client(**kw, transport=httpx.MockTransport(respond)))
    monkeypatch.setenv("SERMON_OLLAMA", "http://127.0.0.1:11438")
    for wrong in ("b" * 64, TEST_DIGEST):
        with pytest.raises(ValueError), embeddings.local_embeddings(wrong, tmp_path):
            pytest.fail()
    with embeddings.local_embeddings(digest, tmp_path) as embed:
        assert embed("test") == embed("test") == unit(0)
        path = next(p for p in tmp_path.rglob("*") if p.is_file())
        assert "test" not in path.read_text()
        path.write_text("invalid")
        assert embed("test") == unit(0)
    assert calls == ["test", "test"]
    monkeypatch.setenv("SERMON_OLLAMA", "https://example.org")
    with pytest.raises(ValueError), embeddings.local_embeddings(digest, tmp_path):
        pytest.fail()


def test_invalid_vectors():
    for values in ([1.] * 1024, [0.] * 4096, [float("nan")] * 4096):
        with pytest.raises(ValueError):
            encode_vector(values)
    with pytest.raises(ValueError):
        decode_vector("AAAA")


def test_website_endpoints(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from sermon import server

    monkeypatch.setattr(server, "ARCHIVE", tmp_path)
    digest = "a" * 64
    monkeypatch.setenv("LOCAL_EMBEDDING_WEIGHTS_SHA256", digest)
    calls = []
    monkeypatch.setattr(server, "local_embeddings",
                        lambda _: nullcontext(lambda text: calls.append(text) or unit(0)))
    source = tmp_path / ("b" * 32)
    source.mkdir()
    (source / "source.mp3").write_bytes(b"fixture")
    (source / "status.json").write_text('{"state":"done"}')
    path = source / "result.json"
    path.write_text(json.dumps(archive()))
    route = "/api/" + source.name
    with TestClient(server.app, base_url="http://127.0.0.1") as client:
        version = client.get(route).json()["websiteVersion"]
        url = route + "/website?version=" + version
        assert client.post(url).status_code == 403
        client.headers.update({"X-Sermon": "local"})
        assert client.post(url).status_code == 400
        response = client.post(url + "&reviewed=true")
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        assert response.json()["audioSha256"] == sha256("fixture")
        assert "raw" not in response.json()["segments"][0]
        path.write_text(json.dumps({**archive(), "edited": True}))
        assert client.post(url + "&reviewed=true").status_code == 422
        assert len(calls) == 1
        assert not server.exchange_running and not server.active
        song_url = "/api/website/songs"
        assert client.post(song_url, content=b"bad").status_code == 415
        assert client.post(song_url, json=example("songs-request")).status_code == 422
        assert len(calls) == 1
        batch = example("songs-request")
        batch["profile"]["weightsSha256"] = digest
        from sermon.exchange import compact
        batch["batchId"] = sha256(compact([batch["profile"]["id"], digest, [
            [song["songId"], song["nr"], item["variant"], item["sourceHash"]]
            for song in batch["songs"] for item in song["variants"]
        ]]))
        result = client.post(song_url, json=batch)
        assert result.status_code == 200
        assert result.json() == song_result(batch, lambda _: unit(0))
        assert len(calls) == 4 and "Testeintrag" not in result.text


def test_embedding_smoke_check(monkeypatch, capsys):
    from sermon import check_embedding
    calls = []

    def fixture(digest, cache):
        assert digest == "c" * 64 and cache.is_dir()
        return nullcontext(lambda text: calls.append(text) or unit(0))

    monkeypatch.setenv("LOCAL_EMBEDDING_WEIGHTS_SHA256", "c" * 64)
    monkeypatch.setattr(check_embedding, "local_embeddings", fixture)
    check_embedding.main()
    assert len(set(calls)) == 2
    assert capsys.readouterr().out.count("1024 dimensions") == 2
