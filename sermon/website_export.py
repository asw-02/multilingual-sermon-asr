"""Export reviewed V3 archive jobs or process a website song batch locally."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import httpx

from .embeddings import local_embeddings, write_atomic
from .exchange import compact, decode_vector, profile, read_request, sha256, song_result, validate_shape


def segment(row):
    text = " ".join(row["text"].split())
    start, end = round(row["start"] * 1000), round(row["end"] * 1000)
    if not text or not 0 <= start < end:
        raise ValueError(f"Check text and times in row {row['id']}")
    out = dict(startMs=start, endMs=end, lang=row["lang"], text=text)
    offsets = row.get("starts") or []
    if not row.get("edited") and len(offsets) == len(text.split(" ")) and all(
        type(t) in (float, int) and math.isfinite(t) for t in offsets
    ):
        times = [round((row["start"] + t) * 1000) for t in offsets]
        if start <= times[0] and all(a < b for a, b in zip(times, times[1:] + [end])):
            out["wordStartsMs"] = times
    return out


def passages(segments):
    """V1 exports have no chapters yet. Keep interpreted turns on the same timeline."""
    first = 0
    end = 0
    text = ""
    for index, row in enumerate(segments):
        line = f"{row['lang']}: {row['text']}"
        if text and (max(end, row["endMs"]) - segments[first]["startMs"] > 90000
                     or len(text) + 1 + len(line) > 900):
            yield first, index - first, text
            first, end, text = index, 0, ""
        text = text + "\n" + line if text else line
        end = max(end, row["endMs"])
    if text:
        yield first, len(segments) - first, text


def sermon_result(record, audio_hash, digest, embed):
    if record.get("pipeline") != 3 or not record.get("rows"):
        raise ValueError("Select a finished V3 archive job")
    if record.get("summary_stale"):
        raise ValueError("Review or regenerate the outdated summary first")
    rows = sorted(record["rows"], key=lambda r: r["start"])
    indices = {r["id"]: i for i, r in enumerate(rows)}
    if len(indices) != len(rows):
        raise ValueError("Duplicate archive row ID")
    segments = [segment(row) for row in rows]
    duration = round(record["duration"] * 1000)
    if any(s["endMs"] > duration for s in segments):
        raise ValueError("Segment outside the recording")
    references = []
    for ref in record["references"]:
        if not ref["valid"] or not ref["evidence"]:
            raise ValueError("Correct the Bible reference before exporting")
        for source in ref["evidence"]:
            if source not in indices:
                raise ValueError("Bible reference without matching segment")
            references.append(dict(ref=ref["de"], segment=indices[source]))
    summary = record.get("summary")
    if summary:
        summary = dict(topicDe=summary["topic_de"], topicTa=summary["topic_ta"],
                       de=summary["de"], ta=summary["ta"],
                       model="manual" if record.get("edited") else record["models"].rsplit(" · ", 1)[-1])
    chunks = []
    for first, count, text in passages(segments):
        vector = embed(text)
        decode_vector(vector)
        chunks.append(dict(first=first, count=count, textSha256=sha256(text), vector=vector))
    result = dict(type="sermon", version=1, profile=profile(digest), audioSha256=audio_hash,
                  durationMs=duration, asrModels=record["models"], segments=segments,
                  references=references, summary=summary, chapters=[], chapterModel=None, chunks=chunks)
    validate_shape(result)
    return result


def audio_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def export_job(directory, digest, embed, reviewed_version=None):
    [audio] = directory.glob("source.*")
    status = directory / "status.json"
    if json.loads(status.read_bytes()).get("state") != "done":
        raise ValueError("Wait until the archive job has finished")
    path = directory / "result.json"
    snapshot = path.read_bytes()
    record = json.loads(snapshot)
    if reviewed_version is not None and sha256(compact(record)) != reviewed_version:
        raise ValueError("The transcript changed. Reload and review it again.")
    audio_hash = audio_digest(audio)
    data = sermon_result(record, audio_hash, digest, embed)
    if (path.read_bytes() != snapshot or json.loads(status.read_bytes()).get("state") != "done"
            or audio_digest(audio) != audio_hash):
        raise ValueError("Archive changed during export. Review it again.")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("sermon", "songs"))
    parser.add_argument("source", type=Path, help="Archive job directory or songs-request JSON")
    parser.add_argument("output", type=Path, help="New .json file outside the archive")
    parser.add_argument("--reviewed", action="store_true", help="Confirm transcript, references and summary review")
    args = parser.parse_args()
    digest = os.getenv("LOCAL_EMBEDDING_WEIGHTS_SHA256", "")
    if args.kind == "sermon" and not args.reviewed:
        parser.error("Check the transcript, summary and references, then pass --reviewed")
    if (args.output.suffix.lower() != ".json" or args.output.exists()
            or args.output.resolve().is_relative_to(args.source.resolve())):
        parser.error("Choose a new JSON file outside the archive job")
    try:
        request = read_request(args.source, digest) if args.kind == "songs" else None
        with local_embeddings(digest) as embed:
            data = song_result(request, embed) if request else export_job(args.source, digest, embed)
        write_atomic(args.output, compact(data).encode("utf-8"), replace=False)
    except httpx.HTTPError:
        parser.error("Local Ollama request failed. Check the service and input length.")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
