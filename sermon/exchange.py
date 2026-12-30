"""Versioned church-site files. No audio, credentials or archive internals on the wire."""
import base64
import hashlib
import json
import math
from pathlib import Path
import struct

from jsonschema import Draft7Validator

CONTRACT = Path(__file__).resolve().parents[1] / "docs" / "church-site"
SCHEMA = json.loads((CONTRACT / "exchange-v1.schema.json").read_text(encoding="utf-8"))
VALIDATOR = Draft7Validator(SCHEMA)
LIMIT = 8 * 1024 * 1024
DIMENSIONS = 1024
PROFILE = "qwen3-embedding-8b-doc1024-v1"


def profile(digest):
    return dict(id=PROFILE, weightsSha256=digest, dimensions=DIMENSIONS, encoding="f32le-base64")


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compact(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def decode_vector(encoded):
    raw = base64.b64decode(encoded, validate=True)
    if len(raw) != DIMENSIONS * 4 or base64.b64encode(raw).decode() != encoded:
        raise ValueError("Invalid vector encoding")
    vector = struct.unpack("<1024f", raw)
    if not 0.999 <= math.hypot(*vector) <= 1.001:
        raise ValueError("Expected a finite unit vector")
    return vector


def encode_vector(values):
    if len(values) != 4096 or not all(type(v) in (float, int) and math.isfinite(v) for v in values):
        raise ValueError("Expected 4096 finite model outputs")
    prefix = values[:DIMENSIONS]
    norm = math.hypot(*prefix)
    if not norm or not math.isfinite(norm):
        raise ValueError("Cannot normalize embedding")
    raw = struct.pack("<1024f", *(x / norm for x in prefix))
    return base64.b64encode(raw).decode("ascii")


def validate_shape(data):
    # Schema diagnostics may include the user's entire document.
    error = next(VALIDATOR.iter_errors(data), None)
    if error:
        raise ValueError("Invalid church-site v1 document")
    if len(compact(data).encode("utf-8")) > LIMIT:
        raise ValueError("File exceeds 8 MiB")


def read_request(path, digest):
    with path.open("rb") as source:
        raw = source.read(LIMIT + 1)
    return parse_request(raw, digest)


def parse_request(raw, digest):
    if len(raw) > LIMIT:
        raise ValueError("File exceeds 8 MiB")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(data, dict) or data.get("type") != "songs-request":
        raise ValueError("Expected a songs-request")
    validate_shape(data)
    if data["profile"] != profile(digest):
        raise ValueError("Different embedding profile")
    previous = 0
    tuples = []
    for song in data["songs"]:
        song_id, nr = song["songId"], song["nr"]
        variants = [v["variant"] for v in song["variants"]]
        allowed = ["original", "de", "taLatin"] if nr.startswith("ta-") else ["original"]
        if song_id <= previous or variants[0] != "original" or variants != [v for v in allowed if v in variants]:
            raise ValueError("Unexpected song or variant order")
        previous = song_id
        for item in song["variants"]:
            title, _, lyrics = item["text"].partition("\n")
            if not title.strip() or not lyrics.strip() or item["sourceHash"] != sha256(
                compact(dict(title=title, songtext=lyrics))
            ):
                raise ValueError(f"Stale text for song {song_id}")
            tuples.append([song_id, nr, item["variant"], item["sourceHash"]])
    if data["batchId"] != sha256(compact([PROFILE, digest, tuples])):
        raise ValueError("Unexpected batch ID")
    return data


def song_result(request, embed):
    songs = []
    for song in request["songs"]:
        variants = []
        for item in song["variants"]:
            vector = embed(item["text"])
            decode_vector(vector)
            variants.append(dict(variant=item["variant"], sourceHash=item["sourceHash"], vector=vector))
        songs.append(dict(songId=song["songId"], nr=song["nr"], variants=variants))
    result = dict(type="songs-result", version=1, profile=request["profile"],
                  batchId=request["batchId"], songs=songs)
    validate_shape(result)
    return result
