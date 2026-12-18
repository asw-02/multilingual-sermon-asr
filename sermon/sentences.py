"""Build display sentences without replacing any ASR text or its timestamps."""
import re
from .routing import compatible


def groups(rows, limit=45):
    group = []
    voice = None
    for row in rows:
        if group and (not compatible(group[-1],row) or row["end"]-group[0]["start"]>limit
                      or (voice and row.get("speaker") and row.get("speaker")!=voice)
                      or not row["text"] or not group[-1]["text"]):
            yield group
            group, voice = [], None
        group.append(row)
        voice = voice or row.get("speaker")
    if group:
        yield group


def pieces(row):
    """Split only at observed word times. Fall back to the intact clip if edited."""
    words = row["text"].split()
    starts = row.get("starts",[])
    start, end = row["start"], row["end"]
    left = 0
    if len(starts)==len(words) and not row.get("edited"):
        for i,word in enumerate(words[:-1],1):
            if not re.search(r'[.!?…][»”"’)]*$',word) or re.fullmatch(r'\d+\.|[A-Z]\.|z\.B\.|bzw\.',word):
                continue
            boundary = round(row["start"]+starts[i],3)
            if start < boundary < end:
                yield start,boundary," ".join(words[left:i])
                start,left = boundary,i
    yield start,end," ".join(words[left:])


def sentences(rows):
    out = []
    for group in groups(rows):
        line = None
        for row in group:
            for a,b,text in pieces(row):
                if line is None:
                    line = dict(id=len(out)+1, sources=[], start=a, end=b, text="",
                                lang=row["lang"], speaker=row.get("speaker"), review=False,
                                confidence=row.get("confidence",0.))
                    out.append(line)
                line["text"] = (line["text"]+" "+text).strip()
                line["end"] = b
                line["sources"].append(row["id"])
                line["review"] |= row["review"]
                line["speaker"] = line["speaker"] or row.get("speaker")
                line["confidence"] = min(line["confidence"],row.get("confidence",0.))
                if re.search(r'[.!?…][»”"’)]*$',text):
                    line = None
    return out
