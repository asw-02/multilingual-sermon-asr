"""Second-pass language detection, bounded by reliable speaker/language switches."""
import numpy as np


def evidence(scores, affinity):
    voices, anchors = [], []
    for i, p in enumerate(scores):
        voice = None
        if affinity is not None:
            v = affinity[i]
            if max(v) > .25 and abs(v[0]-v[1]) > .12:
                voice = int(v.argmax())
        voices.append(voice)
        anchors.append(int(p.argmax()) if max(p) >= .8 else voice)
    return voices, anchors


def windows(spans, scores, affinity, rate):
    """Expand weak observations symmetrically, never past opposing anchors."""
    voices, anchors = evidence(scores, affinity)
    for i, (a, b) in enumerate(spans):
        if max(scores[i]) >= .8 or (voices[i] is not None and
                max(affinity[i]) >= .53 and abs(affinity[i, 0]-affinity[i, 1]) >= .25):
            continue
        left = right = i
        anchor = anchors[i]
        while spans[right][1]-spans[left][0] < rate*12:
            options = []
            for k in (left-1, right+1):
                if not 0 <= k < len(spans):
                    continue
                if anchor is not None and anchors[k] not in (None, anchor):
                    continue
                start, end = spans[k]
                gap = spans[left][0]-end if k < i else start-spans[right][1]
                width = max(spans[right][1], end)-min(spans[left][0], start)
                if gap <= rate*1.5 and width <= rate*16:
                    options.append((max(b-start, end-a), k))
            if not options:
                break
            _, k = min(options)
            left, right = min(left,k), max(right,k)
            if anchors[k] is not None:
                anchor = anchors[k]
        yield i, (spans[left][0], spans[right][1])


def resolve(spans, scores, affinity, context, rate):
    voices, _ = evidence(scores, affinity)
    parts = []
    for i, ((a,b), p, voice) in enumerate(zip(spans, scores, voices)):
        lang = int(p.argmax())
        source = "clip"
        conflict = voice is not None and voice != lang
        extra = context.get(i)
        if conflict and p[lang] < .8:
            # A distant reader or a bilingual speaker can resemble a familiar
            # voice. Require both the segment and its context to agree.
            if extra is not None and p[lang] >= .55 and extra[lang] >= .90:
                source = "confirmed"
            else:
                lang, source = voice, "voice"
        if extra is not None and voice is None and max(p) < (.8 if b-a < 2*rate else .6):
            # Do not let a surrounding monologue overrule clear local language.
            if max(extra) >= max(.18, max(p) + .05) and abs(extra[0]-extra[1]) > .15:
                lang, source = int(np.argmax(extra)), "context"
        reliable = (voice is not None and affinity[i,voice] > .53
                    and abs(affinity[i,0]-affinity[i,1]) > .30)
        flag = bool((conflict and (p[1-lang]>.2 or voice!=lang)) or
                    (p[lang]<.60 and not reliable) or b-a < rate)
        parts.append(dict(start=round(a/rate,3), end=round(b/rate,3),
                          lang=("ta","de")[lang], speaker=None if voice is None else "AB"[voice],
                          confidence=round(float(p[lang]),4), review=flag, decision=source,
                          scores=[round(float(t),4) for t in p],
                          context=None if extra is None else [round(float(t),4) for t in extra]))
    return parts


def compatible(left, right):
    return (left["lang"] == right["lang"] and right["start"]-left["end"] <= 1.2
            and (not left.get("speaker") or not right.get("speaker") or left.get("speaker")==right.get("speaker")))


def turns(parts):
    """Prefer a natural pause after 8 s, keep short fragments with their neighbours."""
    rows = []
    for p in parts:
        prev = rows[-1] if rows else None
        if (prev and compatible(prev,p) and p["end"]-prev["start"] <= 18 and
                not (prev["end"]-prev["start"] >= 8 and p["start"]-prev["end"] >= .45)):
            prev["parts"].append(p)
            prev.update(end=p["end"], speaker=prev["speaker"] or p["speaker"],
                        confidence=min(prev["confidence"],p["confidence"]),
                        review=prev["review"] or p["review"])
        else:
            rows.append(dict(id=len(rows)+1, parts=[p], **{k:p[k] for k in
                ("start","end","speaker","lang","confidence","review")}))
    return rows
