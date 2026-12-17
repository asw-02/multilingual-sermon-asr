import json


def stamp(t,ms=False):
    s,m = divmod(round(t*1000),1000)
    return f"{s//3600:02}:{s//60%60:02}:{s%60:02}" + (f",{m:03}" if ms else "")


def render(result,kind):
    if kind=="json":
        return json.dumps(result,ensure_ascii=False,indent=2)
    rows = [r for r in result["rows"] if r["text"] and
            ("." not in kind or kind.startswith(r["lang"]))]
    if kind.endswith("srt"):
        return "".join(f"{i}\n{stamp(r['start'],True)} --> {stamp(r['end'],True)}\n{r['text']}\n\n"
                       for i,r in enumerate(rows,1))
    if kind.endswith("txt"):
        return "\n".join(r["text"] for r in rows)
    out = ["# "+result["name"],"## Bible references"]
    times = {r["id"]:stamp(r["start"]) for r in result["rows"]}
    for ref in result["references"]:
        label = " · review" if ref["inferred"] or not ref["valid"] else ""
        out.append(f"- {ref['de']} · {ref['ta']}{label} · "+", ".join(times[i] for i in ref["evidence"]))
    if not result["references"]:
        out.append("No references detected.")
    summary = result["summary"]
    if summary:
        out.extend(["## "+summary["topic_de"]+" · "+summary["topic_ta"],
                    "Edited version" if result.get("edited") else "Automatic draft · review before sharing",
                    "### Tamil",summary["ta"],"### German",summary["de"]])
    out.extend(result["warnings"])
    out.append("## Transcript")
    out.extend(f"**{stamp(r['start'])} · {r['lang'].upper()}** {r['text']}" for r in rows)
    return "\n\n".join(out)
