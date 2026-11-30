"""Amendment 9 §E (29 Nov 2026): the real-case items with the clinical details withheld.

    python -m ccrl.panel.noclin          # writes artifacts/frozen/noclin/items/{items,sets}.json[l]

Each item is the base rendering of a MedCaseReasoning panel case or a post-freeze case, byte for
byte, except that the vignette is replaced by one sentence saying the details are withheld. The
candidate list, system prompt and answer format are unchanged. A model that reads the case should
fall to about chance (1 in 10); what it keeps is what the candidate list alone gives it.
Not part of the main freeze (`ccrl freeze` covers frozen/items, not this folder).
"""
from __future__ import annotations

import re

from ccrl import paths
from ccrl.util import read_json, read_jsonl, write_json, write_jsonl
from ccrl.workspace import Workspace

WITHHELD = "The clinical details of this case are withheld."
_VIGNETTE = re.compile(r"(Vignette:\n)(.*)(\n\nGive your answer as the JSON object described above\.\s*)$", re.S)
OUT = paths.FROZEN / "noclin" / "items"


def strip(turn: str) -> str:
    m = _VIGNETTE.search(turn)
    if not m:
        raise ValueError("no vignette block in this item")
    return turn[:m.start(2)] + WITHHELD + turn[m.end(2):]


def build(ws: Workspace | None = None) -> dict:
    ws = ws or Workspace(False)
    main = {it["item_id"]: it for it in read_jsonl(ws.items_dir / "items.jsonl")}
    panel = set(read_json(ws.items_dir / "sets.json")["panel"])
    src = [it for i, it in main.items() if i in panel and it["dataset"] == "medcase" and it["transform"] == "base"]
    fresh = ws.frozen / "fresh" / "items" / "items.jsonl"
    if fresh.exists():
        src += [it for it in read_jsonl(fresh) if it["transform"] == "base"]
    out = []
    for it in src:
        new = dict(it, item_id=f"{it['case_id']}::noclin", transform="noclin", turns=[strip(it["turns"][0])])
        out.append(new)
    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT / "items.jsonl", out)
    write_json(OUT / "sets.json", {"noclin": [it["item_id"] for it in out]})
    return {"items": len(out), "fresh": sum(it["case_id"].startswith("fresh-") for it in out)}


if __name__ == "__main__":
    print(build())
