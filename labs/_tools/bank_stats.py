"""Key statistics of the practice bank and the deck checkpoints.

    uv run _tools/bank_stats.py      (from labs/)

Prints, for assessments/bank.json and the checkpoints in slides/*.html: questions per outcome, key
positions, how often the key is the longest or the shortest option, and the true/false balance.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def report(name: str, items: list[tuple[list[str], int, str]]) -> None:
    pos, extreme, tf = Counter(), 0, Counter()
    singles = 0
    for options, key, kind in items:
        if kind == "tf":
            tf[options[key]] += 1
            continue
        singles += 1
        pos[key] += 1
        lengths = [len(o) for o in options]
        if lengths[key] in (max(lengths), min(lengths)):
            extreme += 1
    print(f"{name}: {len(items)} items, {singles} single-answer")
    print("  key positions:", dict(sorted(pos.items())))
    if singles:
        print(f"  key is longest or shortest: {extreme} of {singles} ({extreme / singles:.0%})")
    if tf:
        print("  true/false keys:", dict(tf))


def main() -> None:
    bank = json.loads((ROOT / "assessments" / "bank.json").read_text(encoding="utf-8"))["questions"]
    print("bank per outcome:", dict(Counter(lo for q in bank for lo in q["lo"])))
    report("bank", [(q["options"], q["correct"][0], q["type"]) for q in bank])
    deck_items = []
    for deck in sorted((ROOT / "slides").glob("*.html")):
        for quiz in re.findall(r'<div class="quiz".*?</div>\s*</div>', deck.read_text(encoding="utf-8"), re.S):
            opts = re.findall(r'<div class="opt"([^>]*)>(.*?)</div>', quiz, re.S)
            texts = [re.sub(r"<[^>]+>", "", t).strip() for _, t in opts]
            key = next(i for i, (attrs, _) in enumerate(opts) if "data-ok" in attrs)
            deck_items.append((texts, key, "single"))
    report("checkpoints", deck_items)


if __name__ == "__main__":
    main()
