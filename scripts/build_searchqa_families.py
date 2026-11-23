#!/usr/bin/env python
"""EvoMoSkill command-line utility."""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SPLIT = os.path.join(ROOT, "data", "searchqa_split")
DEFAULT_OUT = os.path.join(ROOT, "evomoskill", "data", "searchqa_family_map.json")

RULES: list[tuple[str, str]] = [
    ("qa_date",   r"\b(what year|which year|in \d{4}|date|day|month|decade|"
                  r"century|holiday|anniversary|born in \d|died in \d|"
                  r"how many|how much|number of|age|percentage|percent)\b"),
    ("qa_place",  r"\b(city|cities|country|countries|state|island|capital|"
                  r"where|river|mountain|ocean|town|nation|province|location)\b"),
    ("qa_work",   r"\b(film|movie|book|novel|album|song|show|series|miniseries|"
                  r"play|musical|opera|magazine|newspaper|band|sitcom|cartoon|"
                  r"comic)\b"),
    ("qa_person", r"\b(who|he |she |his |her |him |man |woman |actor|actress|"
                  r"author|singer|president|director|founder|painter|artist|"
                  r"composer|poet|king|queen|captain|dr\.)\b"),
]


def family_of(question: str) -> str:
    q = (question or "").lower()
    for name, pat in RULES:
        if re.search(pat, q):
            return name
    return "qa_other"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split-dir", default=DEFAULT_SPLIT,
                    help="Materialized SearchQA split containing train/val/test/items.json")
    ap.add_argument("--output", default=DEFAULT_OUT, help="Family-map JSON to write")
    ap.add_argument("--check", action="store_true",
                    help="Compare against --output without modifying it")
    args = ap.parse_args()
    out: dict[str, str] = {}
    for split in ("train", "val", "test"):
        with open(os.path.join(args.split_dir, split, "items.json"), encoding="utf-8") as f:
            items = json.load(f)
        c = Counter()
        for it in items:
            fam = family_of(str(it.get("question") or ""))
            out[str(it["id"])] = fam
            c[fam] += 1
        print(split, dict(c.most_common()))
    if args.check:
        with open(args.output, encoding="utf-8") as f:
            existing = json.load(f)
        if existing != out:
            raise SystemExit(f"Family map differs from {args.output}")
        print(f"Verified {args.output} ({len(out)} ids); no file changed")
        return
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.output} ({len(out)} ids)")


if __name__ == "__main__":
    main()
