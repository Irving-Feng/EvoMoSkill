#!/usr/bin/env python
"""Build and reload a tiny EvoMoSkill library without any model calls.

This is an artifact/API quick start, not a benchmark training run.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from evomoskill.library import RoutedSkill, SharedSkill, SkillLibrary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("outputs/toy_library"))
    ap.add_argument("--force", action="store_true", help="Replace a previous toy-library run")
    args = ap.parse_args()
    root = args.output.expanduser().resolve()
    if (root / "library.json").exists() and not args.force:
        ap.error(f"{root} already exists; choose another --output or pass --force")

    library = SkillLibrary(str(root), kmax=2)
    library.shared = SharedSkill(
        content="Read the question, identify the requested entity, and answer with only the final entity."
    )
    library.add_routed(RoutedSkill(
        id="r001",
        content="For date questions, prefer the four-digit year explicitly supported by the context.",
        route_card="Questions asking for a year, date, duration, or quantity.",
        signature_keywords=["year", "date", "how many"],
        family="qa_date",
        ab_verified=True,
    ))
    library.add_routed(RoutedSkill(
        id="r002",
        content="For place questions, copy the place name exactly as written in the context.",
        route_card="Questions asking for a city, country, capital, or other location.",
        signature_keywords=["where", "city", "country", "capital"],
        family="qa_place",
        ab_verified=True,
    ))
    library.save()

    restored = SkillLibrary.load_or_init(str(root), kmax=2)
    assert restored.K == 2
    assert "four-digit year" in restored.context_for("r001")
    assert "place name" in restored.context_for("r002")
    assert "Read the question" in restored.context_for(None)
    print(f"Wrote and reloaded {root}")
    print(f"Active experts: {restored.K}; share skill: {len(restored.shared.content)} characters")
    print("No model calls were made. Next: evomoskill-inspect", root, "--hashes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
