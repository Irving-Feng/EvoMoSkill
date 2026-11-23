#!/usr/bin/env python
"""Inspect and validate an EvoMoSkill library without modifying it."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lib_dir", help="Directory containing library.json and shared.md")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    ap.add_argument("--hashes", action="store_true", help="Include SHA-256 for deployment files")
    args = ap.parse_args()

    root = Path(args.lib_dir).expanduser().resolve()
    required = [root / "library.json", root / "shared.md"]
    missing = [str(p.name) for p in required if not p.is_file()]
    if missing:
        ap.error(f"missing required library files in {root}: {', '.join(missing)}")

    from evomoskill.library import SkillLibrary

    library = SkillLibrary.load_or_init(str(root), 12, 4, 4)
    report = {
        "path": os.fspath(root),
        "active_experts": library.K,
        "shared_characters": len(library.shared.content),
        "shared_tokens_estimate": library.shared_tokens(),
        "experts": [
            {
                "id": skill.id,
                "status": skill.status,
                "version": skill.version,
                "characters": len(skill.content),
                "routing_hits": skill.routing_hits,
                "gate_accepts": skill.gate_accepts,
                "scope": skill.route_card,
            }
            for skill in library.routed
        ],
        "precedent_families": sorted(library.precedents),
    }
    if args.hashes:
        files = [root / "library.json", root / "shared.md", root / "route_cards.json"]
        files += sorted((root / "routed").glob("*.md"))
        report["sha256"] = {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files if p.is_file()
        }
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    else:
        print(f"Library: {root}")
        print(f"Active experts: {library.K}")
        print(f"Share skill: {len(library.shared.content)} chars (~{library.shared_tokens()} tokens)")
        for skill in report["experts"]:
            print(
                f"  {skill['id']}: {skill['status']} v{skill['version']} "
                f"({skill['characters']} chars, {skill['routing_hits']} routing hits)"
            )
        if library.precedents:
            print("Precedent families:", ", ".join(sorted(library.precedents)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
