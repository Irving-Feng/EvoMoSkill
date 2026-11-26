#!/usr/bin/env python3
"""Mine optional object-location priors from the user's own training runs.

Only successful episodes whose prediction path contains ``__train__`` are used.
The generated JSON is an input to ``v14_search_priors_path``; no generated
locations are bundled with EvoMoSkill. Keep the output outside the source tree.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import Counter
from pathlib import Path

TAKE_RE = re.compile(r"^take ([a-z0-9]+) \d+ from ([a-z0-9]+) \d+$")
NAME_RE = re.compile(r"__train__([a-z_]+)-([A-Za-z0-9]+)-")


def _won(conversation: list[dict]) -> bool:
    return any(float(step.get("reward") or 0) > 0 for step in conversation)


def _mine_conversation(conversation: list[dict], target: str,
                       counts: Counter) -> None:
    """Count the first target-object take attempt at most once per episode."""
    for step in conversation:
        action = str(step.get("action") or "").strip().lower()
        match = TAKE_RE.match(action)
        if not match or match.group(1) != target:
            continue
        feedback = str(step.get("env_feedback") or "").lower()
        if "you pick up" in feedback:
            counts[match.group(2)] += 1
        return


def _read_json(path: str):
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError, TypeError):
        return None


def mine_runs(run_roots: list[str], *, min_n: int = 3) -> tuple[dict, dict]:
    """Return ``(object -> [[receptacle, count], ...], scan statistics)``."""
    if min_n < 1:
        raise ValueError("min_n must be positive")
    priors: dict[str, Counter] = {}
    stats = {"files": 0, "used": 0}
    for root in run_roots:
        patterns = [
            os.path.join(root, "epochs", "**", "predictions", "*",
                         "conversation.json"),
            os.path.join(root, "teacher_trajectories", "*.json"),
        ]
        for pattern in patterns:
            for path in glob.glob(pattern, recursive=True):
                stats["files"] += 1
                if "__train__" not in path:
                    continue
                payload = _read_json(path)
                if "teacher_trajectories" in path:
                    if not isinstance(payload, dict) or not payload.get("won"):
                        continue
                    conversation = payload.get("conversation") or []
                    name = os.path.basename(path)
                else:
                    if not isinstance(payload, list) or not _won(payload):
                        continue
                    conversation = payload
                    name = os.path.basename(os.path.dirname(path))
                match = NAME_RE.search(name)
                if not match or not conversation:
                    continue
                target = match.group(2).lower()
                before = sum(priors.get(target, {}).values())
                _mine_conversation(conversation, target,
                                   priors.setdefault(target, Counter()))
                if sum(priors[target].values()) > before:
                    stats["used"] += 1
    table = {
        target: [[receptacle, count]
                 for receptacle, count in counts.most_common()]
        for target, counts in sorted(priors.items())
        if sum(counts.values()) >= min_n
    }
    return table, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True,
                        help="training run directories to scan")
    parser.add_argument("--output", required=True,
                        help="new JSON path outside the source tree")
    parser.add_argument("--min-n", type=int, default=3,
                        help="minimum successful takes per object class")
    parser.add_argument("--force", action="store_true",
                        help="replace an existing output file")
    args = parser.parse_args(argv)
    output = Path(args.output).expanduser().resolve()
    if output.exists() and not args.force:
        parser.error(f"output already exists: {output}; use --force to replace it")
    table, stats = mine_runs(args.runs, min_n=args.min_n)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as file:
            json.dump(table, file, ensure_ascii=False, indent=2)
            file.write("\n")
        if output.exists() and not args.force:
            raise FileExistsError(output)
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(f"scanned {stats['files']} files; used {stats['used']} training episodes")
    print(f"wrote {len(table)} object classes to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
