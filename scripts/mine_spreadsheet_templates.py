#!/usr/bin/env python3
"""Mine optional SpreadsheetBench shape evidence from user training runs.

Only scripts under ``train_rollout`` whose sibling conversation ends with a
full-pass marker are used. Representatives are evidence for manually designing
new, task-independent templates; they may contain task-specific content and
must stay outside the source tree. EvoMoSkill does not ship generated evidence
or a pre-authored template bank.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PASS_RE = re.compile(r"cases passed:\s*(\d+)\s*/\s*(\d+)")


def script_passed(code_path: str) -> bool:
    """Require a full-pass verification marker in the conversation tail."""
    conversation = os.path.join(os.path.dirname(code_path), "conversation.json")
    try:
        with open(conversation, "rb") as file:
            file.seek(max(0, os.path.getsize(conversation) - 4096))
            tail = file.read().decode("utf-8", "ignore")
    except OSError:
        return False
    matches = PASS_RE.findall(tail)
    if not matches:
        return False
    passed, total = matches[-1]
    return passed == total and int(total) > 0


def shape_features(code: str) -> dict:
    """Boolean markers describing workbook operations, not task answers."""
    return {
        "reload_check": "data_only=True" in code,
        "append_rows": bool(re.search(r"\.append\(\[", code)),
        "delete_rows": "delete_rows" in code,
        "cross_sheet": len(set(re.findall(
            r'wb\[\s*["\']([^"\']+)["\']\s*\]', code))) > 1
            or "create_sheet" in code,
        "new_column": bool(re.search(
            r"\.cell\(\s*(?:row\s*=\s*)?\w+\s*,\s*"
            r"(?:column\s*=\s*)?\w+\s*\)\s*\.value\s*=", code)),
        "formula_write": bool(re.search(r'\.value\s*=\s*["\']=', code)),
        "lookup_dict": bool(re.search(r"\.get\(", code))
            and ("{" in code and "}" in code),
        "filter_compact": bool(re.search(r"for .+ in .+:\s*\n\s+if ", code)),
        "aggregation": bool(re.search(
            r"\b(sum|len|count|Counter|defaultdict|mean)\b", code)),
    }


def shape_signature(features: dict) -> str:
    enabled = [name for name, present in sorted(features.items()) if present]
    return "+".join(enabled) if enabled else "bare"


def mine_template_evidence(run_patterns: list[str], reps_dir: str, report: str,
                           *, workers: int = 8) -> dict:
    """Write a per-task shape census and one shortest representative per cell."""
    if workers < 1:
        raise ValueError("workers must be positive")
    reps_path = Path(reps_dir).expanduser().resolve()
    report_path = Path(report).expanduser().resolve()
    if reps_path.exists() and (not reps_path.is_dir() or any(reps_path.iterdir())):
        raise FileExistsError(
            f"representative directory must be absent or empty: {reps_path}")
    if report_path.exists():
        raise FileExistsError(f"report already exists: {report_path}")
    run_dirs: list[str] = []
    for pattern in run_patterns:
        run_dirs.extend(sorted(glob.glob(os.path.expanduser(pattern))))
    candidates: list[tuple[str, str]] = []
    for run_dir in run_dirs:
        pattern = os.path.join(run_dir, "epochs", "*", "train_rollout",
                               "predictions", "*", "code.py")
        for code_path in glob.glob(pattern):
            candidates.append((os.path.basename(os.path.dirname(code_path)),
                               code_path))

    def load(item: tuple[str, str]):
        task_id, code_path = item
        if not script_passed(code_path):
            return None
        try:
            with open(code_path, encoding="utf-8") as file:
                code = file.read()
        except (OSError, UnicodeDecodeError):
            return None
        return task_id, code_path, code

    seen: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    passed = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for result in executor.map(load, candidates, chunksize=16):
            if result is None:
                continue
            passed += 1
            task_id, code_path, code = result
            signature = shape_signature(shape_features(code))
            seen[(task_id, signature)].append(
                (code_path, len(code.splitlines())))

    census: dict[str, int] = defaultdict(int)
    task_shapes: dict[str, set[str]] = defaultdict(set)
    for (task_id, signature) in seen:
        census[signature] += 1
        task_shapes[task_id].add(signature)
    feature_marginals: dict[str, int] = defaultdict(int)
    for signatures in task_shapes.values():
        features = set()
        for signature in signatures:
            features.update(signature.split("+"))
        for feature in features - {"bare"}:
            feature_marginals[feature] += 1

    # Materialize only after all validation and read-only mining have finished.
    reps_path.mkdir(parents=True, exist_ok=True)
    for (task_id, signature), variants in sorted(seen.items()):
        best = min(variants, key=lambda item: (item[1], item[0]))
        destination = reps_path / signature[:120]
        destination.mkdir(exist_ok=True)
        safe_task_id = re.sub(r"[^A-Za-z0-9_.-]", "_", task_id)
        shutil.copyfile(best[0], destination / f"{safe_task_id}.py")

    lines = ["# SpreadsheetBench template mining census", "",
             f"runs={len(run_dirs)} scripts={len(candidates)} passed={passed} "
             f"unique(task,shape)={len(seen)} unique_tasks={len(task_shapes)}",
             "", "## Shape census (deduplicated per task)", ""]
    for signature, count in sorted(census.items(), key=lambda item: -item[1]):
        lines.append(f"- {count:4d}  {signature}")
    lines += ["", "## Feature marginals (tasks touching the feature)", ""]
    for feature, count in sorted(feature_marginals.items(),
                                 key=lambda item: -item[1]):
        lines.append(f"- {count:4d}  {feature}")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    return {"runs": len(run_dirs), "scripts": len(candidates),
            "passed": passed, "unique_task_shapes": len(seen),
            "unique_tasks": len(task_shapes), "census": dict(census)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True,
                        help="colon-separated run-directory glob patterns")
    parser.add_argument("--reps-dir", required=True,
                        help="new or empty directory outside the source tree")
    parser.add_argument("--report", required=True,
                        help="new Markdown report path outside the source tree")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    try:
        stats = mine_template_evidence(
            args.runs.split(":"), args.reps_dir, args.report,
            workers=args.workers)
    except (FileExistsError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(stats, ensure_ascii=False, sort_keys=True))
    print(f"census: {args.report}; representatives: {args.reps_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
