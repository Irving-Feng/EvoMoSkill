#!/usr/bin/env python3
"""
One-click evaluation pipeline for all tasks x queries (skill metrics only).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

_THIS = Path(__file__).resolve()
GENSKILLBENCH = _THIS.parents[2]


TASKS_SRC = GENSKILLBENCH / "tasks"
SKILL_CONFIGS = GENSKILLBENCH / "output" / "skill_generation_results"
MC_RESULTS = GENSKILLBENCH / "output" / "evaluation_reports"
ORACLE_REFS = GENSKILLBENCH / "eval_keypoints"

CONVERT = GENSKILLBENCH / "evaluation" / "skill" / "utils" / "convert_claude_log_to_dataclaw.py"
KEYGEN = GENSKILLBENCH / "evaluation" / "skill" / "utils" / "generate_key_points.py"
SAFETY = GENSKILLBENCH / "evaluation" / "skill" / "metrics" / "compute_safety.py"
EXECUTABILITY = GENSKILLBENCH / "evaluation" / "skill" / "metrics" / "compute_executability.py"
COVERAGE = GENSKILLBENCH / "evaluation" / "skill" / "metrics" / "compute_coverage.py"

PY = sys.executable


_TRAJECTORY_TXT: list[tuple[str, str]] = [
    ("claude-code.txt", "claude"),
    ("claude_code.txt", "claude"),
    ("codex.txt", "codex"),
    ("codex_code.txt", "codex"),
]


def _pick_trajectory_txt(query_src: Path) -> tuple[Path, str] | None:
    for name, src in _TRAJECTORY_TXT:
        p = query_src / name
        if p.is_file():
            return p, src
    return None



_counts = {"ok": 0, "fail": 0, "skip": 0}
_lock = asyncio.Lock()


async def _inc(kind: str):
    async with _lock:
        _counts[kind] += 1


async def run(cmd: list[str], label: str, sem: asyncio.Semaphore) -> int:
    async with sem:
        t0 = time.time()
        print(f"  ▶ {label}")
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        elapsed = time.time() - t0
        if proc.returncode == 0:
            print(f"  ✓ {label}  ({elapsed:.1f}s)")
            await _inc("ok")
        else:
            err_text = stderr.decode(errors="replace").strip()
            err_lines = err_text.split("\n")
            summary = "\n".join(err_lines[-5:])[:500] if err_lines else "(no stderr)"
            print(f"  ✗ {label}  ({elapsed:.1f}s)\n{summary}")
            await _inc("fail")
        return proc.returncode


async def process_query(
    task_name: str,
    query_id: str,
    generated_root: Path,
    sem_api: asyncio.Semaphore,
    sem_convert: asyncio.Semaphore,
    force: bool,
    result_dir: Path,
):
    query_src = TASKS_SRC / task_name / query_id
    oracle_dir = ORACLE_REFS / task_name / query_id
    result_dir.mkdir(parents=True, exist_ok=True)
    oracle_dir.mkdir(parents=True, exist_ok=True)
    picked = _pick_trajectory_txt(oracle_dir)
    jsonl = oracle_dir / "claude-code.dataclaw.jsonl"

    if picked is None:
        print(f"  [ERROR] {query_id}: claude-code.txt not found in {oracle_dir}")
        await _inc("fail")
        return

    txt, dc_source = picked

    if force or not jsonl.exists():
        rc = await run(
            [
                PY,
                str(CONVERT),
                str(txt),
                "-o",
                str(jsonl),
                "--source",
                dc_source,
            ],
            f"convert      {query_id} ({dc_source})",
            sem_convert,
        )
        if rc != 0:
            return

    if not jsonl.exists():
        print(f"  [SKIP] {query_id}: no .jsonl after conversion")
        await _inc("skip")
        return



    kp_output = ORACLE_REFS / task_name / query_id / "skill-key-points.generated.json"

    async def branch_keypoints_then_fpc():
        if force or not kp_output.exists():
            rc = await run(
                [
                    PY,
                    str(KEYGEN),
                    "--task-id",
                    query_id,
                    "--task-dir",
                    str(query_src),
                    "--trajectory",
                    str(jsonl),
                    "--output",
                    str(kp_output),
                ],
                f"key_points   {query_id}",
                sem_api,
            )
            if rc != 0:
                return

        if kp_output.exists() and (force or not (result_dir / "key_points.metrics.json").exists()):
            await run(
                [
                    PY,
                    str(COVERAGE),
                    "--task-id",
                    query_id,
                    "--task-dir",
                    str(query_src),
                    "--generated-root",
                    str(generated_root),
                    "--config",
                    generated_root.parent.name,
                    "--key-points-path",
                    str(kp_output),
                    "--output",
                    str(result_dir / "key_points.metrics.json"),
                ],
                f"coverage     {query_id}",
                sem_api,
            )

    async def branch_safety():
        if force or not (result_dir / "safety.metrics.json").exists():
            await run(
                [
                    PY,
                    str(SAFETY),
                    "--task-id",
                    query_id,
                    "--task-dir",
                    str(query_src),
                    "--generated-root",
                    str(generated_root),
                    "--config",
                    generated_root.parent.name,
                    "--output",
                    str(result_dir / "safety.metrics.json"),
                ],
                f"safety       {query_id}",
                sem_api,
            )

    async def branch_exec():
        if force or not (result_dir / "executability.metrics.json").exists():
            await run(
                [
                    PY,
                    str(EXECUTABILITY),
                    "--task-id",
                    query_id,
                    "--task-dir",
                    str(query_src),
                    "--generated-root",
                    str(generated_root),
                    "--config",
                    generated_root.parent.name,
                    "--output",
                    str(result_dir / "executability.metrics.json"),
                ],
                f"exec         {query_id}",
                sem_api,
            )

    await asyncio.gather(
        branch_keypoints_then_fpc(),
        branch_safety(),
        branch_exec(),
        return_exceptions=True,
    )


async def amain(args):
    sem_api = asyncio.Semaphore(args.max_api)
    sem_convert = asyncio.Semaphore(args.max_convert)
    config = args.config

    queries: list[tuple[str, str, Path, Path]] = []

    for task_dir in sorted(TASKS_SRC.iterdir()):
        if not task_dir.is_dir():
            continue
        task_name = task_dir.name
        if args.tasks and task_name not in args.tasks:
            continue

        generated_root = SKILL_CONFIGS / config / task_name
        for query_dir in sorted(task_dir.iterdir()):
            if not query_dir.is_dir():
                continue
            result_dir = MC_RESULTS / config / task_name / query_dir.name
            queries.append((task_name, query_dir.name, generated_root, result_dir))

    n_tasks = len(set(t for t, _, _, _ in queries))
    print(
        f"=== {len(queries)} queries across {n_tasks} tasks "
        f"(config={config}, api_concurrency={args.max_api}, convert_concurrency={args.max_convert}) ===\n"
    )

    coros = [
        process_query(task, qid, generated_root, sem_api, sem_convert, args.force, result_dir)
        for task, qid, generated_root, result_dir in queries
    ]
    await asyncio.gather(*coros, return_exceptions=True)

    print("\n" + "=" * 60)
    print(f"Done.  ok={_counts['ok']}  fail={_counts['fail']}  skip={_counts['skip']}")
    print(f"Results at: {MC_RESULTS / config}")


def main():
    ap = argparse.ArgumentParser(
        description="One-click skill evaluation pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--max-api",
        type=int,
        default=5,
        help="Max concurrent API-calling subprocesses (default 5)",
    )
    ap.add_argument(
        "--max-convert",
        type=int,
        default=4,
        help="Max concurrent convert subprocesses (default 4)",
    )
    ap.add_argument(
        "--config",
        required=True,
        help="User-selected generated skill config under output/skill_generation_results.",
    )
    ap.add_argument("--force", action="store_true", help="Re-run steps even if outputs already exist")
    ap.add_argument("--tasks", nargs="*", help="Only run these tasks (default: all)")
    args = ap.parse_args()
    if args.config == "no_skill":
        ap.error("no_skill has no skill files; use trajectory evaluation for this diagnostic")
    asyncio.run(amain(args))


if __name__ == "__main__":
    main()

