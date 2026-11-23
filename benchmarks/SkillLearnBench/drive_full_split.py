#!/usr/bin/env python3
"""SkillLearnBench integration utilities."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

SLB = Path(__file__).resolve().parent
SPLIT = json.loads((SLB / "split_full.json").read_text(encoding="utf-8"))["tasks"]
RUNS = SLB / "output" / "full_split_runs"
RESULTS = SLB / "output" / "skill_generation_results"



PHANTOM_LOG_BYTES = 1000


def log_line(msg: str) -> None:
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def run_cmd(cmd: list[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as f:
        f.write(f"\n===== {time.strftime('%F %T')} $ {' '.join(cmd)}\n".encode())
        f.flush()
        return subprocess.run(
            ["bash", "slb_env.sh", *cmd], cwd=SLB,
            stdout=f, stderr=subprocess.STDOUT).returncode


def marker(model: str, phase: str, method: str, task: str) -> Path:
    return RUNS / model / "done" / f"{phase}_{method}_{task}.ok"


def mark_done(model: str, phase: str, method: str, task: str, note: str) -> None:
    m = marker(model, phase, method, task)
    m.parent.mkdir(parents=True, exist_ok=True)
    m.write_text(f"{time.strftime('%F %T')} {note}\n", encoding="utf-8")


def task_done(model: str, phase: str, method: str, task: str) -> bool:
    """Only a clean marker counts — INCOMPLETE / tree=NO markers are
    re-runnable (they exist so crashes don't silently skip a task forever)."""
    m = marker(model, phase, method, task)
    if not m.exists():
        return False
    txt = m.read_text(encoding="utf-8")
    return "INCOMPLETE" not in txt and "tree=NO" not in txt


def skill_tree_done(method: str, model: str, task: str) -> bool:
    d = RESULTS / f"{method}-{model}" / task
    return d.is_dir() and any(d.rglob("SKILL.md"))


def test_range(task: str) -> str:
    idxs = SPLIT[task]["test"]
    return f"{min(idxs)}-{max(idxs)}"


def eval_trials(model: str, config: str, task: str) -> list[Path]:




    d = SLB / "output" / f"evaluation_log_v2_{model}" / config / task
    if not d.is_dir():
        return []



    return [p for p in d.glob("*/*") if p.is_dir()
            and ".PHANTOM" not in p.name and ".PHANTOM" not in p.parent.name]


def trial_is_phantom(trial: Path) -> bool:
    """Trial is phantom."""
    agent_dir = trial / "agent"
    logs = list(agent_dir.glob("*.txt")) if agent_dir.is_dir() else []
    if not logs:
        return True
    if all(p.stat().st_size < PHANTOM_LOG_BYTES for p in logs):
        return True
    for p in logs:
        try:
            with open(p, errors="ignore") as fh:
                for line in reversed(fh.readlines()[-200:]):
                    if '"type":"result"' not in line:
                        continue
                    try:
                        ev = json.loads(line)
                    except Exception:
                        break
                    if ev.get("is_error") and ev.get("subtype") != "error_max_turns":



                        return True
                    break
        except OSError:
            continue
    return False


def eval_coverage(model: str, config: str, task: str) -> set[str]:
    """Subtask ids (e.g. 'travel-planning-5') with >=1 completed
    non-phantom trial (result.json written AND agent log non-tiny)."""
    return {t.parent.name for t in eval_trials(model, config, task)
            if (t / "result.json").is_file() and not trial_is_phantom(t)}


def eval_task(model: str, task: str, skill_path_arg: str, config: str,
              log_dir: Path, workers: int = 1, max_retries: int = 1,
              max_steps: int = 100) -> bool:
    """Evaluate one task's test instances; retry phantom trials once.

    Returns True when every test instance has at least one non-phantom trial.
    """
    need = {f"{task}-{i}" for i in SPLIT[task]["test"]}
    pre = eval_coverage(model, config, task)
    if need <= pre:
        log_line(f"eval {config}/{task}: already covered {len(pre & need)}"
                 f"/{len(need)} — skip")
        return True
    for attempt_no in range(1, max_retries + 2):
        rc = run_cmd(
            ["python3", "evaluate_skills.py", task,
             "--subtask-range", test_range(task),
             "--skill-path", skill_path_arg,
             "--model", model, "--max-steps", str(max_steps),
             "--max-workers", str(workers), "--build-workers", "1",
             "--trials-dir", f"output/evaluation_log_v2_{model}"],
            log_dir / f"eval_{config}_{task}.log")
        covered = eval_coverage(model, config, task)
        log_line(f"eval {config}/{task} attempt {attempt_no}: rc={rc} "
                 f"covered {len(covered & need)}/{len(need)}")
        if need <= covered:
            return True
        if attempt_no > max_retries:
            return False
        log_line(f"eval {config}/{task}: phantom/missing coverage — retrying")
    return False


def phase_noskill(model: str, tasks: list[str], workers: int = 1,
                  max_steps: int = 100) -> None:
    for task in tasks:
        if task_done(model, "eval", "no_skill", task):
            continue
        ok = eval_task(model, task, "none", "no_skill", RUNS / model, workers,
                       max_steps=max_steps)
        mark_done(model, "eval", "no_skill", task, "ok" if ok else "INCOMPLETE")


def phase_gen(model: str, method: str, tasks: list[str], fresh: bool,
              workers: int = 1) -> None:
    for task in tasks:
        if task_done(model, "gen", method, task):
            continue
        if not fresh and skill_tree_done(method, model, task):
            log_line(f"gen {method}/{task}: skill tree exists — skip")
            mark_done(model, "gen", method, task, "pre-existing")
            continue
        rc = run_cmd(
            ["python3", "generate_skills.py",
             "--tasks", task, "--methods", method, "--models", model,
             "--max-workers", str(workers), "--build-workers", "1"],
            RUNS / model / f"gen_{method}_{task}.log")
        ok = skill_tree_done(method, model, task)
        log_line(f"gen {method}/{task}: rc={rc} skill_tree={'yes' if ok else 'NO'}")
        mark_done(model, "gen", method, task,
                  f"rc={rc} tree={'yes' if ok else 'NO'}")


def phase_eval(model: str, method: str, tasks: list[str],
               workers: int = 1) -> None:
    config = f"{method}-{model}"
    for task in tasks:
        if task_done(model, "eval", method, task):
            continue
        if not skill_tree_done(method, model, task):
            log_line(f"eval {method}/{task}: no skill tree — skip (gen first)")
            continue
        ok = eval_task(model, task,
                       f"output/skill_generation_results/{config}", config,
                       RUNS / model, workers)
        mark_done(model, "eval", method, task, "ok" if ok else "INCOMPLETE")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--methods", default="evomoskill",
                    help="comma-separated method plugins (default: evomoskill)")
    ap.add_argument("--phase", choices=["gen", "eval", "all", "noskill", "interleave"],
                    default="all")
    ap.add_argument("--tasks", default=None,
                    help="comma-separated subset (default: all split tasks)")
    ap.add_argument("--fresh", action="store_true",
                    help="re-run gen even when a skill tree already exists "
                         "(quarantine old trees to <dir>.PREFULLSPLIT first)")
    ap.add_argument("--max-steps", type=int, default=100,
                    help="agent turn cap per trial (default 100 = paper)")
    ap.add_argument("--workers", type=int, default=1,
                    help="max-workers passed to gen/eval (parallel instances)")
    args = ap.parse_args()

    tasks = args.tasks.split(",") if args.tasks else list(SPLIT)
    unknown = [t for t in tasks if t not in SPLIT]
    if unknown:
        print(f"unknown tasks: {unknown}", file=sys.stderr)
        return 2

    log_line(f"driver start: model={args.model} phase={args.phase} "
             f"methods={args.methods} tasks={len(tasks)}")
    if args.phase == "noskill":
        phase_noskill(args.model, tasks, args.workers, args.max_steps)
    elif args.phase == "interleave":


        for method in args.methods.split(","):
            for task in tasks:
                phase_gen(args.model, method, [task], args.fresh, args.workers)
                phase_eval(args.model, method, [task], args.workers)
    else:
        for method in args.methods.split(","):
            if args.phase in ("gen", "all"):
                phase_gen(args.model, method, tasks, args.fresh, args.workers)
            if args.phase in ("eval", "all"):
                phase_eval(args.model, method, tasks, args.workers)
    log_line("driver done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
