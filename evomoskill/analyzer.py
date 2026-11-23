"""EvoMoSkill analyzer — free-form lesson hypotheses (§4).

For each task in the discovery batch (failures, plus a few successes), the
analyzer contrasts the student's rollout against a teacher signal and the
environment's feedback, and proposes one or more free-form lesson hypotheses
(§4.2: h = text, scope_claim, evidence, counterexample, confidence).

Evidence seen by the analyzer (§4.1):
  1. the target (student) rollout,
  2. a strong-teacher signal (ALF human reference plan, and/or a real gpt-5.4
     teacher rollout on the same task),
  3. the environment evaluator result / errors,
  4. same-channel counterexamples — past lessons/evidence from other tasks
     routed to the same channel, including things that previously backfired.

All analyst calls run in parallel (cfg.analyst_workers).
"""
from __future__ import annotations

import json
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

from skillopt.model import chat_optimizer
from skillopt.utils import extract_json

from .library import SkillLibrary
from .prompts import load_prompt
from .rollout import fmt_trajectory, load_teacher_reference


def _load_conversation(pred_dir: str, task_id: str) -> list[dict]:
    path = os.path.join(pred_dir, str(task_id), "conversation.json")
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f) or []
    except Exception:
        return []


def _channel_counterexamples(library: SkillLibrary, routed_id: str | None,
                             limit: int = 6) -> str:
    """Past lessons + backfired evidence for the channel responsible for a task (§4.1-4)."""
    if not routed_id:
        return ""
    r = library.by_id(routed_id)
    if r is None:
        return ""
    lines: list[str] = []
    seen = set()
    for ev in r.evidence[-8:]:
        for lt in ev.get("lesson_texts", []):
            if lt and lt not in seen:
                seen.add(lt)
                lines.append(f"- (past lesson) {lt}")
        ce = ev.get("note") or ""
        if "backfire" in ce or "counter" in ce:
            lines.append(f"- (recorded risk) {ce}")
    if not lines:
        return ""
    return "\n".join(lines[:limit])


def analyze_task(args: tuple) -> dict | None:
    """Implementation of analyze task."""
    (result, library, cfg, pred_dir, teacher_ref_dir, idx, total, memory) = args[:8]
    extra_instruction = str(args[8]) if len(args) > 8 else ""
    tid = str(result["id"])
    routed_id = result.get("routed_id")
    goal = str(result.get("task_description") or "")
    task_type = str(result.get("task_type") or "")

    conv = _load_conversation(pred_dir, tid)
    if not conv:
        return None
    traj_text = fmt_trajectory(conv)
    if not traj_text.strip():
        return None


    teacher_block = ""
    item = {"gamefile": result.get("gamefile", "")}
    ref = load_teacher_reference(item)
    if ref:
        teacher_block = f"## Teacher Signal (human reference plan)\n{ref}"


    if teacher_ref_dir and not ref:
        tconv = _load_conversation(teacher_ref_dir, tid)
        if tconv:
            teacher_block = ("## Teacher Signal (strong-LLM rollout on same task)\n"
                             + fmt_trajectory(tconv))


    skill_text = library.context_for(routed_id)
    skill_block = (f"## Current Skill (injected for this task)\n{skill_text}"
                   if skill_text.strip() else "## Current Skill\n(empty library)")


    won = bool(result.get("hard"))
    env_block = (f"## Environment Feedback\n"
                 f"Result: {'SUCCESS' if won else 'FAILURE'}\n"
                 f"Fail reason: {result.get('fail_reason','')}\n"
                 f"Steps: {result.get('n_turns','?')}")


    ce = _channel_counterexamples(library, routed_id)



    mem_block = memory.recurring_patterns_block() if memory else ""
    if mem_block:
        ce = (ce + "\n" if ce else "") + "### Recurring across prior epochs\n" + mem_block
    ce_block = f"## Same-Channel Counterexamples\n{ce}" if ce else ""

    user = (f"## Task\n{goal or task_type}\n\n{skill_block}\n\n"
            f"## Student Trajectory\n{traj_text}\n\n"
            + (f"{teacher_block}\n\n" if teacher_block else "")
            + f"{env_block}\n\n"
            + (f"{ce_block}\n\n" if ce_block else "")
            + (f"## MISSION OVERRIDE\n{extra_instruction}\n\n" if extra_instruction else "")
            + "Produce up to L=" + str(cfg.max_lessons_per_task) + " lessons.")

    system = load_prompt("analyzer_lesson")
    try:
        resp, _ = chat_optimizer(system=system, user=user,
                                 max_completion_tokens=8192, retries=3,
                                 stage="analyzer")
        data = extract_json(resp)
    except Exception:
        return None
    if not data:
        return None
    lessons = data.get("lessons", []) if isinstance(data, dict) else []
    if not lessons:
        return None
    for h in lessons:
        h["source_task_id"] = tid
        h["source_task_type"] = task_type
        h["source_goal"] = goal
        h["routed_id"] = routed_id
        if extra_instruction:
            h["robustness"] = True
    return {
        "task_id": tid, "routed_id": routed_id, "goal": goal, "task_type": task_type,
        "won": won, "lessons": lessons,
        "summary": data.get("summary", ""),
    }


def analyze_batch(results: list[dict], library: SkillLibrary, cfg,
                  *, pred_dir: str, teacher_ref_dir: str = "",
                  include_success: int = 2, memory=None) -> list[dict]:
    """Analyze all failed + a few successful tasks in parallel; return lesson records."""
    failures = [r for r in results if not r.get("hard")]
    succ = [r for r in results if r.get("hard")]
    if include_success > 0 and succ:
        rng = random.Random(cfg.seed)
        rng.shuffle(succ)
        succ = succ[:include_success]
    targets = failures + succ

    tasks_args = [(r, library, cfg, pred_dir, teacher_ref_dir, i, len(targets), memory)
                  for i, r in enumerate(targets)]
    records: list[dict | None] = [None] * len(tasks_args)
    with ThreadPoolExecutor(max_workers=cfg.analyst_workers) as ex:
        futs = {ex.submit(analyze_task, a): i for i, a in enumerate(tasks_args)}
        for fut in as_completed(futs):
            i = futs[fut]
            try:
                records[i] = fut.result()
            except Exception:
                records[i] = None
            rec = records[i]
            if rec and rec.get("lessons"):
                print(f"    [analyzer] task={rec['task_id'][:40]}  "
                      f"lessons={len(rec['lessons'])}", flush=True)
    out = [rec for rec in records if rec and rec.get("lessons")]
    print(f"    [analyzer done] {len(out)} tasks analyzed, "
          f"{sum(len(r['lessons']) for r in out)} lessons total", flush=True)
    return out




ROBUSTNESS_INSTRUCTION = (
    "The student PASSED this task. Your job is NOT to praise it — it is a "
    "stress test. Passing an in-distribution training task does NOT prove the "
    "skill is robust; the final exam uses UNSEEN task variants. Ask:\n"
    "1. Did the pass come from skill or from luck (target visible at spawn, "
    "first guess correct, destination already open)?\n"
    "2. Walk the trajectory step by step: under a DIFFERENT room layout, object "
    "instance, or receptacle state, which step would break FIRST?\n"
    "3. Which concrete rule is MISSING from the current skill that would make "
    "this success robust (a recovery procedure, an affordance fact, a "
    "verification habit)?\n"
    "Write each missing rule as a lesson (lesson_type='local_rule' or 'fact'). "
    "If the success was genuinely robust and the skill already covers it, return "
    "an empty lessons list — do not manufacture noise."
)


def analyze_robustness(win_results: list[dict], library: SkillLibrary, cfg,
                       *, pred_dir: str, memory=None) -> list[dict]:
    """Implementation of analyze robustness."""
    if not win_results:
        return []
    tasks_args = [(r, library, cfg, pred_dir, "", i, len(win_results), memory,
                   ROBUSTNESS_INSTRUCTION)
                  for i, r in enumerate(win_results)]
    lessons: list[dict] = []
    records: list[dict | None] = [None] * len(tasks_args)
    with ThreadPoolExecutor(max_workers=cfg.analyst_workers) as ex:
        futs = {ex.submit(analyze_task, a): i for i, a in enumerate(tasks_args)}
        for fut in as_completed(futs):
            try:
                records[futs[fut]] = fut.result()
            except Exception:
                records[futs[fut]] = None
    for rec in records:
        if rec and rec.get("lessons"):
            lessons.extend(rec["lessons"])
    print(f"    [robustness] {len(win_results)} winning trajectories audited → "
          f"{len(lessons)} fragility lessons", flush=True)
    return lessons
