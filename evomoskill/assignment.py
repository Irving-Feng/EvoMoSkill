"""EvoMoSkill Route stage — tentative lesson→channel assignment (§5.3).

For each lesson the LLM NOMINATES one of {Shared, current-routed, semantic-
nearest routed, NEW, drop} from a SMALL candidate set (no per-(lesson×expert)
rollouts needed). All calls run in parallel.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from skillopt.model import chat_optimizer
from skillopt.utils import extract_json

from .library import SkillLibrary, tokenize
from .prompts import load_prompt


def _nearest_experts(goal: str, library: SkillLibrary, k: int = 2) -> list[str]:
    """Lexical nearest active experts by signature keyword overlap (scope narrowing)."""
    toks = tokenize(goal)
    if not toks:
        return []
    scored = []
    for r in library.active:
        sig = r.signature_keywords or []
        if not sig:
            continue
        score = sum(1 for kw in sig if all(t in toks for t in kw.split()))
        scored.append((score, r.id))
    scored.sort(reverse=True)
    return [rid for s, rid in scored[:k] if s > 0]


def _candidates_block(library: SkillLibrary, goal: str, routed_id: str | None) -> str:
    lines: list[str] = ["- id=shared | kind=shared | route_card=<broadcast to all tasks>"]
    seen = {"shared"}

    if routed_id:
        r = library.by_id(routed_id)
        if r is not None and r.id not in seen:
            seen.add(r.id)
            sup = ", ".join(r.support_task_ids[:3]) or "(none)"
            lines.append(f"- id=routed:{r.id} | kind=routed (current) | "
                         f"route_card={r.route_card} | support_tasks={sup}")

    for rid in _nearest_experts(goal, library):
        if rid in seen:
            continue
        seen.add(rid)
        r = library.by_id(rid)
        if r is None:
            continue
        sup = ", ".join(r.support_task_ids[:3]) or "(none)"
        lines.append(f"- id=routed:{r.id} | kind=routed (nearest) | "
                     f"route_card={r.route_card} | support_tasks={sup}")
    lines.append("- id=new | kind=routed (new expert)")
    lines.append("- id=drop | too narrow / one-off")
    return "\n".join(lines)


def _assign_one(args: tuple) -> dict:
    (lesson, library, cfg, idx, total) = args
    goal = str(lesson.get("source_goal") or lesson.get("scope_claim") or "")
    routed_id = lesson.get("routed_id")
    system = load_prompt("router_route")
    cand = _candidates_block(library, goal, routed_id)
    user = (f"## Lesson\n"
            f"text: {lesson.get('text','')}\n"
            f"lesson_type: {lesson.get('lesson_type','')}\n"
            f"scope_claim: {lesson.get('scope_claim','')}\n"
            f"evidence: {lesson.get('evidence','')}\n"
            f"counterexample: {lesson.get('counterexample','')}\n"
            f"confidence: {lesson.get('confidence','')}\n\n"
            f"## Candidates\n{cand}\n\nNominate one assignment.")
    try:
        resp, _ = chat_optimizer(system=system, user=user,
                                 max_completion_tokens=1024, retries=3,
                                 stage="route")
        data = extract_json(resp)
    except Exception:
        data = None
    assignment = "drop"
    rationale = ""
    scope = lesson.get("scope_claim", "")
    if data and isinstance(data, dict):
        assignment = str(data.get("assignment", "drop"))
        rationale = str(data.get("rationale", ""))
        scope = str(data.get("scope_claim", scope)) or scope
    out = dict(lesson)
    out["assignment"] = assignment
    out["rationale"] = rationale
    out["scope_claim"] = scope
    return out


def assign_lessons(lessons: list[dict], library: SkillLibrary, cfg) -> dict:
    """Route every lesson. Returns {shared:[...], routed:{id:[...]}, new:[...], drop:[...]}."""
    tasks_args = [(l, library, cfg, i, len(lessons)) for i, l in enumerate(lessons)]
    routed: dict[str, list[dict]] = defaultdict(list)
    shared: list[dict] = []
    new: list[dict] = []
    drop: list[dict] = []
    records: list[dict | None] = [None] * len(tasks_args)
    with ThreadPoolExecutor(max_workers=cfg.analyst_workers) as ex:
        futs = {ex.submit(_assign_one, a): i for i, a in enumerate(tasks_args)}
        for fut in as_completed(futs):
            try:
                records[futs[fut]] = fut.result()
            except Exception:
                records[futs[fut]] = None
    for r in records:
        if r is None:
            continue
        a = r["assignment"]
        if a == "shared":
            shared.append(r)
        elif a == "drop":
            drop.append(r)
        elif a == "new":
            new.append(r)
        elif a.startswith("routed:"):
            rid = a.split(":", 1)[1].strip()
            if library.by_id(rid) is not None:
                r["target_routed_id"] = rid
                routed[rid].append(r)
            else:
                new.append(r)
    print(f"    [route done] shared={len(shared)} routed_channels={dict({k:len(v) for k,v in routed.items()})} "
          f"new={len(new)} drop={len(drop)}", flush=True)
    return {"shared": shared, "routed": dict(routed), "new": new, "drop": drop}
