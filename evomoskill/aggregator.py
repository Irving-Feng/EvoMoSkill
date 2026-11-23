"""Cross-task commonality extraction for skill-update channels.

After lessons are assigned to channels, each channel with multiple lessons can
be condensed into a brief containing recurring patterns, reusable facts,
conflicts, and candidate updates. Downstream teacher calls consume these briefs
instead of an unstructured list of task-level lessons.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from skillopt.model import chat_optimizer
from skillopt.utils import extract_json

from .bench import env_word as _bench_env_word
from .prompts import load_prompt

_PRIORS_CACHE: dict[str, dict] = {}


def _load_object_location_priors(path: str = "") -> dict:
    """Load optional class-level location priors from an explicit user path.

    No mined priors are bundled. An empty, missing, or unreadable path disables
    this prompt supplement. Parsed tables are cached by absolute path.
    """
    if not str(path or "").strip():
        return {}
    import json as _json
    import os as _os
    resolved = _os.path.abspath(_os.path.expanduser(str(path)))
    if resolved in _PRIORS_CACHE:
        return _PRIORS_CACHE[resolved]
    try:
        with open(resolved, encoding="utf-8") as f:
            data = _json.load(f)
        _PRIORS_CACHE[resolved] = data if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        _PRIORS_CACHE[resolved] = {}
    return _PRIORS_CACHE[resolved]


def _lessons_digest(lessons: list[dict]) -> str:
    """Compact one-line-per-lesson digest for the aggregator (full bodies are
    re-attached by teach via _lesson_block; here we only need the gist + count)."""
    lines: list[str] = []
    for i, l in enumerate(lessons, 1):
        text = str(l.get("text", "")).strip().replace("\n", " ")
        lt = str(l.get("lesson_type", ""))
        scope = str(l.get("scope_claim", "")).strip().replace("\n", " ")
        tt = str(l.get("source_task_type") or "").split("__")[-1] or "?"
        conf = l.get("confidence")
        lines.append(f"{i}. [type={tt}] {text}  (lesson_type={lt}, scope={scope}"
                     + (f", conf={conf}" if conf is not None else "") + ")")
    return "\n".join(lines)


def _aggregate_one(args: tuple) -> dict | None:
    (kind, channel_id, lessons, cfg, idx, total) = args
    if len(lessons) < 2:


        return {
            "kind": kind, "id": channel_id, "n_lessons": len(lessons),
            "commonality_summary": (
                f"{len(lessons)} lesson(s) assigned; no cross-task aggregation "
                f"(<2 lessons). Use the lesson(s) directly."),
            "failure_patterns": [
                {"pattern": str(lessons[0].get("text", ""))[:200] if lessons else "",
                 "count": 1, "support_task_types":
                 [str(lessons[0].get("source_task_type", "?"))] if lessons else []}
            ] if lessons else [],
            "prioritized_points": [
                {"point": str(l.get("text", "")), "addresses": [], "cross_task": False}
                for l in lessons
            ],
            "reusable_facts": [], "conflicts": [], "promote_candidates": [],
            "source_lessons": lessons,
        }
    system = load_prompt("aggregator")
    user = (f"## Channel\nkind={kind}, id={channel_id or 'new'}\n"
            f"## Assigned Lessons ({len(lessons)})\n{_lessons_digest(lessons)}\n\n"
            f"Produce the channel brief.")
    try:
        resp, _ = chat_optimizer(system=system, user=user,
                                 max_completion_tokens=4096, retries=3,
                                 stage="aggregate")
        data = extract_json(resp)
    except Exception:
        return None
    if not data:
        return None
    data["kind"] = kind
    data["id"] = channel_id
    data["source_lessons"] = lessons
    return data


def aggregate(assignment: dict, cfg) -> dict:
    """Aggregate."""
    jobs: list[tuple] = []
    if assignment.get("shared"):
        jobs.append(("shared", None, assignment["shared"], cfg, 0, 1))
    for rid, lessons in assignment.get("routed", {}).items():
        jobs.append(("routed", rid, lessons, cfg, 0, 1))


    if assignment.get("new"):
        jobs.append(("new", None, assignment["new"], cfg, 0, 1))

    briefs: list[dict | None] = [None] * len(jobs)
    with ThreadPoolExecutor(max_workers=cfg.analyst_workers) as ex:
        futs = {ex.submit(_aggregate_one, j): i for i, j in enumerate(jobs)}
        for fut in as_completed(futs):
            i = futs[fut]
            try:
                briefs[i] = fut.result()
            except Exception:
                continue
            r = briefs[i]
            if not r:
                continue
            nfp = len(r.get("failure_patterns", []))
            print(f"    [aggregate] {r['kind']} {r.get('id') or 'new'} "
                  f"n={r.get('n_lessons')} patterns={nfp} "
                  f"cross_pts={sum(1 for p in r.get('prioritized_points',[]) if p.get('cross_task'))}",
                  flush=True)

    pkg = {"shared": None, "routed": {}, "new": []}
    for r in [brief for brief in briefs if brief is not None]:
        if r["kind"] == "shared":
            pkg["shared"] = r
        elif r["kind"] == "routed":
            pkg["routed"][r["id"]] = r
        elif r["kind"] == "new":
            pkg["new"].append(r)
    return pkg


def aggregate_cold_start(assignment: dict, library, cfg) -> dict:
    """Cold-start aggregation (§7.2): the per-lesson router over-generalizes in
    cold start (broad scope_claim → every lesson → Shared), so `aggregate` would
    collapse 95 lessons into ONE shared brief and birth no experts. Cold start
    instead clusters lessons by source task family (ALF lessons partition by
    task_type), aggregates EACH cluster into its own brief (cross-task
    within-family commonality), and births one expert per family — plus one
    Shared brief from the highest-confidence cross-cutting lessons.

    Mirrors the proven `_cold_start_jobs` clustering, but each cluster is now
    AGGREGATED (pattern counts + prioritized points) before teach, so the birthed
    experts are written from condensed within-family commonality, not a flat
    per-task list.
    """
    from collections import defaultdict
    lessons = list(assignment.get("shared", [])) + list(assignment.get("new", []))
    clusters: dict[str, list[dict]] = defaultdict(list)
    for l in lessons:
        tt = str(l.get("source_task_type") or l.get("source_task_id") or "_unknown_")
        tt = tt.split("-")[0].split("__")[-1] if "__" in tt or "-" in tt else tt
        clusters[tt].append(l)
    general = sorted(lessons, key=lambda l: (
        -float(l.get("confidence") or 0),
        str(l.get("source_task_id") or ""),
        str(l.get("source_task_type") or ""),
        str(l.get("lesson") or l.get("text") or ""),
        str(l.get("scope_claim") or ""),
    ))
    general = general[: max(4, len(lessons) // 8)]

    jobs: list[tuple] = []
    if general:
        jobs.append(("shared", None, general, cfg, 0, 1))
    cap = library.kmax - library.K
    for tt, ls in sorted(clusters.items()):
        if cap <= 0:
            break
        jobs.append(("new", None, ls, cfg, 0, 1))
        cap -= 1

    briefs: list[dict | None] = [None] * len(jobs)
    with ThreadPoolExecutor(max_workers=cfg.analyst_workers) as ex:
        futs = {ex.submit(_aggregate_one, j): i for i, j in enumerate(jobs)}
        for fut in as_completed(futs):
            try:
                briefs[futs[fut]] = fut.result()
            except Exception:
                continue
    ordered_briefs = [brief for brief in briefs if brief is not None]
    pkg = {"shared": None, "routed": {}, "new": []}
    for r in ordered_briefs:
        if r["kind"] == "shared":
            pkg["shared"] = r
        elif r["kind"] == "new":
            pkg["new"].append(r)


    from collections import Counter
    for b in pkg["new"]:
        tts = [str(l.get("source_task_type") or "")
               for l in b.get("source_lessons", []) or []]
        tts = [t.split("__")[-1] for t in tts if t]
        tts = [t[:-len("_simple")] if t.endswith("_simple") else t for t in tts]
        if tts:
            b.setdefault("family", Counter(tts).most_common(1)[0][0])
    print(f"    [cold-aggregate] {len(lessons)} lessons → "
          f"{len(clusters)} family clusters + shared({len(general)}), "
          f"briefs={len(ordered_briefs)}", flush=True)
    return pkg




def forced_checkup_brief(rid: str, channel_results: list[dict],
                         memory_patterns: list[dict],
                         robustness_lessons: list[dict]) -> dict:
    """Forced checkup brief."""
    wins = [r for r in channel_results if r.get("hard")]
    losses = [r for r in channel_results if not r.get("hard")]
    n = len(channel_results)

    failure_patterns: list[dict] = []
    for l in robustness_lessons:
        failure_patterns.append({
            "pattern": str(l.get("text", ""))[:240],
            "count": 1,
            "support_task_types": [str(l.get("source_task_type") or "?")],
            "source": "robustness_audit",
        })
    for rec in memory_patterns:
        tts = rec.get("task_types") or []
        tts = sorted(tts) if isinstance(tts, (set, list)) else [str(tts)]
        failure_patterns.append({
            "pattern": str(rec.get("sample", ""))[:240],
            "count": int(rec.get("count", 1)),
            "support_task_types": tts,
            "source": "cross_epoch_memory",
        })

    prioritized = [{"point": str(l.get("text", "")), "addresses": [], "cross_task": False}
                   for l in robustness_lessons]
    for rec in memory_patterns[:3]:
        prioritized.append({"point": f"(recurred {rec.get('count', 1)}× across epochs) "
                                     + str(rec.get("sample", "")),
                            "addresses": [], "cross_task": True})

    fail_lines = "; ".join(f"{r.get('id')}: {str(r.get('fail_reason') or '')[:80]}"
                           for r in losses[:5])
    summary = (
        f"GUARANTEED CHECKUP (forced brief — this channel was selected for training "
        f"but the assignment routed it 0 lessons, so without this brief it would not "
        f"be taught at all). This epoch the student passed {len(wins)}/{n} of its "
        f"support tasks. "
        + (f"Failures seen: {fail_lines}. " if losses else "")
        + f"Below: a fragility audit of {len(robustness_lessons)} winning "
          f"trajectory(ies) (which step breaks first under OOD variation?) plus "
          f"{len(memory_patterns)} recurring cross-epoch patterns for this family. "
          f"Stress-test the current body against every point: add the missing rule "
          f"if one is genuinely absent; if the body already covers everything, "
          f"return an EMPTY patch list (a no-op epoch is a fine outcome — the gate "
          f"still protects against churn)."
    )
    return {
        "kind": "routed", "id": rid,
        "n_lessons": len(robustness_lessons),
        "commonality_summary": summary,
        "failure_patterns": failure_patterns,
        "prioritized_points": prioritized,
        "reusable_facts": [], "conflicts": [], "promote_candidates": [],
        "source_lessons": robustness_lessons,
        "forced": True,
    }




def _diag_channel_key(fam: str, expert_map: dict) -> str:
    return f"routed:{expert_map[fam]}" if fam in expert_map else f"new:{fam}"


def _expert_for_family(expert_map: dict, fam: str) -> str | None:
    """Implementation of expert for family."""
    from .sampler import family_alias
    als = family_alias(fam)
    for k, rid in expert_map.items():
        if k in als:
            return rid
    return None


def _wip_detail_suffix(wip: dict, cfg) -> str:
    """Implementation of wip detail suffix."""
    if not getattr(cfg, "feedback_per_task_detail", True):
        return ""
    fixed = list((wip or {}).get("fixed_detail") or [])[:8]
    regressed = list((wip or {}).get("regressed_detail") or [])[:8]
    if not fixed and not regressed:
        return ""
    parts = []
    if fixed:
        parts.append("It FIXED: " + ", ".join(str(x) for x in fixed) + ".")
    if regressed:
        parts.append("It REGRESSED these previously-WON tasks: "
                     + ", ".join(str(x) for x in regressed)
                     + " — the next draft MUST keep them working.")
    return " " + " ".join(parts)


def _diag_as_lesson(d: dict) -> dict:
    """Implementation of diag as lesson."""
    return {
        "source_task_id": d.get("task_id", ""),
        "source_task_desc": d.get("goal", ""),
        "source_task_type": d.get("family", ""),
        "text": (d.get("fix_direction") or d.get("missing_rule")
                 or d.get("culprit_rule") or ""),
        "diag_class": d.get("class", ""),
    }




def qa_family_section_summary(fam: str, has_base: bool) -> str:
    """Implementation of qa family section summary."""
    return (
        f"FAMILY SECTION (SearchQA): family '{fam}' owns a marked "
        f"section of the SHARED manual (the "
        f"<!-- FAMILY_SECTION {fam} --> block) — write or rewrite "
        f"THAT section from the diagnoses below; it is judged "
        f"ONLY on {fam} questions.\n"
        f"CONTENT DUTIES for the section, in priority order:\n"
        f"1. CANONICAL ANSWER FORM for this question type — the "
        f"single biggest loss source (see BOUNDARY rows: the "
        f"student finds the right span but pads it). State the "
        f"exact surface convention: how short, which words to "
        f"drop, punctuation ('&' vs 'and'), date granularity. "
        f"Use the gold-form statistics block.\n"
        f"2. EVIDENCE LOCATION discipline for this question "
        f"type — which passage region (title / first sentence / "
        f"infobox-like facts) usually carries the answer.\n"
        f"3. NEVER write a specific answer ('George Bush'): "
        f"write the RULE for finding it. Memorized answers are "
        f"hard-rejected by lint.\n"
        + ("" if has_base else
           "4. The shared manual has NO general workflow yet — "
           "ALSO return a top-level \"shared_base\" field with a "
           "short general workflow (read the question → name the "
           "expected answer type → locate the sentence where "
           "question keywords co-occur → copy the SHORTEST "
           "canonical span → wrap it in <answer> tags). It is "
           "composed ABOVE the family sections automatically.\n")
        + "Keep every OTHER family section and the general "
        "workflow byte-identical.")


def diagnosis_brief_pkg(*, diags: list, library, cfg, memory,
                        birth_queue: dict, repair_queue: dict,
                        lesson_brief_pkg: dict | None = None,
                        birth_head: str | None = None,
                        success_examples: dict | None = None) -> dict:
    """Diagnosis brief pkg."""
    from .attribution import actionable, diagnosis_table_lines
    act = actionable(diags)
    by_fam: dict[str, list] = {}
    for d in act:
        by_fam.setdefault(d["family"], []).append(d)
    from .gate import _dominant_type_of
    expert_map: dict[str, str] = {}
    for r in library.active:
        fam = _dominant_type_of(library, r.id, cfg)
        if fam and fam not in expert_map:
            expert_map[fam] = r.id

    pkg: dict = {"shared": None, "routed": {}, "new": []}
    if birth_head is None and birth_queue:

        birth_head = sorted(
            birth_queue.items(),
            key=lambda kv: (-int(kv[1].get("failures", 0)), kv[0]))[0][0]




    cold_start = library.K == 0 and not (library.shared.content or "").strip()



    no_expert = [f for f in by_fam
                 if _expert_for_family(expert_map, f) is None
                 and f not in ("", "_unknown_")]
    birth_fams: list[str] = []



    _no_card = set(getattr(cfg, "no_card_families", None) or [])
    if cold_start:
        cap = library.kmax - library.K
        for fam in sorted((f for f in no_expert if f not in _no_card),
                          key=lambda f: -len(by_fam[f]))[:max(0, cap)]:
            birth_fams.append(fam)
    elif birth_head and birth_head in no_expert and birth_head not in _no_card:
        birth_fams = [birth_head]
    for fam in birth_fams:
        q = (birth_queue or {}).get(fam, {})
        max_rounds = int(getattr(cfg, "birth_max_rounds", 3) or 3)
        full_rewrite = int(q.get("attempts", 0)) >= max_rounds
        table = diagnosis_table_lines(by_fam[fam], fam, cfg=cfg)
        from .attribution import MISSING_SKELETONS
        from .sampler import alias_get
        mech_hint = alias_get(MISSING_SKELETONS, fam, "")
        pkg["new"].append({
            "kind": "new", "id": None, "family": fam,
            "n_lessons": len(by_fam[fam]),
            "diagnoses": by_fam[fam],
            "diagnosis_table": table,
            "commonality_summary": (
                f"BIRTH REQUEST (v4 birth queue): family '{fam}' has NO "
                f"expert and {len(by_fam[fam])} actionable diagnosis(s). "
                f"Write a LEAN family expert from the diagnosis table (with "
                f"trajectory excerpts), the task goals below, and the "
                f"family's causal {_bench_env_word()} action. "
                + (f"Family causal mechanic (environment-native): {mech_hint}. "
                   if mech_hint else "")
                + "Materials whitelist: task definitions, admissible actions, "
                "the student's own trajectories — nothing else. Ground every "
                "rule in the trajectory excerpts: the draft must change what "
                "the student DOES on exactly these failing tasks. "
                "CONSERVATISM: the shared manual already solves several tasks "
                "of this family — do NOT override its workflow; add ONLY "
                "family-specific mechanics that the evidence shows are "
                "missing. Aggressive global instructions break tasks the "
                "shared manual already solves."
                + (" This is a FULL REWRITE escalation after "
                   f"{q.get('attempts', 0)} failed births — start from the "
                   "task mechanics, not from previous drafts."
                   if full_rewrite else "")),
            "failure_patterns": [], "prioritized_points": [],
            "reusable_facts": [], "conflicts": [], "promote_candidates": [],
            "source_lessons": [],
            "birth": True, "full_rewrite": full_rewrite,
            "goals": [d.get("goal", "") for d in by_fam[fam]][:8],
        })
        no_expert = [f for f in no_expert if f != fam]

    if no_expert and getattr(cfg, "family_section_lane", False):
        fam = max(no_expert, key=lambda f: len(by_fam[f]))
        table = diagnosis_table_lines(by_fam[fam], fam, cfg=cfg)
        from .bench import is_qa as _is_qa
        if _is_qa() and getattr(cfg, "qa_section_inject", False):





            has_base = bool(re.search(r"(?i)(answer|extract|span)",
                                      library.shared.content or ""))
            pkg["shared"] = {
                "kind": "shared", "id": None,
                "family_section": fam,
                "n_lessons": len(by_fam[fam]),
                "diagnoses": by_fam[fam],
                "diagnosis_table": table,
                "commonality_summary": qa_family_section_summary(fam, has_base),
                "failure_patterns": [], "prioritized_points": [],
                "reusable_facts": [], "conflicts": [], "promote_candidates": [],
                "source_lessons": [],
            }
        else:
            pkg["shared"] = {
                "kind": "shared", "id": None,
                "family_section": fam,
                "n_lessons": len(by_fam[fam]),
                "diagnoses": by_fam[fam],
                "diagnosis_table": table,
                "commonality_summary": (
                    f"FAMILY SECTION (v4): family '{fam}' has no expert yet and "
                    f"is not this epoch's birth head. Write a self-contained "
                    f"'{fam}' section for the SHARED manual; it will be judged "
                    f"ONLY on {fam}'s tasks. When the family's expert is born "
                    "later, this section migrates to it. CONSERVATISM: keep the "
                    "rest of the shared manual byte-identical and do not let the "
                    "section override the general workflow — add only the "
                    f"family-specific mechanics the diagnoses below show are "
                    "missing."),
                "failure_patterns": [], "prioritized_points": [],
                "reusable_facts": [], "conflicts": [], "promote_candidates": [],
                "source_lessons": [],
            }


    for fam in sorted(by_fam):
        rid = _expert_for_family(expert_map, fam)
        if rid is None:
            continue
        table = diagnosis_table_lines(by_fam[fam], fam, cfg=cfg)
        in_repair = fam in (repair_queue or {})
        routing_only = all(d.get("class") == "ROUTING" for d in by_fam[fam])
        brief = {
            "kind": "routed", "id": rid, "family": fam,
            "n_lessons": len(by_fam[fam]),
            "diagnoses": by_fam[fam],
            "diagnosis_table": table,
            "commonality_summary": (
                f"DIAGNOSIS-DRIVEN {'REPAIR' if in_repair else 'POLISH'} "
                f"brief for family '{fam}': {len(by_fam[fam])} actionable "
                "diagnosis(es) with trajectory evidence. Fix the diagnoses; "
                "cite each diagnosis in every rule you add or change."),
            "failure_patterns": [], "prioritized_points": [],
            "reusable_facts": [], "conflicts": [], "promote_candidates": [],
            "source_lessons": [],
            "repair": bool(in_repair),
        }
        if routing_only:



            brief["routing_card_only"] = True
            brief["commonality_summary"] = (
                f"ROUTING FIX for family '{fam}': tasks of this family were "
                "routed to the wrong expert. Revise ONLY the route_card and "
                "signature_keywords so this family's task goals route here; "
                "keep the body byte-identical.")
        pkg["routed"][rid] = brief




    if pkg["shared"] is None and lesson_brief_pkg \
            and lesson_brief_pkg.get("shared"):
        pkg["shared"] = lesson_brief_pkg["shared"]


    def _attach(channel: str, brief: dict) -> None:



        from .bench import is_qa as _is_qa2
        if _is_qa2() and getattr(cfg, "qa_goldform_brief", False):
            from .attribution import qa_goldform_stats
            _gf = qa_goldform_stats(str(getattr(cfg, "split_dir", "") or ""))
            if _gf:
                brief["qa_goldform"] = _gf
        if success_examples and getattr(cfg, "qa_success_mining", False):
            _fam = str(brief.get("family") or
                       brief.get("family_section") or "")
            _ex = (success_examples or {}).get(_fam) or []
            if _ex:
                brief["qa_success_examples"] = _ex
        if memory is not None:
            rej = memory.recent_rejected_for_channel(channel, limit=3)
            if rej:
                brief["rejected_recent"] = rej
        if memory is not None:
            wip = memory.get_wip_base(channel)
            if wip:
                if wip.get("full_rewrite_next"):



                    brief["full_rewrite"] = True
                    brief["wip_note"] = (
                        "The last 3 drafts for this channel each failed to "
                        "eliminate their target diagnoses. Do NOT continue "
                        "the old draft — write a fresh body from the "
                        "diagnosis table below (previous drafts are archived "
                        "and listed as rejected for reference).")
                    return
                brief["wip_content"] = wip.get("content", "")
                brief["wip_route_card"] = wip.get("route_card", "")
                brief["wip_note"] = (
                    f"Last epoch your draft for this channel was REJECTED but "
                    f"moved in the right direction (stable fixes "
                    f"{wip.get('stable_fix', 0)}, regress "
                    f"{wip.get('stable_reg', 0)}). Continue ON that draft "
                    f"(it is given as the current content): keep what worked, "
                    f"fix the remaining diagnoses below."
                    + _wip_detail_suffix(wip, cfg))

    if pkg["shared"] is not None:
        _attach("shared", pkg["shared"])
    for rid, b in pkg["routed"].items():
        _attach(f"routed:{rid}", b)
    for b in pkg["new"]:
        _attach(f"new:{b.get('family', '')}", b)
    n_new = len(pkg["new"])
    print(f"    [aggregate:v4] diagnosis briefs: routed={list(pkg['routed'])} "
          f"new={n_new} shared={'family_section' if (pkg['shared'] or {}).get('family_section') else bool(pkg['shared'])}",
          flush=True)
    return pkg










def _v5_score_table(measure: dict, base_results_k: list[list[dict]],
                    k: int) -> list[str]:
    """Per-task baseline-arm score table over the ROTATING set (anchor
    tasks are excluded by construction — they never enter briefs)."""
    rot_ids = {str(it["id"]) for it in measure.get("rotating", [])}
    goals = {str(it["id"]): str(it.get("task_description") or "")
             for it in measure.get("rotating", [])}
    wins: dict[str, int] = {}
    seen: dict[str, int] = {}
    for tr in (base_results_k or []):
        for r in tr or []:
            tid = str(r.get("id"))
            if tid not in rot_ids:
                continue
            seen[tid] = seen.get(tid, 0) + 1
            if r.get("hard"):
                wins[tid] = wins.get(tid, 0) + 1
    lines = []
    for tid in sorted(rot_ids):
        lines.append(f"- task {tid}: {goals.get(tid, '')[:90]} | baseline "
                     f"wins {wins.get(tid, 0)}/{seen.get(tid, k)} trials")
    return lines


def _v5_filter_diags(diags: list, measure: dict,
                     keep_rotb: bool = False) -> list:
    """Implementation of v5 filter diags."""
    anchor_ids = {str(it["id"]) for it in measure.get("anchor", [])}
    rotb_ids = {str(it["id"]) for it in measure.get("rotating_b", []) or []}
    return [d for d in diags
            if str(d.get("task_id")) not in anchor_ids
            and (keep_rotb or str(d.get("task_id")) not in rotb_ids)]


def v5_family_brief(*, family: str, mode: str, rid: str | None,
                    diags: list, measure: dict,
                    base_results_k: list[list[dict]], library, cfg,
                    memory, birth_attempts: int = 0,
                    teacher_demo: str = "",
                    stable_successes: "list[dict] | None" = None,
                    include_capability: bool = False,
                    stagnant: bool = False) -> dict:
    """Implementation of v5 family brief."""
    from .attribution import (
        MISSING_SKELETONS,
        actionable,
        diagnosis_table_lines,
        dominant_failure_mode,
        failure_census_line,
    )
    from .sampler import alias_get, same_family



    fam_diags = _v5_filter_diags(
        [d for d in diags if same_family(d.get("family", ""), family)], measure,
        keep_rotb=bool(stagnant and getattr(cfg, "stagnation_boost", False)))
    act = actionable(fam_diags)
    table = diagnosis_table_lines(fam_diags, family,
                                  include_capability=include_capability,
                                  cfg=cfg)
    k = max(1, int(getattr(cfg, "ratchet_trials_k", 3) or 3))
    score_table = _v5_score_table(measure, base_results_k, k)
    skeleton = alias_get(MISSING_SKELETONS, family, "")



    lessons_from_diags = [_diag_as_lesson(d) for d in act[:8]]
    if mode == "birth":
        summary = (
            f"V5 BIRTH REQUEST (measure-then-write): family '{family}' has "
            f"no expert yet. This epoch the baseline (shared manual only) "
            f"was MEASURED first on the family's task set — the score table "
            f"and failure trajectories below are that measurement. Write a "
            f"LEAN family expert that treats the diagnoses. "
            + (f"Family causal mechanic (environment-native): {skeleton}. "
               if skeleton else "")
            + "Materials whitelist: task definitions, admissible actions, "
            "the student's own trajectories, the teacher demonstration "
            "(if given) — nothing else. Ground every rule in the excerpts: "
            "the draft must change what the student DOES on exactly these "
            "failing tasks."
            + (f" This is birth attempt {birth_attempts + 1} — previous "
               "attempts are listed as rejected below; mutate, do not "
               "repeat." if birth_attempts else ""))
        brief = {
            "kind": "new", "id": None, "family": family,
            "n_lessons": len(act),
            "diagnoses": fam_diags, "diagnosis_table": table,
            "commonality_summary": summary,
            "failure_patterns": [], "prioritized_points": [],
            "reusable_facts": [], "conflicts": [], "promote_candidates": [],
            "source_lessons": lessons_from_diags,
            "birth": True,
            "goals": [d.get("goal", "") for d in fam_diags][:8],
        }
    else:
        summary = (
            f"V5 POLISH BRIEF (measure-then-write): family '{family}' "
            f"already has an expert (current content shown in the Channel "
            f"block). It was MEASURED this epoch — score table and failure "
            f"trajectories below. Produce at most "
            f"{int(getattr(cfg, 'edit_budget', 4))} small PATCHES treating "
            "the diagnoses: keep every rule that works, change only what "
            "the evidence shows is broken or missing. "
            + (f"Family causal mechanic (environment-native): {skeleton}. "
               if skeleton else "")
            + ("STAGNATION BOOST: this family has had NO accepted edit for "
               "several epochs — the brief now includes the rotB "
               "verification-set evidence too (its failure shape needs "
               "richer evidence, not another blind retry). "
               if stagnant else ""))
        brief = {
            "kind": "routed", "id": rid, "family": family,
            "n_lessons": len(act),
            "diagnoses": fam_diags, "diagnosis_table": table,
            "commonality_summary": summary,
            "failure_patterns": [], "prioritized_points": [],
            "reusable_facts": [], "conflicts": [], "promote_candidates": [],
            "source_lessons": lessons_from_diags,
        }



    if getattr(cfg, "v13_failure_census", False):
        cen = failure_census_line(fam_diags)
        dom = dominant_failure_mode(fam_diags)
        if cen:
            brief["commonality_summary"] = (
                str(brief.get("commonality_summary") or "") + " " + cen
                + (f" The dominant failure mode is {dom}: rules that treat "
                   "it (concrete search order, one-container-at-a-time "
                   "discipline, stuck recovery) outrank any mechanism "
                   "prose." if dom else ""))




    if getattr(cfg, "v15_violation_brief", False):
        from .attribution import violation_census_line, violation_excerpts
        vcen = violation_census_line(fam_diags, family)
        if vcen:
            brief["commonality_summary"] = (
                str(brief.get("commonality_summary") or "") + " " + vcen)
        vex = violation_excerpts(fam_diags, family, limit=2)
        if vex:
            brief["violation_scenes"] = vex
    brief["causal_skeleton"] = skeleton
    brief["score_table"] = score_table






    if getattr(cfg, "v14_search_priors", False):
        goals_text = " ".join(str(d.get("goal") or "")
                              for d in fam_diags).lower()
        rows = []
        for obj, recs in _load_object_location_priors(
                getattr(cfg, "v14_search_priors_path", "")).items():
            if re.search(rf"\b{re.escape(obj)}\b", goals_text):



                recs_f = [(r, n) for r, n in recs if int(n) >= 2][:3]
                top = ", ".join(f"{r} (n={n})" for r, n in recs_f)
                if top:
                    rows.append(f"{obj} → {top}")
        if rows:
            brief["search_priors"] = rows
    if teacher_demo:
        brief["teacher_demo"] = teacher_demo



    if stable_successes:
        brief["stable_successes"] = stable_successes

    if memory is not None:
        ch = f"new:{family}" if mode == "birth" else f"routed:{rid}"
        rej = memory.recent_rejected_for_channel(ch, limit=3)
        if rej:
            brief["rejected_recent"] = rej
        wip = memory.get_wip_base(ch)
        if wip and mode == "birth":
            if wip.get("full_rewrite_next"):
                brief["full_rewrite"] = True
                brief["wip_note"] = (
                    "The last 3 birth drafts for this family each failed the "
                    "ratchet. Do NOT continue the old draft — write a fresh "
                    "body from the measurement evidence below.")
            else:
                brief["wip_content"] = wip.get("content", "")
                brief["wip_route_card"] = wip.get("route_card", "")
                brief["wip_note"] = (
                    f"Last epoch's birth draft for this family LOST the "
                    f"ratchet narrowly (total {wip.get('cand_total', '?')} "
                    f"vs incumbent {wip.get('base_total', '?')}). Continue "
                    f"ON that draft (given as the current content): keep "
                    f"what worked, fix the remaining diagnoses below."
                    + _wip_detail_suffix(wip, cfg))
    return brief


def v5_shared_brief(*, diags: list, measure_items: list[dict],
                    base_results_k: list[list[dict]], library, cfg,
                    memory) -> dict | None:
    """Implementation of v5 shared brief."""
    from .attribution import actionable, diagnosis_table_lines, dominant_failure_mode, failure_census_line
    rot_ids = {str(it["id"]) for it in measure_items}
    sdiags = [d for d in diags if str(d.get("task_id")) in rot_ids]
    act = actionable(sdiags)
    if not act:
        return None
    table: list[str] = []
    fams = sorted({d.get("family") for d in sdiags if d.get("family")})
    for fam in fams:
        table.extend(diagnosis_table_lines(sdiags, fam, cfg=cfg))
    k = max(1, int(getattr(cfg, "ratchet_shared_k", 2) or 2))
    wins: dict[str, int] = {}
    seen: dict[str, int] = {}
    goals = {str(it["id"]): str(it.get("task_description") or "")
             for it in measure_items}
    for tr in (base_results_k or []):
        for r in tr or []:
            tid = str(r.get("id"))
            seen[tid] = seen.get(tid, 0) + 1
            if r.get("hard"):
                wins[tid] = wins.get(tid, 0) + 1
    score_table = [f"- task {tid}: {goals.get(tid, '')[:90]} | baseline "
                   f"wins {wins.get(tid, 0)}/{seen.get(tid, k)} trials"
                   for tid in sorted(rot_ids) if tid in seen]
    summary = (
        f"V5 SHARED BRIEF (measure-then-write): the shared manual was "
        f"MEASURED this epoch on a fresh global sample — {len(act)} "
        f"actionable cross-family diagnosis(es) below. Patch ONLY "
        f"cross-family discipline (search, recovery, verification); family-"
        f"specific mechanics belong in the family experts, NOT here. Keep "
        f"the manual lean.")


    if getattr(cfg, "v13_failure_census", False):
        cen = failure_census_line(sdiags)
        dom = dominant_failure_mode(sdiags)
        if cen:
            summary += (" " + cen + (f" The dominant failure mode is {dom} — "
                                     "treat it with concrete cross-family "
                                     "discipline (search order, putting down "
                                     "non-target objects, loop breaking)."
                                     if dom else ""))




    shared_lessons = ([_diag_as_lesson(d) for d in act[:8]]
                      if getattr(cfg, "v10_teacher_signal", False) else [])


    viol_scenes: list[str] = []
    if getattr(cfg, "v15_violation_brief", False):
        from .attribution import violation_census_line, violation_excerpts
        vcen = violation_census_line(sdiags)
        if vcen:
            summary += (" " + vcen + " These are handbook-discipline "
                        "violations — the ERROR_SIGNAL_HANDBOOK chapter's "
                        "home ground.")
        viol_scenes = violation_excerpts(sdiags, limit=2)
    brief = {
        "kind": "shared", "id": None,
        "n_lessons": len(act),
        "diagnoses": sdiags, "diagnosis_table": table,
        "commonality_summary": summary,
        "failure_patterns": [], "prioritized_points": [],
        "reusable_facts": [], "conflicts": [], "promote_candidates": [],
        "source_lessons": shared_lessons,
        "score_table": score_table,
    }
    if viol_scenes:
        brief["violation_scenes"] = viol_scenes
    if memory is not None:
        rej = memory.recent_rejected_for_channel("shared", limit=3)
        if rej:
            brief["rejected_recent"] = rej
    return brief


def v5_shared_fallback_brief(*, memory, stable_fail: list,
                             measure_items: list[dict], cfg) -> dict | None:
    """Implementation of v5 shared fallback brief."""
    if not getattr(cfg, "shared_fallback_evidence", True):
        return None
    pats_block = ""
    if memory is not None:
        try:
            pats_block = memory.recurring_patterns_block(min_count=2, limit=10)
        except Exception:  # noqa: BLE001
            pats_block = ""
    fail_ids = [str(r.get("id")) for r in (stable_fail or [])][:12]
    if not pats_block and not fail_ids:
        return None
    summary = (
        "V5 SHARED MAINTENANCE BRIEF (fallback evidence): no FRESH actionable "
        "diagnosis this epoch, but the manual still gets one maintenance "
        "chance. Write at most "
        f"{int(getattr(cfg, 'edit_budget', 4))} small PATCHES that (a) dedupe/"
        "sharpen existing rules, or (b) add ONE crisp rule per recurring "
        "cross-epoch failure pattern below. Do NOT add family-specific "
        "mechanics. If nothing below is actionable, make the smallest "
        "possible clarity edit.")
    brief = {
        "kind": "shared", "id": None,
        "n_lessons": 0,
        "diagnoses": [], "diagnosis_table": [],
        "commonality_summary": summary
        + (f"\n\nRecurring cross-epoch failure patterns:\n{pats_block}"
           if pats_block else "")
        + (f"\n\nStable failures this round (task ids): {', '.join(fail_ids)}"
           if fail_ids else ""),
        "failure_patterns": [], "prioritized_points": [],
        "reusable_facts": [], "conflicts": [], "promote_candidates": [],


        "source_lessons": ([{"source_task_id": str(r.get("id")),
                             "source_task_desc": str(
                                 r.get("task_description") or ""),
                             "source_task_type": str(r.get("task_type") or ""),
                             "text": "", "diag_class": ""}
                            for r in (stable_fail or [])[:8]]
                           if getattr(cfg, "v10_teacher_signal", False) else []),
        "fallback_evidence": True,
    }
    if memory is not None:
        rej = memory.recent_rejected_for_channel("shared", limit=3)
        if rej:
            brief["rejected_recent"] = rej
    return brief
