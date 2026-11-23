"""EvoMoSkill runtime utilities."""
from __future__ import annotations

import json
import os
import re
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

from skillopt.model import chat_optimizer
from skillopt.utils import extract_json

from .library import SkillLibrary
from .prompts import load_prompt
from .rollout import fmt_trajectory


def _chat_optimizer_resilient(*, system, user, max_completion_tokens,
                              retries, stage,
                              flap_retries=10, flap_sleep_s=180):
    import time as _time
    for flap in range(flap_retries + 1):
        try:
            return chat_optimizer(system=system, user=user,
                                  max_completion_tokens=max_completion_tokens,
                                  retries=retries, stage=stage)
        except Exception as e:  # noqa: BLE001
            if "MODEL_NOT_FOUND" not in str(e) or flap == flap_retries:
                raise
            print(f"    [teach][flap] {stage}: teacher endpoint "
                  f"MODEL_NOT_FOUND — park {flap_sleep_s}s "
                  f"({flap + 1}/{flap_retries})", flush=True)
            _time.sleep(flap_sleep_s)

ENV_SPEC = ("ALFWorld: a text-based household simulator. The agent emits one action per "
            "turn wrapped in <action>...</action> (e.g. <action>go to countertop 1</action>, "
            "<action>heat mug 1 with microwave 1</action>, <action>look</action>). Tasks: "
            "pick-and-place, pick-two, look-at-object-in-light, heat/cool/clean-then-place.")

ENV_SPEC_SW = ("ScienceWorld: a text-based interactive science simulator. The agent emits "
               "one action per turn wrapped in <action>...</action> (e.g. <action>open "
               "door</action>, <action>move pot to stove</action>, <action>activate stove"
               "</action>, <action>pour water into pot</action>, <action>wait</action>, "
               "<action>focus on water</action>, <action>look around</action>). Tasks are "
               "elementary science procedures (boil/freeze/melt, chemistry mixing, "
               "circuits, plant growth, friction, measurement...). Score is partial "
               "(0-100) and rises as procedure sub-goals complete.")

ENV_SPEC_QA = ("SearchQA: single-turn open-domain question answering (Jeopardy-style). "
               "The agent receives a CONTEXT of pre-retrieved document snippets "
               "([DOC]-separated) and a QUESTION, thinks step by step, and answers "
               "with <answer>...</answer> — a short phrase, no explanation inside "
               "the tags. Scored by exact match (hard) and token F1 (soft) against "
               "gold answers. There are no environment actions; skill quality means "
               "evidence-location discipline, answer-type awareness (who/when/"
               "where/how many), and strict output format.")

ENV_SPEC_SB = ("SpreadsheetBench: the agent writes ONE Python script (openpyxl/pandas) "
               "that transforms an input .xlsx workbook into an output workbook, "
               "following a real forum-style English instruction. The harness executes "
               "the script locally (no docker) and compares the answer-region cells "
               "against a golden workbook, per test case (1-3 cases per task). "
               "Multi-round: execution errors or wrong cells come back as feedback "
               "for the next turn. Skill quality means: reading the instruction's "
               "answer position precisely, preserving unrelated cells, writing robust "
               "openpyxl (values not formulas when possible), and fixing errors from "
               "feedback instead of repeating them.")


def _env_spec() -> str:
    """Bench-aware environment spec for teach/rewrite prompts (SW adaptation)."""
    from .bench import get_bench
    b = get_bench()
    if b == "scienceworld":
        return ENV_SPEC_SW
    if b == "searchqa":
        return ENV_SPEC_QA
    if b == "spreadsheetbench":
        return ENV_SPEC_SB
    return ENV_SPEC


def _env_word() -> str:
    """Bench display name for LLM-facing prompt text (SW adaptation)."""
    from .bench import env_word
    return env_word()


def _review_defect_items() -> str:
    """evidence_review checklist items 1-2 — bench-aware mechanics."""
    from .bench import get_bench
    if get_bench() == "scienceworld":
        return (
            "1. A rule CONTRADICTS the evidence brief or ScienceWorld mechanics "
            "(e.g. claiming ice melts in a freezer, a bulb lights without a "
            "power source, or water boils without heat; instructing something "
            "impossible in the simulator).\n"
            "2. A procedure step uses an apparatus or action the environment "
            "does not support (e.g. 'activate' on a container, pouring into a "
            "sealed vessel, reading a thermometer that was never picked up).\n")
    if get_bench() == "searchqa":
        return (
            "1. A rule CONTRADICTS the evidence brief or QA mechanics (e.g. "
            "inventing facts not in the context, answering a different entity "
            "than the question asks about, or ignoring the answer type the "
            "question demands — a date answered with a person).\n"
            "2. A rule breaks the output contract (the final answer MUST be a "
            "short phrase inside <answer>...</answer>; long explanations, "
            "multiple alternatives, or missing tags fail exact match).\n")
    if get_bench() == "spreadsheetbench":
        return (
            "1. A rule CONTRADICTS the evidence brief or spreadsheet mechanics "
            "(e.g. writing to the wrong sheet/answer position, overwriting "
            "unrelated cells, confusing 0-based pandas indexing with 1-based "
            "openpyxl rows/columns, or claiming a formula's cached value is "
            "readable when it was never computed).\n"
            "2. A rule breaks the output contract (the script MUST read "
            "INPUT_PATH and save OUTPUT_PATH, be a complete ```python``` block, "
            "and generalize across the task's test cases — no hardcoded cell "
            "values from the one visible workbook).\n")
    return (
        "1. A rule CONTRADICTS the evidence brief or ALFWorld mechanics "
        "(e.g. claiming an object gets cooled at a sinkbasin, heated at a "
        "fridge, or cleaned at a microwave; instructing something "
        "impossible in the simulator).\n"
        "2. A transform command uses the WRONG fixture or syntax. Correct "
        "forms: 'cool <obj> with fridge', 'heat <obj> with microwave', "
        "'clean <obj> with sinkbasin', 'examine <obj>' with a lamp.\n")


def _norm_ws(s: str) -> str:
    """Collapse runs of whitespace to a single space — for fuzzy anchor matching."""
    return re.sub(r"\s+", " ", (s or "")).strip()


def apply_patches(current: str, patches: list[dict],
                  dedup: bool = True) -> tuple[str, int, int]:
    """Implementation of apply patches."""
    body = current or ""
    n_applied = 0
    n_total = 0
    seen_inserts: set[str] = set()
    for p in patches or []:
        if not isinstance(p, dict):
            continue
        op = (p.get("op") or "").strip().lower()
        anchor = (p.get("anchor") or "").strip()
        content = p.get("content", "")
        if op not in ("replace", "add_after", "add_before", "delete") or not anchor:
            continue
        n_total += 1

        if dedup and op in ("add_after", "add_before"):
            nc = _norm_ws(content)
            if nc and (nc in seen_inserts or nc in _norm_ws(body)):
                continue
            seen_inserts.add(nc)

        idx = body.find(anchor)
        end = idx + len(anchor) if idx >= 0 else -1
        if idx < 0:
            nb, na = _norm_ws(body), _norm_ws(anchor)
            ni = nb.find(na)
            if ni >= 0:


                try:
                    pat = re.escape(anchor)
                    pat = re.sub(r"\\\s+", r"\\s+", pat)
                    m = re.search(pat, body)
                except re.error:
                    m = None
                if m:
                    idx, end = m.start(), m.end()
        if idx < 0:
            continue
        if op == "replace":
            body = body[:idx] + (content or "") + body[end:]
        elif op == "add_after":
            body = body[:end] + (content or "") + body[end:]
        elif op == "add_before":
            body = body[:idx] + (content or "") + body[idx:]
        elif op == "delete":
            body = body[:idx] + body[end:]
        n_applied += 1
    return body, n_applied, n_total









_TARGETS_MARKER_RE = re.compile(r"\[targets:[^\]\n]*\]", re.IGNORECASE)
_TARGET_TAG_RE = re.compile(r"</?target>", re.IGNORECASE)
_ANY_MARKER_RE = re.compile(r"\[targets:|</?target>", re.IGNORECASE)


def has_format_markers(text: str) -> bool:
    """Implementation of has format markers."""
    return bool(_ANY_MARKER_RE.search(text or ""))


def detox_skill_body(content: str) -> tuple[str, int]:
    """Implementation of detox skill body."""
    body = content or ""
    if not _ANY_MARKER_RE.search(body):
        return body, 0
    n = len(_TARGETS_MARKER_RE.findall(body)) + len(_TARGET_TAG_RE.findall(body))
    body = _TARGETS_MARKER_RE.sub("", body)
    body = _TARGET_TAG_RE.sub("the target object", body)

    body = re.sub(r"[ \t]{2,}", " ", body)
    body = re.sub(r"[ \t]+\n", "\n", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip() + "\n" if (content or "").endswith("\n") else body.strip(), n


def enforce_body_cap(content: str, cap: int, *, kind: str, cfg,
                     allow_llm: bool = True) -> tuple[str, str]:
    """Implementation of enforce body cap."""
    content = content or ""
    if cap <= 0 or len(content) <= cap:
        return content, "uncapped"
    if allow_llm and getattr(cfg, "compact_on_overflow", False):
        system = load_prompt("compact")


        hard = kind == "shared"
        limit_line = (
            f"Compress to AT MOST {cap} characters. Keep every "
            f"operationally distinct rule; merge or drop duplicates and verbose "
            f"explanations; preserve the section structure and the crisp numbered /"
            f" imperative style."
            if hard else
            f"Compress TOWARD {cap} characters ({cap} is a SOFT limit): keep every "
            f"operationally distinct rule — if fidelity requires exceeding {cap}, "
            f"exceed it. NEVER drop an error-recovery / fallback rule (what to do "
            f"when an action returns 'Nothing happens', where to go after a failed "
            f"approach). Merge only true duplicates; preserve the section structure "
            f"and the crisp imperative style."
        )
        user = (f"## Skill body to compress (kind={kind}, currently {len(content)} "
                f"chars, {'HARD' if hard else 'SOFT'} limit {cap} chars)\n{content}\n\n"
                f"## Instruction\n{limit_line} Output STRICT JSON: "
                f"{{\"rule_inventory\": [{{\"rule\": \"...\", \"decision\": \"keep|merge|drop\", "
                f"\"reason\": \"...\"}}], \"new_content\": \"...\"}}.")
        try:
            resp, _ = _chat_optimizer_resilient(system=system, user=user,
                                     max_completion_tokens=cfg.teach_max_tokens,
                                     retries=2, stage="compact")
            data = extract_json(resp)
            nc = str((data or {}).get("new_content", "")).strip()
            if nc and (len(nc) <= cap or not hard):
                how = "compacted" if len(nc) <= cap else "compacted_over_soft_cap"
                print(f"    [cap] {kind}: {len(content)} → {len(nc)} chars ({how})",
                      flush=True)
                return nc + "\n", how
        except Exception:  # noqa: BLE001 — fall through to the kind-specific fallback
            pass




    if kind != "shared":
        print(f"    [cap] {kind}: {len(content)} > soft cap {cap} — compaction "
              f"failed/overshot, KEEPING overflow (truncation forbidden)", flush=True)
        return content if content.endswith("\n") else content + "\n", "overflow_kept"
    cut = content.rfind("\n", 0, cap)
    if cut < cap // 2:
        cut = cap
    print(f"    [cap] {kind}: {len(content)} → {cut} chars (truncated)", flush=True)
    return content[:cut].rstrip() + "\n", "truncated"


_RULE_LINE_RE = re.compile(
    r"^\s*(?:[-*•]|\d+[.)]|step\s+\d|if\b|when\b|never\b|always\b|do\b|don't\b)",
    re.IGNORECASE)


def _rule_boundary_truncate(content: str, target: int) -> str:
    """Implementation of rule boundary truncate."""
    if len(content) <= target:
        return content
    blocks = re.split(r"\n\s*\n", content)

    while blocks and len("\n\n".join(blocks)) > target:
        tail = blocks[-1]
        if any(_RULE_LINE_RE.match(ln) for ln in tail.splitlines()):
            break
        blocks.pop()
    out = "\n\n".join(blocks)
    if len(out) > target:
        cut = out.rfind("\n", 0, target)
        out = out[:cut if cut >= target // 2 else target]
    return out.rstrip() + "\n"


def _v10_cap_salvage(content: str, target: int, *, kind: str, cfg,
                     family: str) -> tuple[str | None, str, str]:
    """Implementation of v10 cap salvage."""
    body = content
    how = "salvage"
    for rnd in range(2):
        if len(body) <= target:
            break
        system = load_prompt("compact")
        user = (
            f"## Over-length skill draft (kind={kind}, {len(body)} chars — "
            f"MUST fit {target})\n{body}\n\n## Directed compression\n"
            f"Delete ONLY: (a) duplicated/near-duplicate rules, (b) verbose "
            f"explanations and justifications, (c) stacked examples beyond "
            f"the first. KEEP every operationally distinct rule line — "
            f"especially error-recovery and fallback rules. Keep the "
            f"section structure and crisp imperative style. Output STRICT "
            f"JSON: {{\"new_content\": \"...\"}}.")
        try:
            resp, _ = _chat_optimizer_resilient(
                system=system, user=user,
                max_completion_tokens=cfg.teach_max_tokens,
                retries=2, stage=f"cap_compress_r{rnd}")
            data = extract_json(resp)
            nc = str((data or {}).get("new_content", "")).strip()
            if nc and len(nc) < len(body):
                body = nc + "\n"
                print(f"    [cap-salvage] {kind}: compression round {rnd + 1} "
                      f"→ {len(body)} chars (target {target})", flush=True)
        except Exception:  # noqa: BLE001 — fall through to truncation
            pass
    if len(body) > target:
        body = _rule_boundary_truncate(body, target)
        how = "salvage_truncated"
        print(f"    [cap-salvage] {kind}: rule-boundary truncation → "
              f"{len(body)} chars (target {target})", flush=True)

    if getattr(cfg, "nav_number_lint", False):
        nv_hit, nv_reason = nav_number_lint(body)
        if nv_hit:
            return None, "", f"cap_salvage nav lint: {nv_reason}"
    if getattr(cfg, "mechanic_lint", False):
        mech_ok, mreason = mechanic_lint(body, family)
        if not mech_ok:
            return None, "", f"cap_salvage mechanic lint: {mreason}"
    return body, how, ""


def _head_tail_excerpt(txt: str, head: int = 400, tail: int = 1600) -> str:
    """Implementation of head tail excerpt."""
    txt = txt or ""
    if len(txt) <= head + tail + 64:
        return txt
    omitted = len(txt) - head - tail
    return txt[:head] + f"\n[... {omitted} middle chars omitted ...]\n" + txt[-tail:]


def _lesson_block(lessons: list[dict], pred_dir: str = "", cfg=None) -> str:
    """Per-lesson evidence (trajectory excerpts) for grounding. Used alongside
    the aggregated brief — the brief gives commonality, the excerpts give proof."""
    lines: list[str] = []
    for i, l in enumerate(lessons, 1):
        parts = [f"text: {l.get('text','')}"]
        if l.get("evidence"):
            parts.append(f"evidence: {l.get('evidence')}")
        if l.get("counterexample"):
            parts.append(f"counterexample: {l.get('counterexample')}")
        if l.get("confidence") is not None:
            parts.append(f"confidence: {l.get('confidence')}")
        tid = l.get("source_task_id")
        if tid and pred_dir:
            cp = os.path.join(pred_dir, str(tid), "conversation.json")
            if os.path.exists(cp):
                try:
                    with open(cp, encoding="utf-8") as f:
                        conv = json.load(f) or []


                    if len(conv) > 6:
                        conv = (conv[:2] + conv[-4:]
                                if getattr(cfg, "traj_tail_excerpt", True)
                                else conv[:6])
                    excerpt = fmt_trajectory(conv)
                    if excerpt:
                        parts.append(f"trajectory_excerpt:\n{excerpt[:1500]}")
                except Exception:
                    pass
        lines.append(f"### Lesson {i}\n" + " | ".join(parts[:4]))
        if len(parts) > 4:
            lines.append(parts[4])
    return "\n\n".join(lines)


def _brief_block(brief: dict) -> str:
    """Render the aggregated channel brief as a teach-input block."""
    if not brief:
        return ""
    lines: list[str] = []
    cs = brief.get("commonality_summary", "")
    if cs:
        lines.append(f"### Commonality (n={brief.get('n_lessons', '?')} lessons)\n{cs}")
    fps = brief.get("failure_patterns", [])
    if fps:
        fp_lines = []
        for fp in fps:
            tts = ", ".join(fp.get("support_task_types", [])) or "?"
            fp_lines.append(f"- [{fp.get('count', 0)}× across {tts}] {fp.get('pattern', '')}")
        lines.append("### Recurring failure patterns (by support count)\n" + "\n".join(fp_lines))
    pps = brief.get("prioritized_points", [])
    if pps:
        pp_lines = []
        for i, p in enumerate(pps, 1):
            tag = " (cross-task)" if p.get("cross_task") else ""
            pp_lines.append(f"{i}. {p.get('point', '')}{tag}")
        lines.append("### Prioritized points the body MUST contain\n" + "\n".join(pp_lines))
    rfs = brief.get("reusable_facts", [])
    if rfs:
        lines.append("### Reusable facts / affordances\n" + "\n".join(f"- {f}" for f in rfs))
    cfs = brief.get("conflicts", [])
    if cfs:
        lines.append("### Conflicts to resolve deliberately\n" + "\n".join(f"- {c}" for c in cfs))
    pcs = brief.get("promote_candidates", [])
    if pcs:
        lines.append("### Items that belong in a different family expert (do NOT put in Shared)\n"
                     + "\n".join(f"- {p}" for p in pcs))


    vss = brief.get("violation_scenes", [])
    if vss:
        lines.append("### Violation scenes (mechanical scan of THIS epoch's "
                     "failed trajectories — the student broke handbook "
                     "discipline at THESE steps; teach the error-signal "
                     "rule that fixes them)\n" + "\n\n".join(vss))

    gfb = brief.get("qa_goldform")
    if gfb:
        lines.append("### Gold-answer FORM statistics (train/val — what the "
                     "grader rewards)\n" + str(gfb))

    qse = brief.get("qa_success_examples") or []
    if qse:
        lines.append("### Student SUCCESSES this epoch (distill what works: "
                     "where the answer sat, its exact surface form)\n"
                     + "\n".join(f"- {e.get('question', '')} → "
                                 f"{e.get('answer', '')!r}" for e in qse))
    return "\n\n".join(lines)




def _diagnosis_block(brief: dict, cfg=None) -> str:
    """Render the per-task diagnosis table (the lab report) + the genre
    sections the diagnosis classes demand. Genre is a FUNCTION OF EVIDENCE —
    not a style the teacher is begged to vary."""
    if not brief or not brief.get("diagnosis_table"):
        return ""
    lines = ["### Diagnosis table (write from THIS — each row is one failed "
             "task with evidence)"]
    lines += list(brief["diagnosis_table"])
    goals = brief.get("goals") or []
    if goals:
        lines.append("### Task goals of this family (whitelisted material)\n"
                     + "\n".join(f"- {g}" for g in goals if g))
    classes = {str(d.get("class") or "") for d in brief.get("diagnoses", []) or []}
    secs: list[str] = []
    if "COVERAGE" in classes or brief.get("birth") or brief.get("full_rewrite"):
        secs.append(f"TASK MECHANICS — win conditions and the family's causal "
                    f"action (the {_env_word()} command that actually produces the "
                    f"transformation)")
    if "MISSING" in classes or brief.get("birth") or brief.get("full_rewrite"):
        secs.append("STEP-BY-STEP RECIPE — situation → action rules covering "
                    "the missing steps named in the diagnoses")
    if "MISGUIDE" in classes:
        secs.append("COMMON TRAPS with recognition signals — 'if you find "
                    "yourself doing X, you are making mistake Y'")
        secs.append("DO / DON'T contrasts — the correct action vs the "
                    "falsified culprit rule quoted in the diagnosis")


    if "BOUNDARY" in classes:
        secs.append(
            "CANONICAL ANSWER FORM — for every BOUNDARY row above the "
            "student already FOUND the answer and lost on surface form. "
            "Write the family rule that produces the gold's exact shape: "
            "over_complete rows (predicted ⊃ gold) → what to DROP (first "
            "names, modifiers, subtitles, leading 'the'); over_trim rows → "
            "what to KEEP; paraphrase rows → the surface convention "
            "('&' vs 'and', abbreviation, date granularity). One concrete "
            "rule per subtype, citing the row numbers — never a generic "
            "'be precise'.")




    _v13_genre = bool(cfg is not None
                      and getattr(cfg, "v13_genre_sections", False)
                      and brief.get("family"))
    if _v13_genre:
        _priors_hint = (
            " When the brief gives empirical location priors for an object "
            "class, use that order as the concrete search sequence."
            if (getattr(cfg, "v14_search_priors", False)
                and brief.get("search_priors")) else "")
        secs.append(
            "SEARCH PROTOCOL — concrete search order for THIS family's "
            "typical targets: broad surfaces first, then ONE container at a "
            "time (go there → open if closed → look → if the target is "
            "absent, move to the NEXT unopened container; never revisit an "
            "empty one)." + _priors_hint + " Name object/receptacle "
            "CLASSES only — instance "
            "numbers are hard-rejected by the scene lint. Every rule that "
            "names an object class and orders a take MUST carry an explicit "
            "condition word (when/if/unless) in the same line (e.g. 'when "
            "the pan appears, take it') — unconditional imperative fetches "
            "are hard-rejected.")
        secs.append(
            "STUCK RECOVERY — exact action-syntax rules: (a) a take that "
            "returns 'Nothing happens.' while you already hold something → "
            "first put <held object> in/on <nearest receptacle>, then "
            "retry; (b) the same location visited twice with no new "
            "information → pivot to a NEW receptacle class; (c) never pick "
            "up a non-target object.")




        if getattr(cfg, "v14_two_obj_discipline", False) \
                and "two_obj" in str(brief.get("family") or ""):
            secs.append(
                "TWO-OBJECT DISCIPLINE — (a) deliver with `put X in/on Y` "
                "uniformly; use `move` ONLY when the admissible action list "
                "offers no put for that destination; (b) after the first "
                "target is delivered, search ONLY locations you have not "
                "checked yet for the second copy — never reopen the "
                "destination, never re-take the delivered copy.")
    if secs:
        lines.append("### Required sections for this draft (the diagnosis "
                     "classes decide which sections)\n"
                     + "\n".join(f"- {s}" for s in secs))
    if getattr(cfg, "detox_skill_text", False):
        lines.append("HARD REQUIREMENT: every NEW or changed rule must cite "
                     "the diagnosis it treats via the patch's \"targets\" "
                     "JSON field (a list of family-diagnosis numbers from "
                     "the table above, e.g. [\"cool-1\"]). Patches without "
                     "a targets citation are bounced. NEVER write "
                     "'[targets: ...]' or '<target>' markers inside the "
                     "rule text — internal markers in the skill body are "
                     "hard-rejected.")
    else:
        lines.append("HARD REQUIREMENT: every NEW or changed rule must cite the "
                     "diagnosis it treats, inline, e.g. '[targets: cool-1]' "
                     "(family-diagnosis number from the table above). Rules "
                     "without a target citation are bounced.")
    if _v13_genre:
        lines.append("HARD REQUIREMENT: every rule's action verbs must come "
                     "from the environment action vocabulary (go / take / "
                     "put / move / open / close / cool / heat / clean / "
                     "examine / use / inventory / look) — write commands the "
                     "student can EXECUTE, not abstract slogans like 'free "
                     "your hands'.")
    wip_note = brief.get("wip_note")
    if wip_note:
        lines.append(f"### Work-in-progress base\n{wip_note}")
    rej = brief.get("rejected_recent") or []
    if rej:
        rlines = []
        for e in rej:
            chans = ", ".join(c.get("channel", "?") for c in e.get("channels", []))
            summ = e.get("channel_summary") or []
            rlines.append(f"- e{e.get('epoch')} [{e.get('reason')}] {chans}: "
                          + "; ".join(str(s) for s in summ[:3]))





            fd = (e.get("flip_detail") or {})
            if fd and getattr(cfg, "feedback_per_task_detail", True):
                from .memory import render_flip_lines
                rlines.extend(render_flip_lines(
                    fd, v11=bool(getattr(cfg, "v11_coverage_first", False)
                                 and getattr(cfg, "v11_deidentified_feedback",
                                             True)), max_items=8))
        lines.append("### Recently REJECTED drafts for this channel (mutate — "
                     "do NOT repeat; substantial overlap is bounced)\n"
                     + "\n".join(rlines))
    return "\n\n".join(lines)


def _v5_measure_block(brief: dict) -> str:
    """Implementation of v5 measure block."""
    if not brief:
        return ""
    lines: list[str] = []
    sk = str(brief.get("causal_skeleton") or "").strip()
    if sk:
        lines.append("### Family causal skeleton (environment-native — the "
                     "transformation command that ACTUALLY wins this family; "
                     "do not invent a different mechanism)\n" + sk)
    st = brief.get("score_table") or []
    if st:
        lines.append("### This epoch's measurement — per-task baseline wins "
                     "(K trials each; 0/K tasks are the hard bones, "
                     "intermediate tasks are where one good rule flips "
                     "several trials)\n" + "\n".join(st))
    sp = brief.get("search_priors") or []
    if sp:
        lines.append("### Empirical location priors (mined from OUR "
                     "train-split successful rollouts — where each object "
                     "class was ACTUALLY found; search these FIRST, in "
                     "order, before opening blind containers)\n"
                     + "\n".join(f"- {r}" for r in sp))
    ss = brief.get("stable_successes") or []
    if ss:
        names = "\n".join(f"- {str(s.get('task_description') or s.get('id'))}"
                          for s in ss[:16])
        lines.append("### STABLE SUCCESSES — the incumbent already wins ALL K "
                     "trials on these. Your patches MUST NOT break them. If a "
                     "proposed edit could change behavior on any of these, "
                     "drop it or scope it narrowly to the failing tasks.\n"
                     + names)
    demo = str(brief.get("teacher_demo") or "").strip()
    if demo:
        lines.append("### Teacher demonstration (gpt-5.4 solved this exact "
                     "task — concrete steps, imitate the mechanism, not the "
                     "surface wording)\n" + demo[:3000])




    ad = str(brief.get("anchor_digest") or "").strip()
    if ad:
        lines.append("### Anchor failure digest (held-out EXAM SCOPE — "
                     "mechanical pattern counts only; which DISEASES the "
                     "exam tests, never which tasks)\n" + ad)
    sb = str(brief.get("screen_bar") or "").strip()
    if sb:
        lines.append("### The bar you must clear\n" + sb)
    return "\n\n".join(lines)


def _family_section_markers(fam: str) -> tuple[str, str]:
    return (f"<!-- FAMILY_SECTION {fam} -->",
            f"<!-- END_FAMILY_SECTION {fam} -->")


def replace_family_section(body: str, fam: str, section: str) -> str:
    """Compose/replace a marked family section inside the shared body."""
    s, e = _family_section_markers(fam)
    body = remove_family_section(body or "", fam)
    return body.rstrip() + f"\n\n{s}\n{(section or '').strip()}\n{e}\n"


def remove_family_section(body: str, fam: str) -> str:
    s, e = _family_section_markers(fam)
    i = (body or "").find(s)
    if i < 0:
        return body or ""
    j = body.find(e, i)
    if j < 0:
        return body[:i]
    out = body[:i] + body[j + len(e):]
    while "\n\n\n" in out:
        out = out.replace("\n\n\n", "\n\n")
    return out.rstrip() + "\n"


def extract_family_section(body: str, fam: str) -> str:
    """Inner text of a marked family section ('' when absent)."""
    s, e = _family_section_markers(fam)
    i = (body or "").find(s)
    if i < 0:
        return ""
    j = body.find(e, i)
    if j < 0:
        return ""
    return body[i + len(s):j].strip()











_V15_SECTION_BUDGET = 1500



_SEC_BULLET_OK = re.compile(r"^[-*]\s+.*(→|->)\s*`[^`]+`")


def _section_body_lint(section: str) -> str:
    """Implementation of section body lint."""
    bad: list[str] = []
    for ln in (section or "").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if not _SEC_BULLET_OK.match(s):
            bad.append(s[:60])
    if bad:
        return f"{len(bad)} non-mechanical line(s), e.g. {bad[:2]}"
    return ""


def _section_truncate(section: str, cap: int = _V15_SECTION_BUDGET) -> str:
    """Deterministic line-boundary truncation to the chapter budget (the
    bullets are independent rules — dropping a tail line never corrupts a
    surviving one)."""
    if len(section or "") <= cap:
        return section or ""
    out: list[str] = []
    n = 0
    for ln in (section or "").splitlines():
        if n + len(ln) + 1 > cap:
            break
        out.append(ln)
        n += len(ln) + 1
    return "\n".join(out)


def _section_only_diff_ok(current: str, content: str, section: str) -> bool:
    """Implementation of section only diff ok."""
    import difflib
    s, e = _family_section_markers(section)
    cur = (current or "").splitlines()
    new = (content or "").splitlines()

    def _span(lines: list[str]) -> "tuple[int, int] | None":
        try:
            i = lines.index(s)
        except ValueError:
            return None
        try:
            j = lines.index(e, i + 1)
        except ValueError:
            return None
        return (i, j)

    cs, ns = _span(cur), _span(new)
    if ns is None:
        return False
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            None, cur, new).get_opcodes():
        if tag == "equal":
            continue
        if tag in ("delete", "replace"):



            if cs is None:
                if any(cur[k].strip() for k in range(i1, i2)):
                    return False
            elif any(cur[k].strip() and not (cs[0] <= k <= cs[1])
                     for k in range(i1, i2)):
                return False
        if tag in ("insert", "replace"):


            if any(new[k].strip() and not (ns[0] <= k <= ns[1])
                   for k in range(j1, j2)):
                return False
    return True


def _ngram_set(text: str, n: int = 3) -> set:
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    if len(toks) < n:
        return set()
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def _repeat_overlap(body: str, rejected_bodies: list[str],
                    thr: float) -> float | None:
    """Anti-repetition guard: token-3-gram Jaccard of the draft
    vs each archived rejected body. Returns the overlap or None."""
    bs = _ngram_set(body)
    if not bs or thr <= 0:
        return None
    for rb in rejected_bodies:
        rs = _ngram_set(rb)
        if not rs:
            continue
        jac = len(bs & rs) / max(1, len(bs | rs))
        if jac >= thr:
            return round(jac, 3)
    return None


def _load_rejected_bodies(brief: dict) -> list[str]:
    out: list[str] = []
    for e in (brief or {}).get("rejected_recent") or []:
        p = str(e.get("body_path") or "")
        if p and os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as f:
                    out.append(f.read())
            except Exception:  # noqa: BLE001
                pass
    return out


def _v10_rejection_reasons(brief: dict, memory) -> str:
    """Implementation of v10 rejection reasons."""
    lines: list[str] = []

    def _render(e: dict) -> None:
        r = e.get("reason", "?")
        ep = e.get("epoch", "?")
        line = f"- e{ep} [{r}]"
        if e.get("screen_cause"):
            line += f" {e['screen_cause']}"
        lines.append(line)
        fd = e.get("flip_detail") or {}


        if getattr(memory, "_v11", False):
            from .memory import _scrub_task_ids
            lines[:] = [_scrub_task_ids(l) for l in lines]
            if fd.get("fixed_counts") or fd.get("regressed_counts"):
                fc = fd.get("fixed_counts") or {}
                rc = fd.get("regressed_counts") or {}
                if rc:
                    lines.append("    it REGRESSED: " + ", ".join(
                        f"{n}× {k}" for k, n in sorted(rc.items())))
                if fc:
                    lines.append("    it fixed (keep these wins): "
                                 + ", ".join(f"{n}× {k}"
                                             for k, n in sorted(fc.items())))
                return
            from .memory import _scrub_task_ids as _scr
            if fd.get("regressed"):
                lines.append("    it REGRESSED: " + ", ".join(
                    _scr(str(x)) for x in fd["regressed"][:3]))
            if fd.get("fixed"):
                lines.append("    it fixed (keep these wins): " + ", ".join(
                    _scr(str(x)) for x in fd["fixed"][:3]))
            return
        if fd.get("regressed"):
            lines.append(f"    it REGRESSED: {', '.join(fd['regressed'][:3])}")
        if fd.get("fixed"):
            lines.append(f"    it fixed (keep these wins): "
                         f"{', '.join(fd['fixed'][:3])}")

    for e in (brief or {}).get("rejected_recent") or []:
        _render(e)
    if not lines and memory is not None:
        for e in (getattr(memory, "rejected_candidates", []) or [])[-3:]:
            _render(e)
    return "\n".join(lines)[:1200]


def _rejection_response_ok(rr: str, reasons: str) -> bool:
    """Vacuity check for the mandatory rejection_response field: long enough
    AND shares at least one content word with the actual rejection reasons
    (a generic 'I improved the rules' fails)."""
    if len(rr or "") < 30:
        return False
    rw = {w for w in re.findall(r"[a-z]{5,}", (reasons or "").lower())}
    aw = set(re.findall(r"[a-z]{5,}", rr.lower()))
    return bool(rw & aw)


def _change_summary_ok(cs) -> bool:
    """Implementation of change summary ok."""
    if not isinstance(cs, (list, tuple)):
        return False
    entries = [str(x).strip() for x in cs if str(x or "").strip()]
    if not entries:
        return False
    generic = {"improved", "rewrote", "updated", "revised", "polished",
               "rephrased", "clarified", "better", "improvements"}
    for e in entries:
        words = set(re.findall(r"[a-z]{4,}", e.lower()))
        if len(e) >= 25 and not words <= generic:
            return True
    return False


def _rule_set(body: str) -> frozenset:
    """Implementation of rule set."""
    out = set()
    for ln in (body or "").splitlines():
        s = ln.strip()
        if len(s) < 12:
            continue
        if not _RULE_LINE_RE.match(s):
            continue
        s = re.sub(r"^[-*•\d.)\s]+", "", s)
        s = re.sub(r"\s+", " ", s.lower()).strip()
        if len(s) >= 12:
            out.add(s)
    return frozenset(out)


def _rule_tokens(s: str) -> set:
    return set(re.findall(r"[a-z0-9]+", (s or "").lower()))


def rule_diff_stats(body_a: str, body_b: str, pair_thr: float = 0.8) -> dict:
    """Implementation of rule diff stats."""
    ra, rb = _rule_set(body_a), _rule_set(body_b)

    def _covered(x, pool) -> bool:
        if x in pool:
            return True
        tx = _rule_tokens(x)
        if not tx:
            return False
        for y in pool:
            ty = _rule_tokens(y)
            if ty and len(tx & ty) / max(1, len(tx | ty)) >= pair_thr:
                return True
        return False

    cov_a = sum(1 for x in ra if _covered(x, rb)) / max(1, len(ra))
    cov_b = sum(1 for y in rb if _covered(y, ra)) / max(1, len(rb))
    added = sum(1 for x in ra if not _covered(x, rb))
    removed = sum(1 for y in rb if not _covered(y, ra))
    return {"added": added, "removed": removed, "cov_a": round(cov_a, 3),
            "cov_b": round(cov_b, 3), "n_a": len(ra), "n_b": len(rb)}


def _behaviorally_equivalent(body_a: str, body_b: str) -> bool:
    """Implementation of behaviorally equivalent."""
    st = rule_diff_stats(body_a, body_b)
    return st["added"] == 0 and st["removed"] == 0


def _llm_rule_equivalent(content: str, current: str, cfg) -> bool | None:
    """Implementation of llm rule equivalent."""
    ra = "\n".join(f"- {r}" for r in sorted(_rule_set(content)))
    rb = "\n".join(f"- {r}" for r in sorted(_rule_set(current)))
    if not ra or not rb:
        return None
    user = (
        f"Two versions of an {_env_word()} skill manual follow — RULE LINES only. "
        "Decide whether they prescribe DIFFERENT BEHAVIOR for the student "
        "agent: a rule added, removed, or changed in meaning (different "
        "action, different condition, different target ordering) counts as "
        "different; rewording/reordering/reformatting the SAME rules does "
        "not.\n\n## Version A (candidate)\n" + ra[:4000]
        + "\n\n## Version B (incumbent)\n" + rb[:4000]
        + "\n\nAnswer ONLY strict JSON: {\"behaviorally_different\": true|false,"
          " \"differing_rules\": [\"...\"]}.")
    try:
        resp, _ = _chat_optimizer_resilient(
            system="You are a strict semantic-diff judge for agent skill "
                   "manuals. Answer only the requested JSON.",
            user=user, max_completion_tokens=800, retries=2,
            stage="rule_equiv_judge")
        data = extract_json(resp)
        if data is None:
            return None
        return not bool(data.get("behaviorally_different"))
    except Exception:  # noqa: BLE001
        return None


def _anchor_leak_check(content: str, combos: list) -> str:
    """Implementation of anchor leak check."""
    if not combos:
        return ""
    for ln in (content or "").splitlines():
        low = f" {ln.lower()} "
        for obj, recep in combos:
            if obj == recep or len(obj) < 3 or len(recep) < 3:
                continue
            if re.search(rf"\b{re.escape(obj)}\b", low) and \
                    re.search(rf"\b{re.escape(recep)}\b", low):
                return f"line binds anchor-specific combo {obj}+{recep}: " \
                       f"'{ln.strip()[:90]}'"
    return ""


def _counterexamples_block(library: SkillLibrary, routed_id: str | None) -> str:
    if not routed_id:
        return ""
    r = library.by_id(routed_id)
    if r is None:
        return ""
    lines: list[str] = []
    for ev in r.evidence[-6:]:
        for lt in ev.get("lesson_texts", []):
            lines.append(f"- (past lesson, may be reaffirmed or revised) {lt}")
        if ev.get("note"):
            lines.append(f"- (risk note) {ev['note']}")
    return "\n".join(lines[:8]) if lines else ""






_PRIME_OBJECTS = {
    "pot", "pan", "skillet", "plate", "bowl", "mug", "cup", "fork", "knife",
    "spoon", "apple", "tomato", "potato", "lettuce", "egg", "bread", "cd",
    "creditcard", "cellphone", "keychain", "pen", "pencil", "remotecontrol",
    "soapbar", "spraybottle", "towel", "cloth", "pillow", "blanket", "book",
    "laptop", "box", "candle", "desklamp", "garbagecan",
}









_PRIME_TRIGGERS = (
    "take only", "fetch only", "grab only", "pick up only", "get only",
    "only take", "only fetch", "only grab", "only pick up", "only get",
    "take just", "fetch just", "grab just", "pick up just",
    "take the requested", "fetch the requested", "grab the requested",
    "take the target", "fetch the target", "grab the target",
    "take the exact", "fetch the exact",
)


def _lex_prime_hit(body: str) -> str | None:
    """Detect target restrictions expressed as a list of
    ≥2 concrete fetchable objects within a short window, near a target-prime
    trigger phrase. Returns the offending snippet or None. Conservative — only
    fires on a clear enumeration-as-target."""
    low = body.lower()

    for trig in _PRIME_TRIGGERS:
        start = 0
        while True:
            idx = low.find(trig, start)
            if idx < 0:
                break
            window = low[idx: idx + 120]
            hits = [o for o in _PRIME_OBJECTS if o in window]


            if len(set(hits)) >= 2:
                return body[idx: idx + 120].replace("\n", " ")
            start = idx + 1
    return None


def lint_body(body: str, route_card: str, kind: str, cfg) -> tuple[bool, str]:
    """Implementation of lint body."""
    if kind != "routed":
        return False, ""

    from .library import replace_protected_field
    bare = replace_protected_field(body, "routed", "")
    lex = _lex_prime_hit(bare)
    if lex:
        return True, f"lexical prime: '{lex[:80]}'"
    return False, ""










_FURNITURE = {
    "countertop", "diningtable", "stoveburner", "fridge", "microwave",
    "sinkbasin", "cabinet", "drawer", "shelf", "dresser", "sidetable",
    "desk", "sofa", "armchair", "coffeemachine", "toaster", "garbagecan",
    "bathtubbasin", "toilet", "safe", "bed", "bookshelf",
    "closet", "ottoman", "footstool", "laundryhamper", "towelholder",
    "toiletpaperhanger", "cart",
}
_SWEEP_FIXTURE_RE = re.compile(
    r"\bgo to\s+([a-z]+)\s+(\d+)\b", re.IGNORECASE)
_OBJECT_CASE_RE = re.compile(
    r"\bif the (?:target|goal|object|requested object) is (?:a |an |some )?"
    r"([a-z]+)\b", re.IGNORECASE)




_OBJECT_FOR_TARGET_RE = re.compile(
    r"\bfor (?:a|an|the) ([a-z]+)[ -]target\b", re.IGNORECASE)
_OBJECT_DASH_TARGET_RE = re.compile(
    r"\b([a-z]+)-target\b", re.IGNORECASE)


def hardcode_lint(body: str) -> tuple[bool, str]:
    """Implementation of hardcode lint."""
    low = (body or "").lower()







    _cond = (" if ", "unless", "fails", "until", "otherwise", "else ")
    for line in low.splitlines():
        if "→" not in line and "->" not in line:
            continue
        gos = [m for m in _SWEEP_FIXTURE_RE.finditer(line)
               if m.group(1) in _FURNITURE]
        distinct = {m.group(1) for m in gos}
        if len(distinct) < 3:
            continue

        span = line[gos[0].start():gos[-1].end()]
        if any(c in f" {span} " for c in _cond):
            continue
        return True, (f"scene sweep: ≥3 numbered fixtures chained in "
                      f"one line ({sorted(distinct)[:6]})")




    objs = {o for o in _OBJECT_CASE_RE.findall(low) if o in _PRIME_OBJECTS}
    objs |= {o for o in _OBJECT_FOR_TARGET_RE.findall(low)
             if o in _PRIME_OBJECTS}
    objs |= {o for o in _OBJECT_DASH_TARGET_RE.findall(low)
             if o in _PRIME_OBJECTS}
    if len(objs) >= 2:
        return True, (f"object special-casing: per-object rules for "
                      f"{sorted(objs)[:6]}")
    return False, ""







_NAV_BARE_RE = re.compile(
    r"\bgo to (?!a |an |another |any |the nearest |the closest )"
    r"(?:the )?([a-z]+)(?![a-z0-9]*\s+\d)\b", re.IGNORECASE)


def nav_number_lint(body: str) -> tuple[bool, str]:
    """Refuse a body with bare 'go to <receptacle>' commands (no instance
    number). Returns (violated, reason)."""
    hits: list[str] = []
    for m in _NAV_BARE_RE.finditer(body or ""):
        noun = m.group(1).lower()
        if noun in _FURNITURE:
            hits.append(noun)
    if hits:
        uniq = sorted(set(hits))
        return True, (f"unnumbered navigation: 'go to {uniq[0]}' ×"
                      f"{hits.count(uniq[0])} lacks the instance number — "
                      f"write 'go to {uniq[0]} 1' (ALFWorld commands need the "
                      f"instance id; {len(hits)} hit(s) on {uniq[:5]})")
    return False, ""










_QA_ANSWER_VERBATIM_RE = re.compile(
    r"(?:answer|respond|reply|output|return)\s+(?:with\s+|is\s+|:)?\s*"
    r"['\"]([^'\"]{2,80})['\"]", re.I)

_QA_ABS_LEN_RE = re.compile(
    r"(prefer the longer|never over[- ]trim|always (?:prefer|choose|keep) "
    r"the (?:full|longer|complete)|when in doubt[^.\n]*(?:longer|full|"
    r"complete))", re.I)
_QA_QUALIFIER_RE = re.compile(r"\b(when|if|unless|only|for \w+ questions|"
                              r"except)\b", re.I)


def _qa_train_gold_set(split_dir: str) -> frozenset:
    """Lowercased TRAIN+VAL gold answers (never test) for the memorization
    lint. Cached per split_dir."""
    cache = getattr(_qa_train_gold_set, "_cache", {})
    if split_dir in cache:
        return cache[split_dir]
    out: set[str] = set()
    try:
        import json as _json
        for split in ("train", "val"):
            p = os.path.join(split_dir, split, "items.json")
            if not os.path.exists(p):
                continue
            with open(p, encoding="utf-8") as f:
                for it in _json.load(f):
                    for a in (it.get("answers") or []):
                        a = str(a).strip().lower()
                        if len(a) >= 3:
                            out.add(a)
    except Exception:  # noqa: BLE001 — lint failure must not block teach
        out = set()
    _qa_train_gold_set._cache = {**cache, split_dir: frozenset(out)}
    return _qa_train_gold_set._cache[split_dir]


def qa_hardcode_lint(body: str, cfg) -> tuple[bool, str]:
    """Implementation of qa hardcode lint."""
    text = body or ""
    golds = _qa_train_gold_set(str(getattr(cfg, "split_dir", "") or ""))
    for m in _QA_ANSWER_VERBATIM_RE.finditer(text):
        phrase = m.group(1).strip().lower()
        if phrase and phrase in golds:
            return True, (f"memorized training answer: the rule prescribes "
                          f"'{m.group(1)}' verbatim (a train-set gold "
                          f"answer). Write the RULE for finding the answer "
                          f"type, never the answer itself.")
    for line in text.splitlines():
        if _QA_ABS_LEN_RE.search(line) and not _QA_QUALIFIER_RE.search(line):
            return True, (f"unqualified absolute length rule: "
                          f"'{line.strip()[:120]}' — length preference must "
                          f"be scoped (per question type / condition); the "
                          f"gold form is the SHORT canonical span.")
    return False, ""










_QA_BACKTICK_SPAN_RE = re.compile(r"`([^`\n]{2,80})`")
_QA_ANSWERTAG_SPAN_RE = re.compile(r"<answer>\s*([^<\n]{1,80}?)\s*</answer>",
                                   re.I)


_QA_PRESCRIPTIVE_VERB_RE = re.compile(
    r"\b(answer|return|respond|reply|output|use|pick|choose|write|give|"
    r"yield|produce)\b", re.I)


def qa_memorized_lines(body: str, cfg) -> list[tuple[str, str]]:
    """Implementation of qa memorized lines."""
    golds = _qa_train_gold_set(str(getattr(cfg, "split_dir", "") or ""))
    if not golds:
        return []
    hits: list[tuple[str, str]] = []
    for line in (body or "").splitlines():
        if not _QA_PRESCRIPTIVE_VERB_RE.search(line):
            continue
        spans = [m.group(1) for m in _QA_BACKTICK_SPAN_RE.finditer(line)]
        spans += [m.group(1)
                  for m in _QA_ANSWERTAG_SPAN_RE.finditer(line)]
        spans += [m.group(1) for m in _QA_ANSWER_VERBATIM_RE.finditer(line)]
        for sp in spans:
            spn = sp.strip().strip("\"'`").lower()
            if len(spn) >= 3 and spn in golds:
                hits.append((line.strip(), sp.strip()))
                break
    return hits


def qa_hardcode_lint_v2(body: str, cfg) -> tuple[bool, str]:
    """Implementation of qa hardcode lint v2."""
    hit, reason = qa_hardcode_lint(body, cfg)
    if hit:
        return hit, reason
    mem = qa_memorized_lines(body, cfg)
    if mem:
        line, gold = mem[0]
        return True, (f"memorized training answer: the rule prescribes "
                      f"'{gold}' verbatim ('{line[:120]}'). Teach the "
                      f"DECISION PROCEDURE for finding the answer, never "
                      f"the answer itself.")
    return False, ""


_CLEANSE_SYSTEM = (
    "You are a meticulous editor of QA skill manuals. You rewrite lines "
    "that prescribe specific memorized answers into the GENERAL decision "
    "procedure behind them, without touching anything else.")

_CLEANSE_PROMPT = """The skill manual section below contains lines that prescribe specific memorized answers (each flagged line is quoted with →). Those answers came from practice questions and are USELESS on new questions — worse, they crowd out real methodology.

Rewrite the section following these rules:
1. Replace every flagged line with the GENERAL decision procedure it instantiates (how to FIND such an answer from the retrieved context: what anchor to look for, which span shape to prefer, what trap to avoid). Never name the specific answer entity again.
2. Keep every NON-flagged line byte-identical, in the same order.
3. Keep the markdown structure (headings, list markers) and keep the total length at or below the original.
4. Output ONLY the rewritten section — no commentary.

Section kind: {kind} ({channel})
Original section:
---BEGIN---
{content}
---END---

Flagged lines to rewrite:
{flagged}
"""


def qa_cleanse_rewrite(kind: str, channel: str, content: str,
                       hits: list[tuple[str, str]],
                       *, max_completion_tokens: int = 4096) -> str | None:
    """Implementation of qa cleanse rewrite."""
    if not hits:
        return content
    flagged = "\n".join(f"- {ln}  → (prescribes memorized answer '{g}')"
                        for ln, g in hits)
    user = (_CLEANSE_PROMPT
            .replace("{kind}", kind)
            .replace("{channel}", channel)
            .replace("{content}", content)
            .replace("{flagged}", flagged))
    resp, _usage = _chat_optimizer_resilient(
        system=_CLEANSE_SYSTEM, user=user,
        max_completion_tokens=max_completion_tokens,
        retries=3, stage="qa_library_cleanse")
    text = (resp or "").strip()
    if not text:
        return None

    m = re.search(r"```(?:markdown|md)?\s*\n(.*?)```", text, re.DOTALL)
    if m and "---BEGIN---" not in text:
        text = m.group(1).strip()
    return text




_RULE_AUDIT_SYSTEM = (
    "You are a meticulous editor of an instruction manual for a Jeopardy-"
    "style QA model. You audit ONE manual unit at a time for internal "
    "health problems ONLY: (a) two rules that contradict each other; "
    "(b) duplicate rules stating the same instruction twice; (c) stale "
    "rules that reference procedures the rest of the unit no longer uses; "
    "(d) vacuous filler that states the obvious without changing any "
    "decision. You NEVER add new domain knowledge, never mention specific "
    "quiz answers, and never delete a rule that carries real decision "
    "content. If the unit is healthy, reply with exactly: OK")

_RULE_AUDIT_PROMPT = (
    "Audit this {kind} unit (channel: {channel}) of a QA instruction "
    "manual.\n\n"
    "Fix ONLY: contradictions between rules, exact-duplicate rules, stale "
    "cross-references, and vacuous filler. Merge duplicates by keeping the "
    "clearer wording. Preserve every rule that carries decision content, "
    "the existing section structure, and roughly the current length "
    "(never longer).\n\n"
    "If nothing needs fixing, reply with exactly: OK\n"
    "Otherwise reply with the FULL revised unit text (no commentary, no "
    "code fence).\n\n"
    "=== UNIT ===\n{content}")


def qa_rule_audit_unit(kind: str, channel: str, content: str,
                       *, max_completion_tokens: int = 4096
                       ) -> str | None:
    """Implementation of qa rule audit unit."""
    user = (_RULE_AUDIT_PROMPT
            .replace("{kind}", kind)
            .replace("{channel}", channel)
            .replace("{content}", content))
    resp, _usage = _chat_optimizer_resilient(
        system=_RULE_AUDIT_SYSTEM, user=user,
        max_completion_tokens=max_completion_tokens,
        retries=3, stage="qa_rule_audit")
    text = (resp or "").strip()
    if not text:
        return None
    if text.upper() == "OK":
        return ""
    m = re.search(r"```(?:markdown|md)?\s*\n(.*?)```", text, re.DOTALL)
    if m and "---BEGIN---" not in text:
        text = m.group(1).strip()
    return text or None












def _scene_lint(content: str, blacklist) -> str:
    """Implementation of scene lint."""
    if not (content or "").strip():
        return ""
    bl = {str(o).lower() for o in (blacklist or []) if len(str(o)) >= 3}
    for ln in (content or "").lower().splitlines():







        if "e.g." in ln or "example" in ln or "syntax" in ln:
            continue









        ln_nb = re.sub(r"`[^`]*`", " ", ln)
        gos = [m for m in _SWEEP_FIXTURE_RE.finditer(ln)
               if m.group(1) in _FURNITURE]
        if gos:
            connected = ("→" in ln or "->" in ln or " then " in f" {ln} "
                         or "," in ln)
            if connected:
                by_noun: dict[str, set] = {}
                for m in gos:
                    by_noun.setdefault(m.group(1), set()).add(m.group(2))
                rep = {n: sorted(ids) for n, ids in by_noun.items()
                       if len(ids) >= 2}
                if rep:
                    return (f"numbered furniture sequence: same fixture "
                            f"with distinct instance ids {dict(list(rep.items())[:3])} "
                            f"in '{ln.strip()[:90]}'")
                if len(gos) >= 3 and len(by_noun) < 3:
                    return (f"numbered furniture sequence: {len(gos)} go-tos "
                            f"over <3 distinct fixtures "
                            f"({sorted(by_noun)}) in '{ln.strip()[:90]}'")
        if not bl:
            continue
        for obj in bl:
            if re.search(rf"\b{re.escape(obj)}\s+\d+\b", ln_nb):
                return (f"blacklisted object + instance number '{obj} N' "
                        f"in '{ln.strip()[:90]}'")
            if not any(c in f" {ln} " for c in (" if ", " when ",
                                                " unless ", " if\n")):
                if re.search(rf"\b(?:always|immediately)\b[^.]*"
                             rf"\b(?:take|pick up|grab)\b[^.]*"
                             rf"\b{re.escape(obj)}\b", ln) or \
                   re.search(rf"\b(?:take|pick up|grab)\b[^.]*"
                             rf"\b{re.escape(obj)}\b[^.]*"
                             rf"\b(?:always|immediately)\b", ln):
                    return (f"unconditional imperative on blacklisted "
                            f"object '{obj}' in '{ln.strip()[:90]}'")
    return ""











_POISON_TAKE_RE = re.compile(
    r"\btake\b[^.!?;]*\b(?:from|out of)\b[^.!?;]*"
    r"\b(?:destination|there|receptacle)\b")
_POISON_BACK_RE = re.compile(r"\b(?:place|put|move)\b[^.!?;]*\bback\b")
_POISON_EXEMPT_RE = re.compile(r"transform|untransform|cool|heat|clean")
_POISON_NEG_RE = re.compile(r"\b(?:never|do not|don't|must not|avoid)\b")


def _v14_poison_lint(content: str) -> str:
    """Hard-refuse the destination self-harm pattern. Returns the hit
    description or "" (clean)."""
    for ln in (content or "").lower().splitlines():
        if "e.g." in ln or "example" in ln or "syntax" in ln:
            continue
        if _POISON_NEG_RE.search(ln):
            continue
        if _POISON_TAKE_RE.search(ln) and _POISON_BACK_RE.search(ln) \
                and not _POISON_EXEMPT_RE.search(ln):
            return (f"destination self-harm rule (take-from-destination + "
                    f"put-back, no transform exemption) in "
                    f"'{ln.strip()[:90]}'")
    return ""









_MECHANIC_PATTERNS = {
    "pick_clean_then_place_in_recep": r"clean\s+.+?\s+with\s+\w*sinkbasin",
    "pick_cool_then_place_in_recep": r"cool\s+.+?\s+with\s+\w*fridge",
    "pick_heat_then_place_in_recep": r"heat\s+.+?\s+with\s+\w*microwave",
}
_MECHANIC_SKELETONS = {
    "pick_clean_then_place_in_recep":
        "- CORE MECHANIC: to clean the target you must HOLD it and use "
        "`clean <target> 1 with sinkbasin 1` at a sinkbasin. Rinsing, soaking "
        "or placing it near a sinkbasin does NOT clean it.\n",
    "pick_cool_then_place_in_recep":
        "- CORE MECHANIC: to cool the target you must HOLD it and use "
        "`cool <target> 1 with fridge 1` at a fridge. Putting it inside the "
        "fridge (open/put/close) does NOT cool it.\n",
    "pick_heat_then_place_in_recep":
        "- CORE MECHANIC: to heat the target you must HOLD it and use "
        "`heat <target> 1 with microwave 1` at a microwave. Placing it inside "
        "the microwave does NOT heat it.\n",
}


def _norm_family_str(tt: str) -> str:
    t = str(tt or "").split("__")[-1]
    return t[:-len("_simple")] if t.endswith("_simple") else t


def mechanic_lint(body: str, family: str) -> tuple[bool, str]:
    """Implementation of mechanic lint."""
    fam = _norm_family_str(family)
    pat = _MECHANIC_PATTERNS.get(fam)
    if not pat:
        return True, ""
    if re.search(pat, body or "", flags=re.IGNORECASE):
        return True, ""
    return False, (f"body lacks the causal action for family '{fam}' "
                   f"(must state it as e.g. the ALFWorld command, pattern "
                   f"'{pat}')")


def _detect_family(kind: str, channel_id: str | None, brief: dict,
                   library: SkillLibrary, cfg=None) -> str:
    """Best-effort task family of a teach channel (normalized)."""
    if kind == "routed" and channel_id:
        from .gate import _dominant_type_of
        fam = _dominant_type_of(library, channel_id, cfg)
        if fam:
            return fam
    tts = [str(l.get("source_task_type") or "")
           for l in (brief or {}).get("source_lessons", []) or []]
    tts = [_norm_family_str(t) for t in tts if t]
    if tts:
        from collections import Counter
        return Counter(tts).most_common(1)[0][0]
    fam = str((brief or {}).get("family") or "")
    return _norm_family_str(fam)



def evidence_review(body: str, brief: dict, family: str, cfg,
                    kind: str = "routed") -> tuple[bool, str]:
    """Evidence review."""
    if not getattr(cfg, "evidence_review", False):
        return True, ""
    system = (f"You are a pragmatic quality reviewer for {_env_word()} skill documents. "
              "You flag REAL defects only — never style. Answer ONLY with strict "
              "JSON {\"ok\": true|false, \"issues\": [\"...\"]}.")
    brief_txt = _brief_block(brief)[:3000] if brief else "(no brief)"
    kind_note = ("This is the SHARED manual: it legitimately covers ALL task "
                 "families and general search/strategy policies."
                 if kind == "shared" else
                 f"This is a skill body for the {family or 'unknown'} family.")
    user = (f"## Channel kind / family\n{kind_note}\n\n"
            f"## Candidate skill body\n{(body or '')[:6000]}\n\n"
            f"## Evidence brief it was written from\n{brief_txt}\n\n"
            f"## Checklist — flag ONLY these real defects\n"
            f"{_review_defect_items()}"
            f"3. The body is pure slogan — no operational content at all.\n\n"
            f"## Explicitly NOT defects (never flag these)\n"
            f"- Strategy, search order, counting, bookkeeping, loop-avoidance, "
            f"remembering fixture locations, conditional branches ('if X is "
            f"visible ...'), placeholder names (X, Y, S). These ARE the "
            f"substance of a skill manual — they are not 'non-executable "
            f"steps'.\n"
            f"- General good practice not tied to one specific failure pattern "
            f"(e.g. 'open closed containers when searching').\n"
            f"- Style, verbosity, structure, minor omissions.\n"
            f"When in doubt: ok=true.")
    try:
        resp, _ = _chat_optimizer_resilient(system=system, user=user,
                                 max_completion_tokens=2048, retries=2,
                                 stage="evidence_review")
        data = extract_json(resp)
        if not isinstance(data, dict):
            return True, ""
        ok = bool(data.get("ok", True))
        issues = data.get("issues") or []
        issues_txt = "; ".join(str(i) for i in issues[:5])
        return ok, issues_txt
    except Exception:  # noqa: BLE001 — review outage must not block training
        return True, ""


def _reteach_body(kind: str, channel_id: str | None, current: str,
                  candidate: str, issues: list[str], cfg,
                  want_targets: bool = False):
    """Implementation of reteach body."""
    system = load_prompt("teach_rewrite")
    targets_note = (
        " Include the diagnosis citations as a top-level JSON field "
        "\"targets\": [\"<family>-<n>\", ...] (one entry per diagnosis the "
        "body treats). Do NOT put '[targets: ...]' markers inside the body "
        "text." if want_targets else "")
    json_shape = ("{\"new_content\": \"...\", \"targets\": [\"...\"]}"
                  if want_targets else "{\"new_content\": \"...\"}")
    user = (f"## Channel\nkind={kind}, id={channel_id or 'new'}\n\n"
            f"## Current library body\n{(current or '(empty)')[:5000]}\n\n"
            f"## Your previous candidate (FAILED quality checks)\n"
            f"{(candidate or '')[:6000]}\n\n"
            f"## Issues to fix\n" + "\n".join(f"- {i}" for i in issues) + "\n\n"
            f"## Environment Spec\n{_env_spec()}\n\n"
            f"## Output Instruction\nReturn the FULL corrected body as strict "
            f"JSON {json_shape}. Keep every correct rule; fix "
            f"exactly the listed issues.{targets_note}")
    try:
        resp, _ = _chat_optimizer_resilient(system=system, user=user,
                                 max_completion_tokens=cfg.teach_max_tokens,
                                 retries=2, stage="teach_repair")
        data = extract_json(resp)
        nc = str((data or {}).get("new_content", "")).strip()
        tg = (data or {}).get("targets") if want_targets else None
        return (nc + "\n" if nc else None), tg
    except Exception:  # noqa: BLE001
        return None, None


def _genre_hint_for_classes(classes: list[str]) -> str:
    """Implementation of genre hint for classes."""
    hints = []
    for c in classes:
        if c == "COVERAGE":
            hints.append("TASK MECHANICS (the causal action + win conditions)")
        elif c == "MISSING":
            hints.append("STEP-BY-STEP RECIPE (situation → action rules)")
        elif c == "MISGUIDE":
            hints.append("DO/DON'T CONTRAST (wrong approach vs correct approach)")
        elif c == "PLANNING" or c == "CAPABILITY":
            hints.append("TASK-LEVEL PLAN (phases, entry/exit conditions)")
        elif c == "ROUTING":
            hints.append("ROUTE CARD CLARIFICATION (which expert handles this)")
    return " + ".join(hints) if hints else "GENERAL RULE"


def _trajectory_pairs_block(brief: dict, teacher_trajectories: dict[str, list[dict]],
                            pred_dir: str, cfg=None) -> tuple[str, int, int]:
    """Implementation of trajectory pairs block."""
    if not teacher_trajectories:
        return "", 0, 0
    diagnoses = (brief or {}).get("diagnoses", []) or []

    task_diag_map: dict[str, list[str]] = {}
    for d in diagnoses:
        tid = d.get("task_id", "")
        if tid:
            task_diag_map.setdefault(str(tid), []).append(d.get("class", "UNKNOWN"))




    meta = (brief or {}).get("_teacher_traj_meta") or {}
    _v10 = bool(cfg is not None and getattr(cfg, "v10_teacher_signal", False))
    _partial = _v10 and getattr(cfg, "v10_partial_traj_pairs", True)
    _fam_demo = _v10 and getattr(cfg, "v10_family_demo_fallback", True)

    lessons = (brief or {}).get("source_lessons", []) or []
    _window = 8 if _v10 else 5
    pairs: list[str] = []
    seen_tids: set[str] = set()
    for lesson in lessons[:_window]:
        tid = str(lesson.get("source_task_id", ""))
        if not tid or tid in seen_tids:
            continue
        teacher_conv = teacher_trajectories.get(tid)
        if not teacher_conv:
            continue
        m = meta.get(tid) or {}
        won = bool(m.get("won", True))
        prog = m.get("progress") or {}
        if not won:
            if not _partial:
                continue
            if not (prog.get("took_target") or prog.get("causal_emitted")):
                continue
        seen_tids.add(tid)


        student_traj_path = os.path.join(pred_dir, str(tid), "conversation.json")
        student_traj_text = ""
        if os.path.exists(student_traj_path):
            try:
                with open(student_traj_path, encoding="utf-8") as f:
                    student_conv = json.load(f)
                student_traj_text = fmt_trajectory(student_conv)
            except Exception:
                pass

        teacher_traj_text = fmt_trajectory(teacher_conv)




        tail_on = getattr(cfg, "traj_tail_excerpt", True)
        if tail_on:
            student_ex = _head_tail_excerpt(student_traj_text, 400, 1600)
            teacher_ex = _head_tail_excerpt(teacher_traj_text, 400, 1600)
        else:
            student_ex = student_traj_text[:2000]
            teacher_ex = teacher_traj_text[:2000]


        diag_classes = task_diag_map.get(tid, ["UNKNOWN"])
        genre_hint = _genre_hint_for_classes(diag_classes)

        if won:
            teacher_head = "**Teacher Success Trajectory (SUCCESS):**"
            how_to = (
                "**→ HOW TO USE THIS PAIR:** The diagnosis above tells you "
                "WHAT TYPE of lesson to write "
                f"({genre_hint}). The success trajectory shows you "
                "the CORRECT CONTENT for that lesson. Extract the relevant "
                "information for the genre — don't copy the whole trajectory, "
                "don't constrain yourself to a single step if the diagnosis "
                "calls for a broader lesson.")
        else:
            teacher_head = ("**Teacher ATTEMPT — TEACHER ALSO FAILED "
                            "(partial progress only, NOT ground truth):**")
            how_to = (
                "**→ HOW TO USE THIS PAIR:** the teacher ALSO failed this "
                "task — read its attempt for the PART THAT WENT FURTHER "
                "than the student (it "
                + ("reached the causal transformation; "
                   if prog.get("causal_emitted") else "")
                + ("at least secured the target object; "
                   if prog.get("took_target") else "")
                + "then compare WHERE both died. Extract the correct "
                "mechanism prefix only; never copy its failing tail.")

        pairs.append(
            f"### Pair {len(pairs)+1}: task_id={tid}\n"
            f"Task: {lesson.get('source_task_desc', '')}\n"
            f"Diagnosis: {', '.join(diag_classes)} → Genre: {genre_hint}\n\n"
            f"**Student Failure Trajectory (FAILED):**\n{student_ex}\n\n"
            f"{teacher_head}\n{teacher_ex}\n\n"
            f"{how_to}"
        )




    fam_demos: list[str] = []
    if not pairs and _fam_demo:
        bfam = str((brief or {}).get("family") or "")
        if bfam and meta:
            won_ids = [t for t, m in meta.items()
                       if t in teacher_trajectories
                       and str((m or {}).get("family") or "") == bfam
                       and (m or {}).get("won")]
            part_ids = [t for t, m in meta.items()
                        if t in teacher_trajectories
                        and str((m or {}).get("family") or "") == bfam
                        and not (m or {}).get("won")
                        and (((m or {}).get("progress") or {}).get(
                            "causal_emitted"))]
            for tid in (won_ids + part_ids)[:2]:
                conv = teacher_trajectories.get(tid)
                if not conv:
                    continue
                ex = _head_tail_excerpt(fmt_trajectory(conv), 400, 1600)
                tag = ("teacher solved this one"
                       if (meta.get(tid) or {}).get("won")
                       else "teacher attempt, partial progress only")
                fam_demos.append(
                    f"### Family-demo: task_id={tid} ({tag})\n"
                    f"DIFFERENT TASK, same family — reference the MECHANICS "
                    f"only (how the causal transformation is executed), not "
                    f"the objects or the route.\n{ex}")
    if fam_demos:
        print(f"    [teach] trajectory pairs: 0 exact, "
              f"{len(fam_demos)} family-demo block(s) attached", flush=True)
        return ("## Family Mechanics Demonstrations (v10 — no exact-match "
                "trajectory for THIS task; these are same-family references)\n\n"
                + "\n\n".join(fam_demos), 0, len(lessons[:_window]))

    if not pairs:









        if lessons:
            print(f"    [teach][warn] trajectory pairs: 0 built although "
                  f"{len(teacher_trajectories)} teacher trajectories are "
                  f"available (brief source_lessons n="
                  f"{len((brief or {}).get('source_lessons') or [])}) — check "
                  f"the source_lessons wiring", flush=True)
        return "", 0, len(lessons[:_window])



    print(f"    [teach] trajectory pairs: {len(pairs)}/{len(lessons[:_window])} "
          f"lessons paired", flush=True)
    return (
        "## Failure-Success Trajectory Pairs\n\n"
        "These pairs show WHAT WENT WRONG (student) vs WHAT CORRECT LOOKS LIKE "
        "(teacher). The Diagnosis column tells you the LESSON TYPE to write. "
        "The success trajectory gives you the GROUND TRUTH content for that lesson.\n\n"
        + "\n\n---\n\n".join(pairs)
    ), len(pairs), len(lessons[:_window])


def _teach_one(args: tuple) -> dict:
    (kind, channel_id, brief, library, cfg, pred_dir, memory, idx, total,
     variant, teacher_trajectories) = args
    system = load_prompt("teach_rewrite")
    current = ""
    current_card = ""
    current_sig: list[str] = []
    if kind == "shared":
        current = library.shared.content
    elif kind == "routed":
        r = library.by_id(channel_id)
        if r is None:
            return {"kind": kind, "id": channel_id, "error": "missing channel"}
        current = r.content
        current_card = r.route_card
        current_sig = list(r.signature_keywords or [])



    if (brief or {}).get("wip_content"):
        current = str(brief["wip_content"])
        if (brief or {}).get("wip_route_card"):
            current_card = str(brief["wip_route_card"])

    chan_block = (f"kind={kind}, id={channel_id or 'new'}\n")
    if current:
        chan_block += f"current content:\n{current[:6000]}"
    if current_card:
        chan_block += f"\ncurrent route_card: {current_card}"

    lessons = (brief or {}).get("source_lessons", []) or []
    ce = _counterexamples_block(library, channel_id if kind == "routed" else None)
    mem_block = memory.teach_memory_block() if memory else ""


    fam_section = str((brief or {}).get("family_section") or "")
    routing_card_only = bool((brief or {}).get("routing_card_only"))

    shared_section = (str((brief or {}).get("shared_section") or "")
                      if kind == "shared" else "")
    has_diag = bool((brief or {}).get("diagnoses"))



    patch_mode = bool(current.strip()) and not bool((brief or {}).get("full_rewrite")) \
        and not fam_section and not routing_card_only and not shared_section
    budget = getattr(cfg, "edit_budget", 4)



    atomic_note = (
        "HARD RULE — every patch must be a concrete STEP-LEVEL ACTION rule "
        "(an exact command or an if-this-then-that-DO-this behavior, e.g. "
        "'if go to desklamp fails, next go to desk 1, dresser 1, sidetable 1 "
        "and use desklamp'). FORBIDDEN: meta-cognition or slogans ('maintain "
        "a mental count', 'think carefully', 'stay organized') — the student "
        "cannot execute them. Each patch changes behavior on exactly the "
        "failing tasks.")









    eff_trajs = (brief or {}).get("_teacher_trajs") or teacher_trajectories
    traj_pairs_block = ""
    n_traj_pairs = 0
    n_traj_base = 0
    if getattr(cfg, "teacher_trajectory_mining", False) and eff_trajs:
        traj_pairs_block, n_traj_pairs, n_traj_base = _trajectory_pairs_block(
            brief, eff_trajs, pred_dir, cfg)
    if routing_card_only:
        output_instr = (
            "Only the ROUTE CARD / signature is being revised (the body stays "
            "byte-identical). Return strict JSON {\"route_card\": \"...\", "
            "\"signature_keywords\": [...], \"change_summary\": [...]} that "
            "makes the router pick this expert for its own family's task "
            "goals without stealing other families.")
    elif fam_section:
        cite_rule = (
            "Return the diagnosis citations as a top-level JSON field "
            "\"targets\": [\"<family>-<n>\", ...] — do NOT write "
            "'[targets: ...]' markers inside the section text."
            if getattr(cfg, "detox_skill_text", False) else
            f"cite each diagnosis it treats, e.g. [targets: {fam_section}-1].")


        from .bench import is_qa as _is_qa_fi
        _qa_base_note = ""
        if _is_qa_fi() and getattr(cfg, "qa_section_inject", False):
            _qa_base_note = (
                " If (and ONLY if) the current shared manual below contains "
                "no general answer workflow yet, additionally return a "
                "top-level \"shared_base\" field: the general workflow "
                "(read question → name the expected answer type → locate "
                "the evidence sentence where the question's keywords "
                "co-occur → copy the SHORTEST canonical span → wrap it in "
                "<answer> tags). Omit \"shared_base\" when a workflow "
                "already exists.")
        output_instr = (
            f"Write ONLY the content of the '{fam_section}' family section "
            "for the shared manual. Return strict JSON "
            "{\"family_section_content\": \"...\", \"change_summary\": [...]}. "
            "The section must be self-contained (mechanics + recipe + traps "
            f"for this family) and {cite_rule}."
            + _qa_base_note)
    elif shared_section:
        output_instr = (
            f"Write ONLY the '{shared_section}' chapter of the shared manual "
            "— a quick-reference table of ERROR SIGNAL → CORRECTIVE ACTION. "
            "Every line MUST be a bullet of the exact mechanical form: "
            "`- <the env signal or situation> → `<the exact action to take>`' "
            "(one optional short clause after the action is allowed). Ground "
            "every line in the VIOLATION CENSUS and the Violation scenes "
            "above — each line treats a violation the student ACTUALLY "
            "committed this epoch (take/examine/go-to answering Nothing "
            "happens, retaking delivered objects, dead loops). Do NOT "
            "rewrite or repeat the rest of the manual. FORBIDDEN: prose "
            "paragraphs, slogans, meta-cognition ('be careful', 'stay "
            "organized'). Stay under 1500 characters — the student reads "
            "this table under pressure. Return strict JSON "
            "{\"section_body\": \"...\", \"change_summary\": [...]}.")
    elif has_diag:
        genre_note = ("Follow the REQUIRED SECTIONS block below — the "
                      "diagnosis classes decide which sections this draft "
                      "must contain. Body content stays free-form; only the "
                      "section slots are prescribed."
                      if getattr(cfg, "genre_template", True) else "")
        if getattr(cfg, "target_annotation", True) \
                and getattr(cfg, "detox_skill_text", False):
            target_note = (
                ("Cite the target diagnosis via each patch's \"targets\" "
                 "JSON field (a list like [\"cool-1\"]) — NEVER as "
                 "'[targets: ...]' text inside the rule.")
                if patch_mode else
                ("Cite the diagnoses this draft treats via the top-level "
                 "\"targets\" JSON field (a list like [\"cool-1\", "
                 "\"cool-2\"]) — NEVER as '[targets: ...]' text inside "
                 "the body."))
        else:
            target_note = ("Cite the target diagnosis inline in every new/changed "
                           "rule, e.g. '[targets: cool-1]'."
                           if getattr(cfg, "target_annotation", True) else "")
        output_instr = (
            (f"Produce at most {budget} small PATCHES against the current "
             f"content (op=replace|add_after|add_before|delete, each with an "
             f"`anchor` substring copied VERBATIM from the current content). "
             f"Each patch fixes ONE diagnosis from the diagnosis table. "
             f"{atomic_note} "
             f"{target_note} Also return route_card + signature_keywords + "
             f"change_summary.")
            if patch_mode else
            ("This is a brand-new expert (no current content). Produce a "
             "LEAN routed recipe from the diagnosis table + task goals + the "
             f"family's causal {_env_word()} action. "
             "Materials whitelist: task definitions, admissible actions, the "
             f"student's own trajectories — nothing else. {target_note} "
             "Return full new_content body, route_card, signature_keywords, "
             "change_summary.")) + (" " + genre_note if genre_note else "")


        if getattr(cfg, "teacher_trajectory_mining", False) and traj_pairs_block:
            output_instr += (
                "\n\nIMPORTANT — SUCCESS TRAJECTORY EVIDENCE: The Failure-Success "
                "Trajectory Pairs block above shows you EXACTLY what correct behavior "
                "looks like on the SAME tasks where the student failed. Use these as "
                "GROUND TRUTH for your patch content: extract the exact command "
                "formats, the correct action sequences, the precise object references. "
                "Do NOT invent rules from imagination — derive them from the "
                "success trajectories. The GENRE of your patch is still decided by "
                "the Diagnosis table (REQUIRED SECTIONS); the CONTENT comes from "
                "the success trajectories."
            )
    else:
        output_instr = (
            f"Produce at most {budget} small PATCHES against the current content "
            f"(op=replace|add_after|add_before|delete, each with an `anchor` substring "
            f"copied VERBATIM from the current content). Do NOT rewrite the whole body — "
            f"each patch is one targeted edit (add a crisp rule, replace a fuzzy line, "
            f"delete a wrong one). Incremental edits keep the blast radius small so the "
            f"gate can accept them. {atomic_note} Also return route_card + "
            f"signature_keywords + change_summary."
            if patch_mode else
            "This is a brand-new expert (no current content). Produce a full "
            "new_content body (FAT-shared manual OR LEAN routed recipe per the "
            "STRUCTURE RULES), route_card, signature_keywords, change_summary."
        )




    rr_reasons = ""
    if getattr(cfg, "v10_teacher_signal", False) and getattr(
            cfg, "v10_feedback_response_required", True):
        rr_reasons = _v10_rejection_reasons(brief, memory)
    if rr_reasons:
        output_instr += (
            "\n\nREQUIRED FIELD — \"rejection_response\": your JSON MUST "
            "include a top-level \"rejection_response\" string (≤3 "
            "sentences) that answers EACH rejection below: quote its reason "
            "and state what is MECHANICALLY different about THIS draft "
            "(which rule changed and why it now survives). A generic "
            "'I improved the rules' is bounced.\n"
            "## Previous rejections you MUST respond to\n" + rr_reasons)
    if getattr(cfg, "v10_teacher_signal", False) and getattr(
            cfg, "v10_change_summary_required", True):
        output_instr += (
            "\n\nREQUIRED FIELD — \"change_summary\": ≤3 entries, each "
            "naming ONE rule-level change (which rule was added/changed/"
            "deleted, and for which situation it fires). 'Improved the "
            "wording' or 'made it clearer' is bounced — if no RULE changes, "
            "there is nothing to measure.")
    diag_block = _diagnosis_block(brief, cfg) if getattr(cfg, "diagnosis_briefs", True) else ""
    v5_block = _v5_measure_block(brief)
    user = (f"## Channel\n{chan_block}\n\n"
            + (f"## Diagnoses (v4 — the evidence this draft must treat)\n{diag_block}\n\n"
               if diag_block else "")
            + (f"## Failure-Success Trajectory Pairs (P36 — ground truth evidence)\n"
               f"{traj_pairs_block}\n\n" if traj_pairs_block else "")
            + (f"## Measurement evidence (v5 — measure-then-write)\n{v5_block}\n\n"
               if v5_block else "")
            + f"## Aggregated Brief (cross-task commonality — write from THIS, not a flat list)\n"
            f"{_brief_block(brief)}\n\n"
            f"## Source Lessons ({len(lessons)}) — per-task evidence grounding\n"
            f"{_lesson_block(lessons, pred_dir, cfg)}\n\n"
            + (f"## Same-Channel Counterexamples\n{ce}\n\n" if ce else "")
            + (f"## Cross-Epoch Memory (what was tried before)\n{mem_block}\n\n" if mem_block else "")
            + f"## Environment Spec\n{_env_spec()}\n\n"
            + f"## Output Instruction\n{output_instr}")



    if str(variant or "").strip():
        user += (f"\n\n## This Draft's Unique Angle (v6.1 Best-of-N — "
                 f"draft {idx + 1}/{total})\n{str(variant).strip()}")





    empty_max = (int(getattr(cfg, "teach_empty_retry_max", 2) or 0)
                 if getattr(cfg, "teach_empty_retry", True) else 0)
    data = None
    req_note = ""
    req_tokens = cfg.teach_max_tokens
    for etry in range(empty_max + 1):
        try:
            resp, _ = _chat_optimizer_resilient(system=system, user=user + req_note,
                                 max_completion_tokens=req_tokens,
                                 retries=3, stage="teach")
            data = extract_json(resp)
        except Exception as e:  # noqa: BLE001
            return {"kind": kind, "id": channel_id, "error": str(e)}
        if data:
            break
        if etry < empty_max:
            req_note = ("\n\nIMPORTANT: your previous reply was EMPTY or "
                        "unparseable. Output ONLY the requested JSON object — "
                        "no prose before or after it.")
            req_tokens = int(cfg.teach_max_tokens * 1.5)
            print(f"    [teach] {kind} {channel_id or 'new'}: empty/unparseable "
                  f"reply — empty-retry {etry + 1}/{empty_max}", flush=True)
    if not data:
        return {"kind": kind, "id": channel_id, "error": "empty response",
                "external_empty": bool(empty_max > 0)}






    _cs_required = bool(getattr(cfg, "v10_teacher_signal", False)
                        and getattr(cfg, "v10_change_summary_required", True))
    _rr_bad = bool(rr_reasons) and not _rejection_response_ok(
        str((data or {}).get("rejection_response") or "").strip(), rr_reasons)
    _cs_bad = _cs_required and not _change_summary_ok(
        (data or {}).get("change_summary"))
    if _rr_bad or _cs_bad:
        _need = []
        if _rr_bad:
            _need.append("\"rejection_response\": quote each listed rejection "
                         "reason and state the concrete rule-level difference "
                         "of this draft")
        if _cs_bad:
            _need.append("\"change_summary\": ≤3 entries, each naming ONE "
                         "rule-level change (which rule added/changed/deleted, "
                         "for which situation) — 'improved the wording' is "
                         "not acceptable")
        print(f"    [teach][v10] {kind} {channel_id or 'new'}: missing/"
              f"vacuous self-report ({'; '.join(_need)}) — one targeted "
              f"re-ask", flush=True)
        try:
            resp, _ = _chat_optimizer_resilient(
                system=system,
                user=user + "\n\nIMPORTANT: your previous reply's self-report "
                     "fields were missing or vacuous. Fix BOTH if listed: "
                     + "; ".join(_need) +
                     ". Resubmit the FULL JSON with those fields filled in.",
                max_completion_tokens=req_tokens,
                retries=3, stage="teach_selfreport_retry")
            data2 = extract_json(resp)
        except Exception:  # noqa: BLE001
            data2 = None
        _ok2 = bool(data2)
        if _ok2 and _rr_bad:
            _ok2 = _rejection_response_ok(
                str(data2.get("rejection_response") or "").strip(), rr_reasons)
        if _ok2 and _cs_bad:
            _ok2 = _change_summary_ok(data2.get("change_summary"))
        if data2 and _ok2:
            data = data2
        else:





            if _rr_bad and getattr(cfg, "v11_coverage_first", False) \
                    and getattr(cfg, "v11_selfreport_refuse", True):
                print(f"    [teach][v11] {kind} {channel_id or 'new'}: "
                      f"self-report still vacuous after the re-ask — "
                      f"candidate REFUSED", flush=True)
                if memory is not None and hasattr(memory,
                                                  "record_generation_refusal"):
                    memory.record_generation_refusal(
                        channel=(f"routed:{channel_id}" if kind == "routed"
                                 else f"{kind}:{channel_id or 'new'}"),
                        reason="vacuous_selfreport",
                        detail="rejection_response still vacuous after re-ask",
                        epoch=(brief or {}).get("epoch"))
                return {"kind": kind, "id": channel_id,
                        "error": "vacuous_selfreport: rejection_response "
                                 "still vacuous after re-ask"}
            print(f"    [teach][v10][warn] {kind} {channel_id or 'new'}: "
                  f"self-report still vacuous after the re-ask — proceeding "
                  f"(logged, not refused)", flush=True)




    body_attempts = 1 + (1 if empty_max > 0 else 0)
    content = None
    n_applied = n_total = 0
    targets_meta: list = []
    missing_targets = False
    for _btry in range(body_attempts):
        if _btry > 0:
            print(f"    [teach] {kind} {channel_id or 'new'}: reply parsed but "
                  f"had no usable body — body-retry with a targeted note",
                  flush=True)
            try:
                resp, _ = _chat_optimizer_resilient(
                    system=system,
                    user=user + "\n\nIMPORTANT: your previous reply parsed but "
                         "contained NO usable 'patches' or 'new_content'. Output "
                         "ONLY the JSON object, with a complete new_content field.",
                    max_completion_tokens=int(cfg.teach_max_tokens * 1.5),
                    retries=3, stage="teach_body_retry")
                data = extract_json(resp)
            except Exception as e:  # noqa: BLE001
                return {"kind": kind, "id": channel_id, "error": str(e)}
            if not data:
                return {"kind": kind, "id": channel_id, "error": "empty body",
                        "external_empty": bool(empty_max > 0),
                        "n_applied": 0, "n_total": 0}


        if routing_card_only:
            new_sig = [str(x).lower() for x in data.get("signature_keywords", [])]
            return {
                "kind": kind, "id": channel_id,
                "content": current,
                "route_card": str(data.get("route_card", current_card)).strip() or current_card,
                "signature_keywords": new_sig or current_sig,
                "change_summary": data.get("change_summary", []),
                "source_lessons": lessons,
                "brief_summary": (brief or {}).get("commonality_summary", ""),
                "patch_mode": False, "n_applied": 0, "n_total": 0,
                "cap": "uncapped", "repair": False,
                "family": (brief or {}).get("family", ""),
                "routing_card_only": True,
                "variant_idx": idx, "n_variants": total,
            }



        patches = data.get("patches") or []
        content = None
        n_applied = n_total = 0


        detox = bool(getattr(cfg, "detox_skill_text", False))


        missing_targets = False
        targets_meta = []
        if patch_mode and patches and has_diag \
                and getattr(cfg, "target_annotation", True):
            for p in patches:
                if not isinstance(p, dict) or str(p.get("op") or "") == "delete":
                    continue
                if detox:
                    tg = p.get("targets")
                    tgl = ([str(x) for x in tg if str(x).strip()]
                           if isinstance(tg, (list, tuple))
                           else ([str(tg).strip()] if str(tg or "").strip() else []))
                    if tgl:
                        targets_meta.extend(tgl)
                    else:
                        missing_targets = True
                        break
                elif "[targets:" not in str(p.get("content") or "").lower():
                    missing_targets = True
                    break
        if patch_mode and patches:
            patches = [p for p in patches if isinstance(p, dict)][:budget]
            content, n_applied, n_total = apply_patches(
                current, patches, dedup=getattr(cfg, "dedup_patches", True))
            if not content.strip() or n_applied == 0:
                content = None
        if content is None:
            nc = str(data.get("new_content", "")).strip()
            if nc:
                content = nc + "\n"


        if fam_section and kind == "shared":
            sec = str(data.get("family_section_content") or "").strip()
            if not sec and content:
                sec = content.strip()
            if not sec:
                return {"kind": kind, "id": channel_id,
                        "error": "empty family_section_content"}





            from .bench import is_qa as _is_qa_fs
            _compose_base = current
            if _is_qa_fs() and getattr(cfg, "qa_section_inject", False):
                _compose_base = library.shared.content or ""




                sec = re.sub(r"<!--\s*(?:END_)?FAMILY_SECTION[^>]*-->",
                             "", sec).strip()
                if not sec:
                    return {"kind": kind, "id": channel_id,
                            "error": "empty family_section_content after "
                                     "marker strip"}
            content = replace_family_section(_compose_base, fam_section, sec)







            from .bench import is_qa as _is_qa_fs
            if _is_qa_fs() and getattr(cfg, "qa_section_inject", False):
                base_new = str(data.get("shared_base") or "").strip()
                has_base = bool(re.search(r"(?i)(answer|extract|span)",
                                          current or ""))
                if base_new and not has_base:
                    content = base_new + "\n\n" + content





        if shared_section and kind == "shared":
            sec = str(data.get("section_body") or "").strip()
            if not sec and content:
                sec = content.strip()
            if not sec:
                return {"kind": kind, "id": channel_id,
                        "error": "empty section_body"}
            sec_lint = _section_body_lint(sec)
            if sec_lint:
                print(f"    [section-lint][v15] shared: REFUSED — {sec_lint}",
                      flush=True)
                return {"kind": kind, "id": channel_id,
                        "error": f"section_lint: {sec_lint}"}
            sec = _section_truncate(sec)
            content = replace_family_section(current, shared_section, sec)
        if (content or "").strip():
            break
        if _btry + 1 >= body_attempts:
            return {"kind": kind, "id": channel_id, "error": "empty body",
                    "external_empty": bool(empty_max > 0),
                    "n_applied": n_applied, "n_total": n_total}



    if has_diag and not patch_mode and not shared_section \
            and getattr(cfg, "target_annotation", True):
        if detox:
            tg = data.get("targets")
            tgl = ([str(x) for x in tg if str(x).strip()]
                   if isinstance(tg, (list, tuple))
                   else ([str(tg).strip()] if str(tg or "").strip() else []))
            if tgl:
                targets_meta.extend(tgl)
            else:
                missing_targets = True
        elif "[targets:" not in content.lower():
            missing_targets = True






    if detox and has_diag and has_format_markers(content):
        leaked = _TARGETS_MARKER_RE.findall(content or "")
        for mk in leaked:
            inner = mk[len("[targets:"):-1].strip()
            for tok in re.split(r"[,;]\s*", inner):
                tok = tok.strip()
                if tok and tok not in targets_meta:
                    targets_meta.append(tok)
        content, _nstrip = detox_skill_body(content)
        if missing_targets and targets_meta:
            missing_targets = False
        print(f"    [detox] {kind} {channel_id or 'new'}: recovered "
              f"{len(leaked)} inline citation(s) into metadata + stripped "
              f"markers (teacher regression)", flush=True)
    if missing_targets:
        print(f"    [v4 targets] {kind} {channel_id or 'new'}: rules without "
              f"diagnosis citation — bouncing back to the teacher", flush=True)





    if patch_mode and kind in ("shared", "routed"):
        from .library import enforce_protected_block
        content, restored = enforce_protected_block(current, content, kind)
        if restored:
            print(f"    [protect] {kind} {channel_id or ''}: protected block "
                  f"restored byte-identically (candidate had modified/dropped it)",
                  flush=True)




    shrink_ratio = getattr(cfg, "routed_shrink_guard_ratio", 0.6)
    if (kind == "routed" and patch_mode and shrink_ratio > 0
            and len(current) > 0 and len(content) < len(current) * shrink_ratio):
        print(f"    [shrink-guard] routed {channel_id}: {len(current)} → "
              f"{len(content)} chars (< {shrink_ratio:.0%} of current) — candidate "
              f"REFUSED, keeping current body", flush=True)
        return {"kind": kind, "id": channel_id,
                "error": (f"shrink_guard: {len(current)}→{len(content)} chars "
                          f"(< {shrink_ratio:.0%}) — amputation refused"),
                "n_applied": n_applied, "n_total": n_total}


    cap = (getattr(cfg, "shared_max_chars", 0) if kind == "shared"
           else getattr(cfg, "routed_max_chars", 0))
    content, cap_how = enforce_body_cap(content, cap, kind=kind, cfg=cfg)




    if getattr(cfg, "anti_prime_lint", False) and kind in ("routed", "new"):
        primed, preason = lint_body(content, str(data.get("route_card", "")),
                                    "routed", cfg)
        if primed:
            print(f"    [anti-prime] {kind} {channel_id or 'new'}: REFUSED — "
                  f"{preason}", flush=True)
            return {"kind": kind, "id": channel_id,
                    "error": f"anti_prime_lint: {preason}",
                    "n_applied": n_applied, "n_total": n_total}



    if getattr(cfg, "hardcode_lint", False) and kind in ("routed", "new"):
        hc_hit, hc_reason = hardcode_lint(content)
        if hc_hit:
            print(f"    [hardcode] {kind} {channel_id or 'new'}: REFUSED — "
                  f"{hc_reason}", flush=True)
            return {"kind": kind, "id": channel_id,
                    "error": f"hardcode_lint: {hc_reason}",
                    "n_applied": n_applied, "n_total": n_total}




    from .bench import is_qa as _is_qa_lint
    if _is_qa_lint() and getattr(cfg, "qa_hardcode_lint", False):



        _v2 = getattr(cfg, "qa_hardcode_lint_v2", False)
        qa_hit, qa_reason = (qa_hardcode_lint_v2(content, cfg) if _v2
                             else qa_hardcode_lint(content, cfg))
        if qa_hit:
            print(f"    [qa_hardcode] {kind} {channel_id or 'new'}: REFUSED — "
                  f"{qa_reason}", flush=True)
            return {"kind": kind, "id": channel_id,
                    "error": f"qa_hardcode_lint: {qa_reason}",
                    "n_applied": n_applied, "n_total": n_total}






    nav_hit0, nav_reason0 = (nav_number_lint(content)
                             if getattr(cfg, "nav_number_lint", False)
                             else (False, ""))











    family = ""






    guard_applies = (getattr(cfg, "anti_repeat_guard", False)
                     and (not patch_mode or bool((brief or {}).get("full_rewrite"))))
    rejected_bodies = (_load_rejected_bodies(brief)
                       if guard_applies else [])
    anti_repeat_thr = float(getattr(cfg, "anti_repeat_ngram", 0.6) or 0)
    need_loop = (getattr(cfg, "mechanic_lint", False)
                 or getattr(cfg, "evidence_review", False)
                 or missing_targets
                 or bool(nav_hit0)
                 or (rejected_bodies and anti_repeat_thr > 0))







    need_loop = need_loop and not shared_section
    if need_loop:
        family = _detect_family(kind, channel_id, brief, library, cfg)
        retry_max = int(getattr(cfg, "teach_retry_max", 2) or 0)
        mech_ok, ev_ok = True, True
        last_issues: list[str] = []
        for attempt in range(retry_max + 1):
            issues: list[str] = []
            if has_diag and getattr(cfg, "target_annotation", True):
                if detox:
                    if not targets_meta:
                        issues.append(
                            "target annotation missing: every new/changed "
                            "rule must cite the diagnosis it treats via the "
                            "\"targets\" JSON field (a list like "
                            "[\"cool-1\"] — family-diagnosis numbers from "
                            "the diagnosis table). Do NOT write '[targets: "
                            "...]' markers inside the body text.")
                elif "[targets:" not in (content or "").lower():
                    issues.append("target annotation missing: every new/changed "
                                  "rule must cite the diagnosis it treats, e.g. "
                                  "'[targets: cool-1]' (family-diagnosis number "
                                  "from the diagnosis table)")
            if rejected_bodies and anti_repeat_thr > 0:
                ov = _repeat_overlap(content, rejected_bodies, anti_repeat_thr)
                if ov is not None:
                    issues.append(
                        f"anti-repetition guard: overlap {ov} ≥ "
                        f"{anti_repeat_thr} with a recently REJECTED draft "
                        "for this channel — take a materially different "
                        "angle (different rules, different structure)")
            if getattr(cfg, "mechanic_lint", False):
                mech_ok, mreason = mechanic_lint(content, family)
                if not mech_ok:
                    issues.append(mreason)
            if getattr(cfg, "nav_number_lint", False):
                nv_hit, nv_reason = nav_number_lint(content)
                if nv_hit:
                    issues.append(nv_reason)
            if getattr(cfg, "evidence_review", False) and not issues:
                ev_ok, etxt = evidence_review(content, brief, family, cfg,
                                              kind=kind)
                if not ev_ok:
                    issues.append(f"evidence review failed: {etxt}")
            last_issues = issues
            if not issues:
                break
            if attempt >= retry_max:
                break
            print(f"    [P34 check] {kind} {channel_id or 'new'}: attempt "
                  f"{attempt + 1} failed — {issues} → re-teach with feedback",
                  flush=True)
            fixed, tg_fixed = _reteach_body(kind, channel_id, current, content,
                                            issues, cfg, want_targets=detox)
            if not fixed:
                break
            if detox and tg_fixed:
                _tgl = ([str(x) for x in tg_fixed if str(x).strip()]
                        if isinstance(tg_fixed, (list, tuple))
                        else ([str(tg_fixed).strip()]
                              if str(tg_fixed or "").strip() else []))
                if _tgl:
                    targets_meta = _tgl
            if patch_mode and kind in ("shared", "routed"):
                from .library import enforce_protected_block
                fixed, _r = enforce_protected_block(current, fixed, kind)
            content, cap_how = enforce_body_cap(fixed, cap, kind=kind, cfg=cfg)
            if getattr(cfg, "anti_prime_lint", False) and kind in ("routed", "new"):
                primed, preason = lint_body(content, str(data.get("route_card", "")),
                                            "routed", cfg)
                if primed:
                    print(f"    [P34 check] repaired body hit anti-prime — "
                          f"candidate REFUSED ({preason})", flush=True)
                    return {"kind": kind, "id": channel_id,
                            "error": f"anti_prime_lint(repair): {preason}",
                            "n_applied": n_applied, "n_total": n_total}
            if getattr(cfg, "hardcode_lint", False) and kind in ("routed", "new"):
                hc_hit, hc_reason = hardcode_lint(content)
                if hc_hit:
                    print(f"    [P34 check] repaired body hit hardcode lint — "
                          f"candidate REFUSED ({hc_reason})", flush=True)
                    return {"kind": kind, "id": channel_id,
                            "error": f"hardcode_lint(repair): {hc_reason}",
                            "n_applied": n_applied, "n_total": n_total}




        if has_diag and getattr(cfg, "target_annotation", True):
            if (detox and not targets_meta) or \
                    (not detox and "[targets:" not in (content or "").lower()):
                cite_desc = ("targets metadata" if detox else "[targets:] citation")
                print(f"    [v4 targets] {kind} {channel_id or 'new'}: still no "
                      f"{cite_desc} after {retry_max} retries — "
                      f"candidate REFUSED", flush=True)
                return {"kind": kind, "id": channel_id,
                        "error": "target_annotation: no diagnosis citation after "
                                 "retries",
                        "n_applied": n_applied, "n_total": n_total}
        if not mech_ok:
            skel = _MECHANIC_SKELETONS.get(_norm_family_str(family), "")
            if skel:
                content = (content or "") + "\n" + skel
                print(f"    [P34 check] {kind} {channel_id or 'new'}: mechanic "
                      f"gap survived {retry_max} retries — injected the minimal "
                      f"correct recipe skeleton for {family}", flush=True)
            else:
                print(f"    [P34 check] mechanic gap for {family} — no skeleton "
                      f"available, keeping body as-is", flush=True)


        if getattr(cfg, "nav_number_lint", False):
            nv_hit, nv_reason = nav_number_lint(content)
            if nv_hit:
                print(f"    [nav-lint] {kind} {channel_id or 'new'}: bare "
                      f"navigation survived {retry_max} retries — REFUSED "
                      f"({nv_reason})", flush=True)
                return {"kind": kind, "id": channel_id,
                        "error": f"nav_number_lint: {nv_reason}",
                        "n_applied": n_applied, "n_total": n_total}


        if rejected_bodies and anti_repeat_thr > 0:
            ov = _repeat_overlap(content, rejected_bodies, anti_repeat_thr)
            if ov is not None:
                print(f"    [v4 anti-repeat] {kind} {channel_id or 'new'}: "
                      f"overlap {ov} with a rejected draft survived "
                      f"{retry_max} retries — candidate REFUSED", flush=True)
                return {"kind": kind, "id": channel_id,
                        "error": f"anti_repeat_guard: overlap {ov} with a "
                                 f"recently rejected draft",
                        "n_applied": n_applied, "n_total": n_total}
        if not ev_ok and last_issues:






            print(f"    [P34 check] {kind} {channel_id or 'new'}: evidence "
                  f"review still flagging after {retry_max} retries — KEEPING "
                  f"candidate, the measured gate decides (issues={last_issues})",
                  flush=True)





    if getattr(cfg, "v10_teacher_signal", False) and getattr(
            cfg, "v10_behavioral_dedup", True) and kind in ("shared", "routed") \
            and current.strip():
        _card_same = (kind != "routed"
                      or str(data.get("route_card", "")).strip() == current_card)
        _equiv = _card_same and _behaviorally_equivalent(content, current)
        if not _equiv and _card_same:



            st = rule_diff_stats(content, current)
            _small = (st["added"] + st["removed"]
                      <= max(2, int(0.3 * max(1, max(st["n_a"], st["n_b"])))))






            if getattr(cfg, "v11_coverage_first", False) and getattr(
                    cfg, "v11_dedup_judge_fix", True):
                _send = st["cov_a"] >= 0.7 and st["cov_b"] >= 0.7
                print(f"    [v10 dedup] {kind} {channel_id or 'new'}: "
                      f"checked added={st['added']} removed={st['removed']} "
                      f"cov_a={st['cov_a']} cov_b={st['cov_b']} → "
                      f"{'LLM judge' if _send else 'clearly different, kept'}",
                      flush=True)
            else:
                _send = _small
            if _send:
                jd = _llm_rule_equivalent(content, current, cfg)
                if jd is True:
                    _equiv = True
                    print(f"    [v10 dedup] {kind} {channel_id or 'new'}: "
                          f"LLM judge calls the rule diff a "
                          f"paraphrase (added={st['added']} removed="
                          f"{st['removed']} cov_a={st['cov_a']} "
                          f"cov_b={st['cov_b']})", flush=True)
        if _equiv:
            print(f"    [v10 dedup] {kind} {channel_id or 'new'}: rule-set "
                  f"identical to the incumbent (paraphrase) — one re-teach",
                  flush=True)
            fixed, _tg = _reteach_body(
                kind, channel_id, current, content,
                ["Your draft adds NO new rule and removes NO rule — it is a "
                 "paraphrase of the incumbent and would tie every measurement. "
                 "Make at least one RULE-LEVEL change the diagnoses call for: "
                 "add a missing step-level rule, rewrite a wrong mechanism, or "
                 "delete a rule the evidence marks harmful."],
                cfg, want_targets=False)
            if fixed and not _behaviorally_equivalent(fixed, current):
                content = fixed
                content, cap_how = enforce_body_cap(content, cap, kind=kind,
                                                    cfg=cfg)
                print(f"    [v10 dedup] {kind} {channel_id or 'new'}: re-teach "
                      f"produced a rule-level change — proceeding", flush=True)
            else:
                print(f"    [v10 dedup] {kind} {channel_id or 'new'}: still "
                      f"behaviorally equivalent after re-teach — candidate "
                      f"DROPPED (no rollout burned)", flush=True)
                return {"kind": kind, "id": channel_id,
                        "error": "behavioral_noop: rule-set identical to "
                                 "incumbent",
                        "n_applied": n_applied, "n_total": n_total}




    if getattr(cfg, "v10_teacher_signal", False) and getattr(
            cfg, "v10_anchor_leak_lint", True):
        leak = _anchor_leak_check(content,
                                  (brief or {}).get("_anchor_combos") or [])
        if leak:
            print(f"    [anchor-leak][v10] {kind} {channel_id or 'new'}: "
                  f"REFUSED — {leak}", flush=True)
            if memory is not None and hasattr(memory,
                                              "record_generation_refusal"):
                memory.record_generation_refusal(
                    channel=(f"routed:{channel_id}" if kind == "routed"
                             else f"{kind}:{channel_id or 'new'}"),
                    reason="anchor_leak_lint", detail=leak[:200],
                    epoch=(brief or {}).get("epoch"))
            return {"kind": kind, "id": channel_id,
                    "error": f"anchor_leak_lint: {leak}",
                    "n_applied": n_applied, "n_total": n_total}




    if getattr(cfg, "v11_coverage_first", False) and getattr(
            cfg, "v11_scene_lint", True):
        _sc = _scene_lint(content, (brief or {}).get("_scene_blacklist"))
        if _sc:
            print(f"    [scene-lint][v11] {kind} {channel_id or 'new'}: "
                  f"REFUSED — {_sc}", flush=True)
            if memory is not None and hasattr(memory,
                                              "record_generation_refusal"):
                memory.record_generation_refusal(
                    channel=(f"routed:{channel_id}" if kind == "routed"
                             else f"{kind}:{channel_id or 'new'}"),
                    reason="scene_lint", detail=_sc[:200],
                    epoch=(brief or {}).get("epoch"))
            return {"kind": kind, "id": channel_id,
                    "error": f"scene_lint: {_sc}",
                    "n_applied": n_applied, "n_total": n_total}



    if getattr(cfg, "v14_poison_lint", False):
        _pl = _v14_poison_lint(content)
        if _pl:
            print(f"    [poison-lint][v14] {kind} {channel_id or 'new'}: "
                  f"REFUSED — {_pl}", flush=True)
            if memory is not None and hasattr(memory,
                                              "record_generation_refusal"):
                memory.record_generation_refusal(
                    channel=(f"routed:{channel_id}" if kind == "routed"
                             else f"{kind}:{channel_id or 'new'}"),
                    reason="poison_lint", detail=_pl[:200],
                    epoch=(brief or {}).get("epoch"))
            return {"kind": kind, "id": channel_id,
                    "error": f"poison_lint: {_pl}",
                    "n_applied": n_applied, "n_total": n_total}







    hard_ratio = float(getattr(cfg, "routed_hard_cap_ratio", 0) or 0)
    if kind in ("routed", "new") and hard_ratio > 0 and cap > 0 \
            and len(content) > cap * hard_ratio:




        if getattr(cfg, "v10_teacher_signal", False) and getattr(
                cfg, "v10_cap_compress", True):
            if not family:
                family = _detect_family(kind, channel_id, brief, library, cfg)
            salvaged, s_how, s_err = _v10_cap_salvage(
                content, int(cap * hard_ratio), kind=kind, cfg=cfg,
                family=family)
            if salvaged is not None:
                print(f"    [hard-cap][v10] {kind} {channel_id or 'new'}: "
                      f"{len(content)} → {len(salvaged)} chars "
                      f"({s_how}) — draft SALVAGED", flush=True)
                content = salvaged
                cap_how = f"v10_{s_how}"
            else:
                print(f"    [hard-cap][v10] {kind} {channel_id or 'new'}: "
                      f"salvage failed lint ({s_err}) — REFUSED + recorded",
                      flush=True)
                if memory is not None and hasattr(
                        memory, "record_generation_refusal"):
                    memory.record_generation_refusal(
                        channel=(f"routed:{channel_id}" if kind == "routed"
                                 else f"{kind}:{channel_id or 'new'}"),
                        reason="cap_salvage_lint",
                        detail=str(s_err)[:200],
                        epoch=(brief or {}).get("epoch"))
                return {"kind": kind, "id": channel_id,
                        "error": f"cap_salvage_lint: {s_err}",
                        "n_applied": n_applied, "n_total": n_total}
        else:
            print(f"    [hard-cap] {kind} {channel_id or 'new'}: {len(content)} chars "
                  f"> {cap}×{hard_ratio:.1f}={int(cap * hard_ratio)} — candidate "
                  f"REFUSED (bloat), keeping current body", flush=True)
            return {"kind": kind, "id": channel_id,
                    "error": (f"hard_cap: {len(content)}>{int(cap * hard_ratio)} chars "
                              f"(>{hard_ratio:.1f}×cap) — bloat refused"),
                    "n_applied": n_applied, "n_total": n_total}






    if getattr(cfg, "v6_sweep", False) and kind in ("shared", "routed") \
            and current.strip() and content == current:
        card_changed = (kind == "routed"
                        and str(data.get("route_card", "")).strip()
                        != current_card)
        if not card_changed:
            print(f"    [no-op] {kind} {channel_id or ''}: draft "
                  f"byte-identical to the incumbent — REFUSED (nothing to "
                  f"measure)", flush=True)
            return {"kind": kind, "id": channel_id,
                    "error": "no_op_draft: byte-identical to incumbent",
                    "n_applied": n_applied, "n_total": n_total}








    if getattr(cfg, "v14_nearghost_guard", False) \
            and kind in ("shared", "routed") and current.strip() \
            and content != current:
        card_changed = (kind == "routed"
                        and str(data.get("route_card", "")).strip()
                        != current_card)
        if not card_changed:
            import difflib





            if shared_section and kind == "shared" and _section_only_diff_ok(
                    current, content, shared_section):
                pass
            else:
                sim = difflib.SequenceMatcher(None, current.split(),
                                              content.split()).ratio()
                if 1.0 - sim < 0.05:
                    print(f"    [near-ghost][v14] {kind} {channel_id or ''}: "
                          f"token diff {100 * (1.0 - sim):.1f}% < 5% vs "
                          f"incumbent — REFUSED (nothing new to measure)",
                          flush=True)
                    return {"kind": kind, "id": channel_id,
                            "error": (f"near_ghost: token diff "
                                      f"{100 * (1.0 - sim):.1f}% < 5%"),
                            "n_applied": n_applied, "n_total": n_total}





    detox_info = {"stripped": 0}
    if detox:
        markers_found = (_TARGETS_MARKER_RE.findall(content or "")
                         + _TARGET_TAG_RE.findall(content or ""))
        content, n_stripped = detox_skill_body(content)
        if n_stripped:
            detox_info = {"stripped": n_stripped,
                          "markers": markers_found[:20]}
            print(f"    [detox] {kind} {channel_id or 'new'}: stripped "
                  f"{n_stripped} internal marker(s) at commit time",
                  flush=True)
    return {
        "kind": kind, "id": channel_id,
        "content": content,
        "route_card": str(data.get("route_card", "")).strip(),
        "signature_keywords": [str(x).lower() for x in data.get("signature_keywords", [])],
        "change_summary": data.get("change_summary", []),
        "rejection_response": str(data.get("rejection_response", ""))[:400],
        "source_lessons": lessons,
        "brief_summary": (brief or {}).get("commonality_summary", ""),
        "patch_mode": patch_mode, "n_applied": n_applied, "n_total": n_total,
        "cap": cap_how,


        "repair": bool((brief or {}).get("repair", False)),
        "family": family or str((brief or {}).get("family") or ""),

        "family_section": fam_section,

        "shared_section": shared_section,
        "birth": bool((brief or {}).get("birth", False)),
        "full_rewrite": bool((brief or {}).get("full_rewrite", False)),
        "target_diagnoses": [{"task_id": d.get("task_id"), "class": d.get("class")}
                             for d in (brief or {}).get("diagnoses", []) or []],
        "wip_based": bool((brief or {}).get("wip_content")),

        "variant_idx": idx, "n_variants": total,

        "detox": detox_info, "targets": targets_meta,

        "traj_pairs": n_traj_pairs, "traj_pairs_base": n_traj_base,
    }


def endpoint_preflight(cfg) -> tuple[bool, str]:
    """Implementation of endpoint preflight."""
    try:






        resp, _ = _chat_optimizer_resilient(
            system="You are a health probe. Reply with the single word: ok",
            user="ping", max_completion_tokens=2048, retries=1,
            stage="endpoint_preflight")
        if str(resp or "").strip():
            return True, "ok"
        resp, _ = _chat_optimizer_resilient(
            system="You are a health probe. Reply with the single word: ok",
            user="ping", max_completion_tokens=4096, retries=1,
            stage="endpoint_preflight")
        if str(resp or "").strip():
            return True, "ok"
        return False, "preflight ping returned empty"
    except Exception as e:  # noqa: BLE001
        return False, f"preflight ping failed: {type(e).__name__}: {e}"


def teach(brief_pkg: dict, library: SkillLibrary, cfg, *,
          pred_dir: str, memory=None,
          variants: "dict[str, list[str]] | None" = None,
          teacher_trajectories: "dict[str, list[dict]] | None" = None) -> dict:
    """Implementation of teach."""
    teacher_trajectories = teacher_trajectories or {}
    variants = variants or {}
    jobs: list[tuple] = []
    if brief_pkg.get("shared"):
        vs = variants.get("shared") or [""]
        for vi, vt in enumerate(vs):
            jobs.append(("shared", None, brief_pkg["shared"], library, cfg,
                         pred_dir, memory, vi, len(vs), vt, teacher_trajectories))
    for rid, brief in brief_pkg.get("routed", {}).items():
        vs = variants.get(rid) or [""]
        for vi, vt in enumerate(vs):
            jobs.append(("routed", rid, brief, library, cfg, pred_dir,
                         memory, vi, len(vs), vt, teacher_trajectories))
    for brief in brief_pkg.get("new", []) or []:
        if library.capacity_available() or True:
            jobs.append(("new", None, brief, library, cfg, pred_dir, memory,
                         0, 1, "", teacher_trajectories))

    results: list[dict] = []
    n_refused = 0
    n_crashed = 0
    n_external_empty = 0
    with ThreadPoolExecutor(max_workers=cfg.analyst_workers) as ex:
        futs = {ex.submit(_teach_one, j): j for j in jobs}
        for fut in as_completed(futs):
            try:
                r = fut.result()
            except Exception as e:  # noqa: BLE001




                n_crashed += 1
                job = futs[fut]
                print(f"    [teach] CRASH {job[0]} {job[1] or 'new'}: "
                      f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
                      flush=True)
                continue
            if "error" in r:
                n_refused += 1
                if r.get("external_empty"):
                    n_external_empty += 1
                print(f"    [teach] {r['kind']} {r.get('id','')} ERROR: {r['error']}",
                      flush=True)
                continue
            results.append(r)
            extra = ""
            if r.get("patch_mode"):
                extra = f" (patch {r.get('n_applied')}/{r.get('n_total')} applied)"
            if int(r.get("n_variants", 1) or 1) > 1:
                extra += f" [variant {int(r.get('variant_idx', 0)) + 1}/{r.get('n_variants')}]"
            print(f"    [teach] {r['kind']} {r.get('id','new')} -> "
                  f"{len(r['content'])} chars, card='{r['route_card'][:60]}'{extra}",
                  flush=True)

    pkg = {"shared": None, "routed": {}, "new": [],
           "shared_variants": [], "routed_variants": {}}

    results.sort(key=lambda r: (r["kind"], str(r.get("id") or ""),
                                int(r.get("variant_idx", 0) or 0)))
    for r in results:
        if r["kind"] == "shared":
            if int(r.get("n_variants", 1) or 1) > 1:
                pkg["shared_variants"].append(r)
            if pkg["shared"] is None:
                pkg["shared"] = r
        elif r["kind"] == "routed":
            if int(r.get("n_variants", 1) or 1) > 1:
                pkg["routed_variants"].setdefault(r["id"], []).append(r)
            if r["id"] not in pkg["routed"]:
                pkg["routed"][r["id"]] = r
        elif r["kind"] == "new":
            pkg["new"].append(r)



    pkg["_stats"] = {"jobs": len(jobs), "candidates": len(results),
                     "refused": n_refused, "crashed": n_crashed,




                     "external_empty": n_external_empty,

                     "traj_pairs": int(sum(int(r.get("traj_pairs", 0) or 0)
                                           for r in results)),
                     "traj_pairs_base": int(sum(int(r.get("traj_pairs_base", 0) or 0)
                                                for r in results))}
    if jobs:
        print(f"    [teach] summary: {len(results)}/{len(jobs)} candidates "
              f"produced (refused {n_refused}, crashed {n_crashed}, "
              f"external_empty {n_external_empty}, traj_pairs "
              f"{pkg['_stats']['traj_pairs']}/{pkg['_stats']['traj_pairs_base']})",
              flush=True)
    return pkg
