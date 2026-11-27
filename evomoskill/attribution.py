"""EvoMoSkill runtime utilities."""
from __future__ import annotations

import json
import os
import re
from typing import Any

from .sampler import alias_get, alias_in


def norm_family(tt: str) -> str:
    t = str(tt or "").split("__")[-1]
    return t[:-len("_simple")] if t.endswith("_simple") else t


_GOAL_FAMILY_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bput (?:two|2|some) \w+", re.I), "pick_two_obj"),
    (re.compile(r"\bcool\b", re.I), "pick_cool_then_place_in_recep"),
    (re.compile(r"\b(heat|warm)\b", re.I), "pick_heat_then_place_in_recep"),
    (re.compile(r"\b(clean|rinse|wash)\b", re.I), "pick_clean_then_place_in_recep"),
    (re.compile(r"\b(look at|examine)\b.*\b(light|lamp)\b", re.I),
     "look_at_obj_in_light"),
    (re.compile(r"\bput\b", re.I), "pick_and_place"),
]


def infer_family_from_goal(goal: str) -> str:
    """Implementation of infer family from goal."""
    g = str(goal or "")
    for pat, fam in _GOAL_FAMILY_RULES:
        if pat.search(g):
            return fam
    return "_unknown_"







CAUSAL_PATTERNS: dict[str, list[str]] = {
    "pick_clean_then_place_in_recep": [r"clean\s+(?P<obj>.+?)\s+with\s+\S*sinkbasin"],
    "pick_cool_then_place_in_recep": [r"cool\s+(?P<obj>.+?)\s+with\s+\S*fridge"],
    "pick_heat_then_place_in_recep": [r"heat\s+(?P<obj>.+?)\s+with\s+\S*microwave"],
    "pick_and_place": [r"put\s+(?P<obj>.+?)\s+(?:in/on|in|on)\s+\S+"],
    "pick_two_obj": [r"put\s+(?P<obj>.+?)\s+(?:in/on|in|on)\s+\S+"],

    "look_at_obj_in_light": [r"take\s+(?P<obj>.+?)\s+from\s+\S+",
                             r"examine\s+(?P<obj>.+?)(?:\s+with\s+\S+)?$"],
}





ANTI_PATTERNS: dict[str, list[str]] = {
    "pick_cool_then_place_in_recep": [
        r"put\s+(?P<obj>.+?)\s+(?:in/on|in|on)\s+(?:\w+\s+){0,2}\S*fridge"],
    "pick_heat_then_place_in_recep": [
        r"put\s+(?P<obj>.+?)\s+(?:in/on|in|on)\s+(?:\w+\s+){0,2}\S*microwave"],
    "pick_clean_then_place_in_recep": [
        r"(?:put|rinse|soak)\s+(?P<obj>.+?)\s+(?:in/on|in|on)\s+"
        r"(?:\w+\s+){0,2}\S*sinkbasin"],
}



BODY_CAUSAL_PATTERNS: dict[str, list[str]] = {
    "pick_clean_then_place_in_recep":
        [r"clean\s+.+?\s+with\s+(?:the\s+)?\S*sinkbasin"],
    "pick_cool_then_place_in_recep":
        [r"cool\s+.+?\s+with\s+(?:the\s+)?\S*fridge"],
    "pick_heat_then_place_in_recep":
        [r"heat\s+.+?\s+with\s+(?:the\s+)?\S*microwave"],
    "pick_and_place": [r"put\s+\S+.+?(in|on)\s+\S+"],
    "pick_two_obj": [r"(one at a time|second object|other object|both "
                     r"(objects|items)|two (separate )?(trips|objects)|"
                     r"return for|go back for)"],





    "look_at_obj_in_light": [
        r"(bring|carry|move)\s+[^\n]{0,40}?(to|under|over to)\s+[^\n]{0,20}?lamp",
        r"take\s+[^\n]{0,40}?(to|under)\s+[^\n]{0,20}?lamp",
        r"examine\s+[^\n]{0,40}?(under|by|with)\s+(the\s+)?\S*\s*lamp"],
}




MISSING_SKELETONS: dict[str, str] = {
    "look_at_obj_in_light":
        "when the target is found, take it to a lamp and examine it under "
        "the lamp light (找到目标后立刻拿到灯下再看)",
    "pick_two_obj":
        "carry one object at a time: take the first object, place it, then "
        "go back for the second (一次只拿一件，放好再回去拿第二件)",
    "pick_and_place":
        "take the target, then put it in/on the destination receptacle",
    "pick_cool_then_place_in_recep":
        "hold the target and use `cool <target> with fridge` at a fridge, "
        "then place it at the destination",
    "pick_heat_then_place_in_recep":
        "hold the target and use `heat <target> with microwave` at a "
        "microwave, then place it at the destination",
    "pick_clean_then_place_in_recep":
        "hold the target and use `clean <target> with sinkbasin` at a "
        "sinkbasin, then place it at the destination",
}

_CLASSES = ("COVERAGE", "MISGUIDE", "MISSING", "ROUTING", "CAPABILITY")











_QA_WORD_RE = re.compile(r"[a-z0-9]+")
_QA_ARTICLES = ("the", "a", "an")




_QA_STOP = frozenset(_QA_ARTICLES) | {"and"}


def _qa_norm_tokens(text: str) -> list[str]:
    return _QA_WORD_RE.findall((text or "").lower())


def _qa_boundary_subtype(pred: str, golds: list[str]) -> str:
    """over_complete: pred ⊃ gold (extra words — 'Benjamin Disraeli');
    over_trim: pred ⊂ gold ('Korea' when gold is 'South Korea' — rare);
    paraphrase: same ballpark, different surface ('and' vs '&')."""
    p = _qa_norm_tokens(pred)
    if not p:
        return "paraphrase"
    pset_na = set(p) - _QA_STOP
    for g in golds:
        gt = _qa_norm_tokens(g)
        if not gt:
            continue
        gset_na = set(gt) - _QA_STOP
        if gset_na and gset_na < pset_na:
            return "over_complete"
        if pset_na and pset_na < gset_na:
            return "over_trim"
    return "paraphrase"


_QA_SUBTYPE_FIX = {
    "over_complete": ("the student located the right span but PADDED it "
                      "(extra first name / modifier / subtitle). The gold "
                      "answer is the shorter canonical form — teach this "
                      "family's trimming rule (e.g. surname only, no "
                      "subtitle, drop the leading 'the')."),
    "over_trim": ("the student's answer is a SUBSTRING of the gold form — "
                  "the canonical answer needs the fuller surface; teach this "
                  "family's completion rule."),
    "paraphrase": ("right content, wrong surface convention ('and' vs '&', "
                   "spelling, abbreviation). Teach this family's canonical "
                   "surface convention using the gold-form statistics."),
}


def qa_classify_failure(r: dict, cfg) -> dict | None:
    """SQ deterministic classification of one failed result record.

    Returns a partial diagnosis for the BOUNDARY bucket (em=0, f1≥floor),
    else None (the legacy pipeline classifies it — COVERAGE etc., which for
    SQ means 'the family needs (better) section content').
    """
    try:
        em = float(r.get("em", r.get("hard", 0)) or 0)
        f1 = float(r.get("f1", r.get("soft", 0)) or 0)
    except (TypeError, ValueError):
        return None
    if em >= 1:
        return None
    floor = float(getattr(cfg, "qa_boundary_f1_floor", 0.5) or 0.5)
    pred = str(r.get("predicted_answer") or "")
    golds = [str(a) for a in (r.get("answers") or []) if str(a).strip()]
    if f1 < floor or not pred or not golds:
        return None
    sub = _qa_boundary_subtype(pred, golds)
    return {
        "class": "BOUNDARY",
        "boundary_subtype": sub,
        "qa_pred": pred[:160],
        "qa_golds": golds[:3],
        "qa_f1": round(f1, 4),
        "fix_direction": _QA_SUBTYPE_FIX[sub],
        "evidence_steps": [],
        "adjudicated_by": "deterministic_qa",
    }


def qa_goldform_stats(split_dir: str, max_examples: int = 0) -> str:
    """Summarize train/validation gold forms, optionally adding a boundary lesson."""
    cache = getattr(qa_goldform_stats, "_cache", {})
    cache_key = (split_dir, bool(max_examples))
    if cache_key in cache:
        return cache[cache_key]
    out = ""
    try:
        answers: list[str] = []
        per_fam: dict[str, list[str]] = {}
        fam_map: dict = {}
        fmap_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "data", "searchqa_family_map.json")
        if os.path.exists(fmap_path):
            with open(fmap_path, encoding="utf-8") as f:
                fam_map = json.load(f)
        for split in ("train", "val"):
            p = os.path.join(split_dir, split, "items.json")
            if not os.path.exists(p):
                continue
            with open(p, encoding="utf-8") as f:
                items = json.load(f)
            for it in items:
                fam = fam_map.get(str(it.get("id")), "")
                for a in (it.get("answers") or []):
                    a = str(a).strip()
                    if not a:
                        continue
                    answers.append(a)
                    if fam:
                        per_fam.setdefault(fam, []).append(a)
        if answers:
            n = len(answers)
            wl = sorted(len(_qa_norm_tokens(a)) for a in answers)
            mean_wl = sum(wl) / n
            p90 = wl[min(n - 1, int(0.9 * n))]
            one_word = sum(1 for a in answers if len(_qa_norm_tokens(a)) == 1)
            amp = sum(1 for a in answers if "&" in a)
            the = sum(1 for a in answers
                      if (a.lower().split() or [""])[0] == "the")
            numeric = sum(1 for a in answers if any(
                ch.isdigit() for ch in a))
            lines = [
                f"GOLD-ANSWER FORM STATISTICS (train+val only, n={n}):",
                f"- answer length: mean {mean_wl:.1f} words, median "
                f"{wl[n // 2]}, p90 {p90}; {round(100 * one_word / n)}% are "
                f"a single word — the gold form is SHORT and canonical.",
                f"- surface conventions: '&' appears in "
                f"{round(100 * amp / n)}% (never 'and' when the canonical "
                f"name uses '&'); leading 'The' kept in "
                f"{round(100 * the / n)}% of titles; "
                f"{round(100 * numeric / n)}% contain digits (dates, "
                f"counts — answer with the number, no units unless asked).",
            ]
            for fam in sorted(per_fam):
                fa = per_fam[fam]
                fw = sum(len(_qa_norm_tokens(a)) for a in fa) / len(fa)
                lines.append(f"- {fam}: n={len(fa)}, mean {fw:.1f} words, "
                             f"e.g. {fa[:3]}")
            if max_examples:
                lines.append("Boundary lesson: match the gold's SHORT "
                             "canonical span — no extra first names, "
                             "modifiers, subtitles or parentheticals.")
            out = "\n".join(lines)
    except Exception:  # noqa: BLE001 — stats are advisory; never block teach
        out = ""
    qa_goldform_stats._cache = {**cache, cache_key: out}
    return out

















VIOLATION_KINDS = ("V1", "V2", "V3", "V4", "V5", "V6")



VIOLATION_SKELETONS: dict[str, str] = {
    "V1": ("Never issue the same action 3 times in a row; a repeated "
           "Nothing happens means the precondition is wrong — change the "
           "plan, not the repetition."),
    "V2": ("Once a goal object is correctly placed in the destination, "
           "NEVER take it out again — it is delivered cargo."),
    "V3": ("If `take X from Y` answers Nothing happens, you are not "
           "standing at Y: `go to Y` first, then retry the take."),
    "V4": ("`examine` only works on the object you are HOLDING at the "
           "lamp; if it answers Nothing happens, run `inventory` — if the "
           "target is not listed, stop examining and resume the search."),
}

_VIOL_RECLASSIFY_KINDS = ("V1", "V2", "V3", "V4")





_TRANSFORM_STATIONS = ("sinkbasin", "fridge", "microwave")

_GO_ACT = re.compile(r"^go\s+to\s+(?P<dest>.+)$", re.I)


def _norm_place(name: str) -> str:
    """'the DiningTable 1' → 'diningtable 1' (instance number kept)."""
    t = re.sub(r"^(the|a|an)\s+", "", (name or "").lower().strip())
    return re.sub(r"\s+", " ", t)


def _norm_instance(name: str) -> str:
    """Implementation of norm instance."""
    return _norm_place(name)


def violation_scan(conversation: list[dict], mech: dict | None = None
                   ) -> dict[str, list[int]]:
    """Implementation of violation scan."""
    hits: dict[str, list[int]] = {k: [] for k in VIOLATION_KINDS}
    conv = [it for it in (conversation or []) if isinstance(it, dict)]
    prev_act = ""
    streak = 0
    put_ok: dict[str, str] = {}
    goto_counts: dict[str, list[int]] = {}
    for it in conv:
        act = str(it.get("action") or "").strip().lower()
        obs = str(it.get("env_feedback") or "").lower()
        try:
            step = int(it.get("step", -1))
        except (TypeError, ValueError):
            step = -1
        if not act:
            continue

        if act == prev_act:
            streak += 1
            if streak >= 3:
                hits["V1"].append(step)
        else:
            prev_act, streak = act, 1
        mg = _GO_ACT.match(act)
        if mg:
            dest = _norm_place(mg.group("dest"))
            goto_counts.setdefault(dest, []).append(step)
            if "nothing happens" in obs:
                hits["V5"].append(step)
            continue
        mt = _TAKE_ACT.match(act)
        if mt:
            obj = _norm_instance(mt.group("obj"))
            if "you pick up the" in obs:


                if obj in put_ok:
                    hits["V2"].append(step)
            continue
        if act.startswith("examine") and "nothing happens" in obs:
            hits["V4"].append(step)
        mp = _PUT_ACT.match(act)
        if mp and "you put the" in obs:
            mdest = re.match(r"^put\s+.+?\s+(?:in/on|in|on)\s+(?P<d>.+)$", act)
            dest = _norm_place(mdest.group("d")) if mdest else ""
            if not any(st in dest for st in _TRANSFORM_STATIONS):
                put_ok[_norm_instance(mp.group("obj"))] = dest


    pending: dict[tuple, int] = {}
    for it in conv:
        act = str(it.get("action") or "").strip().lower()
        obs = str(it.get("env_feedback") or "").lower()
        try:
            step = int(it.get("step", -1))
        except (TypeError, ValueError):
            step = -1
        mg = _GO_ACT.match(act)
        if mg and "nothing happens" not in obs:
            dest = _norm_place(mg.group("dest"))
            for key in [k for k in pending if k[1] == dest]:
                pending.pop(key)
            continue
        mt = _TAKE_ACT.match(act)
        if not mt:
            continue
        obj = _norm_instance(mt.group("obj"))
        msrc = re.match(r"^take\s+.+?\s+from\s+(?P<s>.+)$", act)
        dest = _norm_place(msrc.group("s")) if msrc else ""
        key = (obj, dest)
        if "nothing happens" in obs:
            if key in pending:
                hits["V3"].append(step)
            else:
                pending[key] = step
        elif "you pick up the" in obs:
            pending.pop(key, None)
    for dest, steps in goto_counts.items():
        if len(steps) >= 5:
            hits["V6"].extend(steps)
    return {k: v for k, v in hits.items() if v}


def _viol_reclassifiable(viol: dict | None) -> bool:
    return bool(viol) and any(viol.get(k) for k in _VIOL_RECLASSIFY_KINDS)


def _violation_reclassify(d: dict, viol: dict) -> bool:
    """Implementation of violation reclassify."""
    kinds = [k for k in _VIOL_RECLASSIFY_KINDS if (viol or {}).get(k)]
    if not kinds:
        return False
    steps = sorted({s for k in kinds for s in viol[k]})[:6]
    rules = [VIOLATION_SKELETONS[k] for k in kinds]
    d.update({
        "class": "MISSING",
        "culprit_rule": "", "culprit_channel": "",
        "missing_rule": rules[0],
        "evidence_steps": steps,
        "fix_direction": ("violation reclassification: the trajectory broke "
                          "handbook discipline " + "/".join(kinds) +
                          " — teach the error-signal rule: "
                          + " | ".join(rules))[:300],
        "adjudicated_by": (str(d.get("adjudicated_by") or "")
                           + "+v15_violation").strip("+"),
        "violation_reclassified": True,
    })
    return True


def violation_census_line(diags: list[dict], family: str | None = None
                          ) -> str:
    """Implementation of violation census line."""
    from collections import Counter
    sel = [d for d in diags if d.get("violations")
           and (family is None or d.get("family") == family)]
    if not sel:
        return ""
    c: Counter = Counter()
    for d in sel:
        for k in (d.get("violations") or {}):
            c[k] += 1
    n = len(sel)
    scope = "this family" if family else "all families"
    names = {"V1": "SAME_ACTION_x3", "V2": "RETAKE_DELIVERED",
             "V3": "TELEPORT_TAKE", "V4": "EXAMINE_NOTHING",
             "V5": "INVALID_GOTO", "V6": "CIRCLING_GOTO"}
    parts = " | ".join(f"{names[k]} {round(100.0 * c[k] / n)}%"
                       for k in VIOLATION_KINDS if c.get(k))
    return f"VIOLATION CENSUS ({scope}, N={n} failed-with-violations): {parts}"


def violation_excerpts(diags: list[dict], family: str | None = None,
                       limit: int = 2) -> list[str]:
    """Implementation of violation excerpts."""
    out: list[str] = []
    for d in diags:
        if family is not None and d.get("family") != family:
            continue
        ex = str(d.get("violation_excerpt") or "").strip()
        viol = d.get("violations") or {}
        if ex and viol:
            kinds = "/".join(k for k in VIOLATION_KINDS if viol.get(k))
            out.append(f"[{kinds}] steps "
                       f"{sorted({s for v in viol.values() for s in v})[:6]}"
                       f"\n{ex}")
        if len(out) >= limit:
            break
    return out




def _norm_obj(name: str) -> str:
    """'Lettuce 1' → 'lettuce'; 'alarm clock 2' → 'alarmclock'."""
    t = re.sub(r"[^a-z ]", "", (name or "").lower()).strip()
    t = re.sub(r"\s+", "", t)
    t = re.sub(r"\d+$", "", t)
    return t


def extract_targets(goal: str, family: str) -> list[str]:
    """Target object name(s) from the goal text (deterministic templates)."""
    g = (goal or "").lower().strip()
    fam = norm_family(family)
    t: str = ""
    if alias_in(fam, "pick_two_obj"):
        m = re.search(r"put (?:two|2|some) ([a-z ]+?) (?:in|on) ", g)
        if not m:



            m = re.search(r"(?:find|get|pick up) (?:two|2) ([a-z ]+?) "
                          r"and put", g)
        if m:
            t = m.group(1)
    elif fam in ("pick_cool_then_place_in_recep",
                 "pick_heat_then_place_in_recep",
                 "pick_clean_then_place_in_recep"):
        m = re.search(r"(?:cool|heat|clean|rinse|wash) (?:some |a |an )?"
                      r"([a-z ]+?) and put", g)
        if m:
            t = m.group(1)
    elif fam == "look_at_obj_in_light":
        m = re.search(r"(?:look at|examine) (?:a |an |some |the )?"
                      r"([a-z ]+?) (?:under|with|in|using)", g)
        if m:
            t = m.group(1)
    if not t:
        m = re.search(r"put (?:a |an |some |the )?([a-z ]+?) (?:in|on) ", g)
        if m:
            t = m.group(1)
    t = re.sub(r"^(a|an|some|the) ", "", t.strip())
    if not t:
        return []
    if alias_in(fam, "pick_two_obj"):
        return [_norm_obj(t)]
    return [_norm_obj(t)]


def _obj_matches(obj_text: str, targets: list[str]) -> bool:
    o = _norm_obj(obj_text)
    if not targets:
        return True
    return any(t and (t in o or o in t) for t in targets)




_PRIME_OBJECTS = {
    "pot", "pan", "skillet", "plate", "bowl", "mug", "cup", "fork", "knife",
    "spoon", "apple", "tomato", "potato", "lettuce", "egg", "bread", "cd",
    "creditcard", "cellphone", "keychain", "pen", "pencil", "remotecontrol",
    "soapbar", "spraybottle", "towel", "cloth", "pillow", "blanket", "book",
    "laptop", "box", "candle", "desklamp", "garbagecan",
}
_ACQUIRE_VERB = re.compile(r"\b(take|acquire|grab|fetch|pick up|get)\b", re.I)


def _find_prime_rule(body_texts: dict) -> tuple[str, str, list[str]]:
    """Implementation of find prime rule."""
    for ch, body in body_texts.items():
        for ln in _body_lines(body):
            objs = {o for o in _PRIME_OBJECTS
                    if re.search(rf"\b{re.escape(o)}\b", ln, re.I)}
            if len(objs) >= 2 and _ACQUIRE_VERB.search(ln):
                return ln[:300], ch, sorted(objs)
    return "", "", []


def load_conversation(pred_dir: str, task_id: str) -> list[dict]:
    if not pred_dir:
        return []
    p = os.path.join(pred_dir, str(task_id), "conversation.json")
    if not os.path.exists(p):
        return []
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f) or []
    except Exception:  # noqa: BLE001
        return []


def failure_excerpt(conversation: list[dict], focus_steps: list[int] | None = None,
                  cap: int = 1200) -> str:
    """Trajectory key excerpt for the teacher brief (brief = diagnosis
    table + trajectory evidence). Shows the steps around the mechanical
    evidence plus the final steps, rendered compactly."""
    if not conversation:
        return ""
    from .rollout import fmt_trajectory
    idxs: set[int] = set()
    pos: dict[int, int] = {}
    for i, item in enumerate(conversation):
        if isinstance(item, dict):
            pos[int(item.get("step", i))] = i
    for s in (focus_steps or []):
        for k in (-1, 0, 1):
            if s + k in pos:
                idxs.add(pos[s + k])
    for i in range(max(0, len(conversation) - 5), len(conversation)):
        idxs.add(i)
    sel = [conversation[i] for i in sorted(idxs) if 0 <= i < len(conversation)]
    txt = fmt_trajectory(sel)
    return txt[:cap]


def _scan_actions(conversation: list[dict], patterns: list[str],
                  targets: list[str], require_target: bool = True,
                  need_all: int = 1,
                  need_all_actions: bool = False) -> tuple[bool, list[int], list[str]]:
    """Implementation of scan actions."""
    emitted_steps: list[int] = []
    matched: list[str] = []
    seen_objs: set[str] = set()
    for item in conversation:
        if not isinstance(item, dict):
            continue
        act = str(item.get("action") or "").strip().lower()
        if not act:
            continue
        for pat in patterns:
            m = re.search(pat, act)
            if not m:
                continue
            obj = m.groupdict().get("obj", "") if "obj" in (m.groupdict() or {}) else ""
            if require_target and targets and not _obj_matches(obj, targets):
                continue
            emitted_steps.append(int(item.get("step", -1)))
            matched.append(act[:90])
            seen_objs.add(_norm_obj(obj))
    if need_all_actions:
        enough = len(matched) >= need_all
    else:
        enough = len(seen_objs) >= need_all if targets else len(matched) >= need_all
    return (bool(matched) and enough), emitted_steps, matched


def _body_lines(body: str) -> list[str]:
    out = []
    for ln in (body or "").splitlines():
        ln = ln.strip(" -*\t")
        if len(ln) >= 8:
            out.append(ln)
    return out




def mechanical_summary(result: dict, conversation: list[dict], body_texts: dict,
                       family: str, targets: list[str],
                       causal_texts: dict | None = None) -> dict:
    """Implementation of mechanical summary."""
    fam = norm_family(family)
    causal_pats = alias_get(CAUSAL_PATTERNS, fam, [])
    need_all = 2 if alias_in(fam, "pick_two_obj") and len(targets) >= 1 else 1

    if alias_in(fam, "pick_two_obj"):
        need_all = 2
    if fam == "look_at_obj_in_light" and len(causal_pats) == 2:

        take_ok, causal_steps, causal_acts = _scan_actions(
            conversation, [causal_pats[0]], targets, need_all=1)
        ex_ok, ex_steps, ex_acts = _scan_actions(
            conversation, [causal_pats[1]], targets, need_all=1)
        causal_ok = take_ok and ex_ok
        causal_steps = sorted(set(causal_steps) | set(ex_steps))[:8]
        causal_acts = (causal_acts + ex_acts)[:4]
    else:
        causal_ok, causal_steps, causal_acts = _scan_actions(
            conversation, causal_pats, targets, need_all=need_all,


            need_all_actions=alias_in(fam, "pick_two_obj"))


    causal_wrong_obj = False
    wrong_causal_acts: list[str] = []
    if targets and not causal_ok:
        any_ok, _any_steps, any_acts = _scan_actions(
            conversation, causal_pats, [], require_target=False,
            need_all=1)
        if any_ok:
            for item in conversation:
                if not isinstance(item, dict):
                    continue
                act = str(item.get("action") or "").strip().lower()
                for pat in causal_pats:
                    m = re.search(pat, act)
                    if m and not _obj_matches(m.groupdict().get("obj", ""),
                                              targets):
                        causal_wrong_obj = True
                        wrong_causal_acts.append(act[:90])
    anti_pats = alias_get(ANTI_PATTERNS, fam, [])
    anti_ok, anti_steps, anti_acts = _scan_actions(conversation, anti_pats,
                                                   targets)







    lib_has_causal = False
    lib_causal_channel = ""
    _scan = body_texts if causal_texts is None else causal_texts
    for ch, body in _scan.items():
        for pat in alias_get(BODY_CAUSAL_PATTERNS, fam, []):
            if re.search(pat, body or "", flags=re.IGNORECASE):
                lib_has_causal = True
                lib_causal_channel = lib_causal_channel or ch


    culprit_rule, culprit_channel, culprit_step = "", "", None
    if anti_ok:
        for ch, body in body_texts.items():
            for ln in _body_lines(body):
                for pat in anti_pats:
                    if re.search(pat, ln, flags=re.IGNORECASE):
                        culprit_rule, culprit_channel = ln[:300], ch
                        culprit_step = (anti_steps or [None])[0]
                        break
                if culprit_rule:
                    break
            if culprit_rule:
                break


    prime_rule, prime_channel, prime_objs = "", "", []
    if causal_wrong_obj:
        prime_rule, prime_channel, prime_objs = _find_prime_rule(body_texts)
        if prime_rule and not culprit_rule:
            culprit_rule, culprit_channel = prime_rule, prime_channel
            culprit_step = (causal_steps or [None])[0]

    plan_echo = False
    if causal_pats:
        joined = " ".join(str(it.get("reasoning") or "").lower()
                          for it in conversation if isinstance(it, dict))
        for pat in causal_pats:
            if re.search(pat, joined):
                plan_echo = True
                break
    return {
        "family": fam,
        "targets": targets,
        "causal_emitted": bool(causal_ok),
        "causal_steps": causal_steps[:8],
        "causal_actions": causal_acts[:4],
        "causal_wrong_obj": bool(causal_wrong_obj),
        "wrong_causal_actions": wrong_causal_acts[:4],
        "anti_emitted": bool(anti_ok),
        "anti_steps": anti_steps[:8],
        "anti_actions": anti_acts[:4],
        "lib_has_causal": bool(lib_has_causal),
        "lib_causal_channel": lib_causal_channel,
        "culprit_rule": culprit_rule,
        "culprit_channel": culprit_channel,
        "culprit_step": culprit_step,
        "prime_rule": prime_rule,
        "prime_channel": prime_channel,
        "prime_objects": prime_objs,
        "plan_echo": bool(plan_echo),
        "n_steps": len(conversation),
    }











FAILURE_MODES = ("SEARCH", "WRONG_BIND", "NO_TRANSFORM", "NO_DELIVERY")

_TAKE_ACT = re.compile(r"^take\s+(?P<obj>.+?)\s+from\s+\S+", re.I)
_PUT_ACT = re.compile(r"^put\s+(?P<obj>.+?)\s+(?:in/on|in|on)\s+\S+", re.I)


def failure_mode(conversation: list[dict], mech: dict) -> str:
    """Mechanical verdict on HOW one failed task died.
      SEARCH       the target was never successfully picked up
      NO_TRANSFORM target picked up, but the family's causal action
                   (cool/heat/clean/examine) was never emitted on it
      NO_DELIVERY  causal action emitted, but the target was never
                   successfully placed (look: the examine did nothing)
      WRONG_BIND   a non-target object was taken/delivered, or the target
                   was delivered yet the task still scored 0 (wrong
                   receptacle / wrong count / wrong object)
    """
    targets = mech.get("targets") or []
    took_target = took_other = False
    put_target = put_other = False
    examine_ok = False
    fam = mech.get("family") or ""




    transform_fam = fam in ("pick_clean_then_place_in_recep",
                            "pick_cool_then_place_in_recep",
                            "pick_heat_then_place_in_recep")
    causal_max_step = max(mech.get("causal_steps") or [-1])
    for item in conversation or []:
        if not isinstance(item, dict):
            continue
        act = str(item.get("action") or "").strip().lower()
        obs = str(item.get("env_feedback") or "").lower()
        try:
            step = int(item.get("step", -1))
        except (TypeError, ValueError):
            step = -1
        mt = _TAKE_ACT.match(act)
        if mt:
            if "you pick up the" in obs:
                if _obj_matches(mt.group("obj"), targets):
                    took_target = True
                else:
                    took_other = True
            continue
        mp = _PUT_ACT.match(act)
        if mp:
            if "you put the" in obs:
                if _obj_matches(mp.group("obj"), targets):
                    if not transform_fam or step > causal_max_step:
                        put_target = True
                else:
                    put_other = True
            continue
        if act.startswith("examine") and "nothing happens" not in obs:
            examine_ok = True
    if not took_target:





        return "WRONG_BIND" if (took_other or put_other) else "SEARCH"
    if not mech.get("causal_emitted"):
        return "NO_TRANSFORM"
    delivered = (examine_ok if fam == "look_at_obj_in_light"
                 else put_target)
    return "WRONG_BIND" if delivered else "NO_DELIVERY"


def dominant_failure_mode(diags: list[dict], family: str | None = None) -> str:
    """The most common failure_mode among the given diagnoses ('' if none)."""
    from collections import Counter
    sel = [d for d in diags if d.get("failure_mode")
           and (family is None or d.get("family") == family)]
    if not sel:
        return ""
    return Counter(d["failure_mode"] for d in sel).most_common(1)[0][0]


def failure_census_line(diags: list[dict], family: str | None = None) -> str:
    """One-line FAILURE CENSUS header for teacher briefs — counts and
    percents only, NO task identity (passes the de-identification red line
    by construction)."""
    from collections import Counter
    sel = [d for d in diags if d.get("failure_mode")
           and (family is None or d.get("family") == family)]
    if not sel:
        return ""
    c = Counter(d["failure_mode"] for d in sel)
    n = len(sel)
    scope = "this family" if family else "all families"
    parts = " | ".join(f"{m} {round(100.0 * c[m] / n)}%"
                       for m in FAILURE_MODES if c.get(m))
    return f"FAILURE CENSUS ({scope}, N={n} failed): {parts}"


def _expert_family_map(library, cfg=None) -> dict:
    """Implementation of expert family map."""
    from .gate import _dominant_type_of
    out: dict[str, str] = {}
    for r in library.active:
        fam = _dominant_type_of(library, r.id, cfg)
        if fam and fam not in out:
            out[fam] = r.id
    return out


def _stage1_classify(mech: dict, *, has_expert: bool, routed_family: str,
                     trials: list | None) -> dict:
    """Deterministic verdict where the mechanics decide alone. Returns a
    diagnosis dict with adjudicated_by='deterministic', or class='' when the
    case needs LLM adjudication (stage 2)."""
    fam = mech["family"]
    base = {"family": fam, "mechanical": mech, "adjudicated_by": "deterministic",
            "class": "", "culprit_rule": "", "culprit_channel": "",
            "missing_rule": "", "evidence_steps": [], "fix_direction": ""}

    if trials is not None and len(trials) >= 2 and mech["causal_emitted"] \
            and 0 < sum(int(bool(t)) for t in trials) < len(trials):
        base.update({"class": "CAPABILITY",
                     "fix_direction": "luck/capability: causal action executed "
                                      "but outcomes flip across trials — no edit",
                     "evidence_steps": mech["causal_steps"]})
        return base

    if mech["culprit_rule"]:
        base.update({"class": "MISGUIDE",
                     "culprit_rule": mech["culprit_rule"],
                     "culprit_channel": mech["culprit_channel"],
                     "evidence_steps": mech["anti_steps"][:4],
                     "fix_direction": f"replace/fix the culprit rule in "
                                      f"{mech['culprit_channel']}: "
                                      f"'{mech['culprit_rule'][:120]}'"})
        return base

    if mech["causal_emitted"]:
        base.update({"class": "CAPABILITY",
                     "fix_direction": "causal action executed on the right "
                                      "object yet the task failed — execution/"
                                      "post-step problem, not a missing rule",
                     "evidence_steps": mech["causal_steps"][:4]})
        return base

    if not mech["lib_has_causal"]:
        if not has_expert:
            base.update({"class": "COVERAGE",
                         "fix_direction": f"no expert serves family {fam} and "
                                          f"the library lacks its causal action "
                                          f"— birth queue"})
        else:
            base.update({"class": "MISSING",
                         "missing_rule": alias_get(MISSING_SKELETONS, fam, ""),
                         "fix_direction": f"library never states the causal "
                                          f"step for {fam}: "
                                          f"{alias_get(MISSING_SKELETONS, fam, '')}"})
        return base


    base["class"] = ""
    base["adjudicated_by"] = "pending_llm"
    return base




_ADJUDICATE_SYSTEM = (
    "You are a failure-attribution specialist for ALFWorld skill debugging. "
    "For each failed task you are given the mechanical summary, trajectory "
    "excerpts, and the skill text the student actually loaded. Decide the "
    "failure class STRICTLY among: MISGUIDE (a rule in the loaded skill text "
    "actively led the student astray — cite the culprit rule verbatim), "
    "MISSING (the skill never states a decisive step — describe the missing "
    "rule), CAPABILITY (the skill is correct and sufficient; the student "
    "failed to execute — lost state, wrong object despite correct rules, "
    "timeout luck). When uncertain between MISGUIDE and CAPABILITY, choose "
    "CAPABILITY: never blame a skill rule without clear trajectory evidence. "
    "Answer ONLY strict JSON: {\"verdicts\": [{\"task_id\": ..., \"class\": "
    "..., \"culprit_rule\": \"\", \"missing_rule\": \"\", \"evidence_steps\": "
    "[...], \"fix_direction\": \"...\"}]}.")




_ADJUDICATE_SYSTEM_UNBIASED = _ADJUDICATE_SYSTEM.replace(
    "When uncertain between MISGUIDE and CAPABILITY, choose "
    "CAPABILITY: never blame a skill rule without clear trajectory evidence. ",
    "Weigh MISGUIDE and CAPABILITY strictly on the evidence: this family was "
    "judged all-CAPABILITY for consecutive epochs and a fuse forced this "
    "re-examination — do NOT default to CAPABILITY out of caution. ")


_ADJUDICATE_SYSTEM_SW = _ADJUDICATE_SYSTEM.replace(
    "ALFWorld skill debugging", "ScienceWorld skill debugging")
_ADJUDICATE_SYSTEM_SW_UNBIASED = _ADJUDICATE_SYSTEM_UNBIASED.replace(
    "ALFWorld skill debugging", "ScienceWorld skill debugging")



_ADJUDICATE_SYSTEM_QA = _ADJUDICATE_SYSTEM.replace(
    "ALFWorld skill debugging", "SearchQA skill debugging").replace(
    "trajectory excerpts", "the student's full response").replace(
    "clear trajectory evidence", "clear response evidence")
_ADJUDICATE_SYSTEM_QA_UNBIASED = _ADJUDICATE_SYSTEM_UNBIASED.replace(
    "ALFWorld skill debugging", "SearchQA skill debugging").replace(
    "trajectory excerpts", "the student's full response").replace(
    "clear trajectory evidence", "clear response evidence")



_ADJUDICATE_SYSTEM_SB = _ADJUDICATE_SYSTEM.replace(
    "ALFWorld skill debugging", "SpreadsheetBench skill debugging").replace(
    "trajectory excerpts", "codegen turns (assistant code + exec feedback)").replace(
    "clear trajectory evidence", "clear codegen-turn evidence")
_ADJUDICATE_SYSTEM_SB_UNBIASED = _ADJUDICATE_SYSTEM_UNBIASED.replace(
    "ALFWorld skill debugging", "SpreadsheetBench skill debugging").replace(
    "trajectory excerpts", "codegen turns (assistant code + exec feedback)").replace(
    "clear trajectory evidence", "clear codegen-turn evidence")


def _adjudicate_system(unbiased: bool = False) -> str:
    from .bench import get_bench
    if get_bench() == "scienceworld":
        return _ADJUDICATE_SYSTEM_SW_UNBIASED if unbiased else _ADJUDICATE_SYSTEM_SW
    if get_bench() == "searchqa":
        return _ADJUDICATE_SYSTEM_QA_UNBIASED if unbiased else _ADJUDICATE_SYSTEM_QA
    if get_bench() == "spreadsheetbench":
        return _ADJUDICATE_SYSTEM_SB_UNBIASED if unbiased else _ADJUDICATE_SYSTEM_SB
    return _ADJUDICATE_SYSTEM_UNBIASED if unbiased else _ADJUDICATE_SYSTEM


def _excerpt(conversation: list[dict], focus_steps: list[int],
             n_last: int = 6, window: int = 2, cap: int = 1800) -> str:
    from .rollout import fmt_trajectory
    idxs: set[int] = set()
    steps = [int(it.get("step", i)) for i, it in enumerate(conversation)
             if isinstance(it, dict)]
    pos = {s: i for i, s in enumerate(steps)}
    for s in (focus_steps or []):
        for k in range(-window, window + 1):
            if s + k in pos:
                idxs.add(pos[s + k])
    for i in range(max(0, len(conversation) - n_last), len(conversation)):
        idxs.add(i)
    sel = [conversation[i] for i in sorted(idxs) if 0 <= i < len(conversation)]
    return fmt_trajectory(sel)[:cap]


def _llm_adjudicate(cases: list[dict], cfg, family: str,
                    unbiased: bool = False) -> dict:
    """One batched LLM call for the residual cases of one family. Returns
    {task_id: partial-diagnosis}. On ANY failure returns {} → callers fall
    back conservatively (CAPABILITY)."""
    if not getattr(cfg, "attribution_llm", True):
        return {}
    blocks: list[str] = []
    for c in cases:
        blocks.append(
            f"### task_id={c['task_id']}\ngoal: {c['goal']}\n"
            f"mechanical_summary: {json.dumps(c['mech'], ensure_ascii=False)}\n"
            f"trajectory_excerpts:\n{c['excerpt']}\n"
            f"loaded_skill_text:\n{c['skill_text'][:2500]}")
    user = (f"## Family: {family}\n\n" + "\n\n".join(blocks) +
            "\n\nReturn the verdicts JSON for every task_id above.")
    try:
        from skillopt.model import chat_optimizer
        from skillopt.utils import extract_json
        resp, _ = chat_optimizer(system=_adjudicate_system(unbiased), user=user,
                                 max_completion_tokens=3000, retries=2,
                                 stage="attribution")
        data = extract_json(resp)
        out: dict[str, dict] = {}
        for v in (data or {}).get("verdicts", []) or []:
            tid = str(v.get("task_id") or "")
            cls = str(v.get("class") or "").upper()
            if tid and cls in _CLASSES:
                out[tid] = {
                    "class": cls,
                    "culprit_rule": str(v.get("culprit_rule") or "")[:300],
                    "missing_rule": str(v.get("missing_rule") or "")[:300],
                    "evidence_steps": [int(s) for s in (v.get("evidence_steps") or [])
                                       if str(s).lstrip("-").isdigit()][:6],
                    "fix_direction": str(v.get("fix_direction") or "")[:300],
                    "adjudicated_by": "llm",
                }
        return out
    except Exception:  # noqa: BLE001 — attribution outage must not block training
        return {}




def attribute_failures(results: list[dict], library, cfg, *,
                       pred_dir: str, source: str = "discovery",
                       epoch: int = 0, ledger: dict | None = None,
                       expert_map: dict | None = None,
                       unbiased_llm: bool = False) -> list[dict]:
    """Implementation of attribute failures."""
    from .sampler import _norm_family
    failures = [r for r in results if not r.get("hard")]
    if not failures:
        return []
    if expert_map is None:
        expert_map = _expert_family_map(library, cfg)
    ledger = ledger if ledger is not None else {}

    diag_out: list[dict] = []
    pending: list[dict] = []
    by_task: dict[str, dict] = {}
    _v15a = bool(getattr(cfg, "v15_violation_scan", False))
    _v15c = bool(getattr(cfg, "v15_violation_brief", False))




    from .bench import is_qa as _is_qa
    _qa_boundary = bool(_is_qa()
                        and getattr(cfg, "qa_boundary_attribution", False))

    for r in failures:
        tid = str(r.get("id"))
        fam_raw = str(r.get("task_type") or "")
        fam = _norm_family(fam_raw) if fam_raw else \
            infer_family_from_goal(r.get("task_description") or "")
        goal = str(r.get("task_description") or "")
        if _qa_boundary:
            _qd = qa_classify_failure(r, cfg)
            if _qd is not None:
                d_qa: dict[str, Any] = {
                    "task_id": tid, "goal": goal, "family": fam,
                    "source": source, "epoch": epoch,
                    "culprit_rule": "", "culprit_channel": "",
                    "missing_rule": "", "mechanical": {},
                    "excerpt": "",
                }
                d_qa.update(_qd)
                diag_out.append(d_qa)
                by_task[tid] = d_qa
                continue
        targets = extract_targets(goal, fam)
        conv = load_conversation(pred_dir, tid)
        body_texts: dict[str, str] = {"shared": library.shared.content or ""}
        rid = r.get("routed_id")
        routed_family = ""
        if rid:
            rx = library.by_id(rid)
            if rx is not None:
                body_texts[f"routed:{rid}"] = rx.content or ""
            routed_family = ""
            from .gate import _dominant_type_of
            routed_family = _dominant_type_of(library, rid, cfg) if rx else ""




        causal_texts = None
        if getattr(cfg, "v11_coverage_first", False) and getattr(
                cfg, "v11_scoped_causal_check", True):
            if fam in expert_map:
                _ex = library.by_id(expert_map[fam])
                causal_texts = {f"routed:{expert_map[fam]}":
                                (_ex.content or "") if _ex is not None else ""}
            else:
                causal_texts = {}
        mech = mechanical_summary(r, conv, body_texts, fam, targets,
                                  causal_texts=causal_texts)
        mech["routed_id"] = rid or ""
        mech["routed_family"] = routed_family
        has_expert = fam in expert_map


        viol = violation_scan(conv) if (_v15a or _v15c) else {}
        if viol:
            mech["violations"] = {k: len(v) for k, v in viol.items()}



        d: dict[str, Any] = {
            "task_id": tid, "goal": goal, "family": fam, "source": source,
            "epoch": epoch, "class": "", "adjudicated_by": "deterministic",
            "culprit_rule": "", "culprit_channel": "", "missing_rule": "",
            "evidence_steps": [], "fix_direction": "", "mechanical": mech,
            "excerpt": failure_excerpt(conv, (mech.get("anti_steps") or [])
                                       + (mech.get("causal_steps") or [])),
        }

        if getattr(cfg, "v13_failure_census", False):
            d["failure_mode"] = failure_mode(conv, mech)


        if viol:
            d["violations"] = viol
            if _v15c:
                _vsteps = sorted({s for v in viol.values() for s in v})[:3]
                d["violation_excerpt"] = _excerpt(conv, _vsteps, n_last=0,
                                                  window=1, cap=600)

        if tid in ledger:
            _v10 = getattr(cfg, "v10_teacher_signal", False)



            if (_v10 and getattr(cfg, "capability_ledger_require_expert", True)
                    and fam not in expert_map):
                ledger.pop(tid)
                print(f"[ledger] {tid} evicted (family {fam} has no expert), "
                      f"re-diagnosing")
            else:





                _ttl = (int(getattr(cfg, "capability_ledger_ttl", 2))
                        if _v10 else 0)
                _since = int(ledger[tid].get("since_epoch", epoch))
                if _ttl > 0 and epoch - _since >= _ttl:
                    ledger.pop(tid)
                    print(f"[ledger] {tid} evicted by TTL (since e{_since}), "
                          f"re-diagnosing")
                else:
                    sig0 = ledger[tid].get("signature") or {}
                    sig1 = {k: mech.get(k) for k in
                            ("causal_emitted", "causal_wrong_obj", "anti_emitted",
                             "routed_id", "family")}




                    if sig0 == sig1 and not (_v15a
                                             and _viol_reclassifiable(viol)):
                        d["class"] = "CAPABILITY"
                        d["fix_direction"] = "capability ledger (unchanged signature)"
                        d["evidence_steps"] = mech["causal_steps"][:4]
                        ledger[tid]["last_epoch"] = epoch
                        print(f"[ledger] {tid} frozen (since e{_since})")
                        diag_out.append(d)
                        by_task[tid] = d
                        continue
                    ledger.pop(tid)
        if rid and routed_family and routed_family != fam and \
                fam in expert_map:
            d.update({"class": "ROUTING",
                      "fix_direction": f"task of family {fam} was routed to "
                                       f"{rid} (family {routed_family}); "
                                       f"expert {expert_map.get(fam)} exists "
                                       f"— fix the route cards",
                      "evidence_steps": []})
            diag_out.append(d)
            by_task[tid] = d
            continue







        if getattr(cfg, "noaction_diagnosis", False) \
                and str(r.get("fail_reason") or "") == "empty-code-block":
            _chan = f"routed:{rid}" if rid else "shared"
            d.update({"class": "MISGUIDE",
                      "culprit_channel": _chan,
                      "fix_direction": f"NO-ACTION PARALYSIS: the student "
                                       f"emitted no code at all after loading "
                                       f"{_chan} — audit that channel's text "
                                       f"for instructions that suppress code "
                                       f"output (over-long checklists, "
                                       f"contradictory demands)",
                      "evidence_steps": []})
            diag_out.append(d)
            by_task[tid] = d
            continue
        trials = r.get("gate_trials")
        v = _stage1_classify(mech, has_expert=has_expert,
                             routed_family=routed_family, trials=trials)
        d.update({k: v[k] for k in ("class", "culprit_rule", "culprit_channel",
                                    "missing_rule", "evidence_steps",
                                    "fix_direction", "adjudicated_by")})






        if _v15a and d["class"] == "CAPABILITY":
            _violation_reclassify(d, viol)
        if not d["class"]:
            skill_text = "\n\n".join(f"[{ch}]\n{b}" for ch, b in body_texts.items())
            pending.append({
                "task_id": tid, "goal": goal, "family": fam, "mech": mech,
                "excerpt": _excerpt(conv, mech["causal_steps"] + mech["anti_steps"]),
                "skill_text": skill_text, "_diag": d, "_viol": viol,
            })
        else:
            diag_out.append(d)
            by_task[tid] = d


    if pending:
        by_fam: dict[str, list[dict]] = {}
        for c in pending:
            by_fam.setdefault(c["family"], []).append(c)
        for fam, cases in by_fam.items():
            verdicts = _llm_adjudicate(cases, cfg, fam, unbiased=unbiased_llm)
            for c in cases:
                d = c["_diag"]
                v = verdicts.get(c["task_id"])
                if v is None:


                    v = {"class": "CAPABILITY", "culprit_rule": "",
                         "missing_rule": "", "evidence_steps": [],
                         "fix_direction": "residual ambiguity: library has the "
                                          "rule, execution unclear — treated as "
                                          "capability (no edit)",
                         "adjudicated_by": "fallback"}
                d.update(v)



                if _v15a and d["class"] == "CAPABILITY":
                    _violation_reclassify(d, c.get("_viol") or {})
                diag_out.append(d)
                by_task[c["task_id"]] = d


    _req_expert = (getattr(cfg, "v10_teacher_signal", False)
                   and getattr(cfg, "capability_ledger_require_expert", True))
    for d in diag_out:
        if d["class"] == "CAPABILITY":
            if _req_expert and d["family"] not in expert_map:
                continue
            m = d["mechanical"]
            ledger[d["task_id"]] = {
                "family": d["family"], "since_epoch": ledger.get(
                    d["task_id"], {}).get("since_epoch", epoch),
                "last_epoch": epoch,
                "signature": {k: m.get(k) for k in
                              ("causal_emitted", "causal_wrong_obj",
                               "anti_emitted", "routed_id", "family")},
            }
    return diag_out


def save_diagnostics(diags: list[dict], out_dir: str,
                     name: str = "attribution.json") -> str:
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name)
    existing: list[dict] = []
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as f:
                existing = json.load(f) or []
        except Exception:  # noqa: BLE001
            existing = []
    existing.extend(diags)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)
    return p


def actionable(diags: list[dict]) -> list[dict]:
    """Diagnoses an edit can address (everything except CAPABILITY)."""
    return [d for d in diags if d.get("class") in
            ("COVERAGE", "MISGUIDE", "MISSING", "ROUTING", "BOUNDARY")]


def diagnosis_table_lines(diags: list[dict], family: str,
                          include_capability: bool = False,
                          cfg=None) -> list[str]:
    """Implementation of diagnosis table lines."""
    marks = {"COVERAGE": "无覆盖", "MISGUIDE": "技能误导", "MISSING": "技能缺步",
             "ROUTING": "路由错", "CAPABILITY": "能力/运气",
             "BOUNDARY": "措辞边界"}
    lines: list[str] = []
    if cfg is not None and getattr(cfg, "v13_failure_census", False):
        census = failure_census_line(diags, family)
        if census:
            lines.append(census)
    n = 0
    for d in diags:
        if d.get("family") != family:
            continue
        if d.get("class") == "CAPABILITY" and not include_capability:
            continue
        n += 1
        m = d.get("mechanical") or {}
        ev = f"steps={d.get('evidence_steps')}" if d.get("evidence_steps") else ""
        detail = ""
        if d["class"] == "MISGUIDE":
            detail = (f"culprit rule ({d.get('culprit_channel')}): "
                      f"\"{d.get('culprit_rule', '')[:160]}\"")
        elif d["class"] == "MISSING":
            detail = f"missing step: {d.get('missing_rule', '')[:160]}"
        elif d["class"] == "COVERAGE":
            detail = "no expert / no causal rule for this family"
        elif d["class"] == "ROUTING":
            detail = d.get("fix_direction", "")[:160]
        elif d["class"] == "BOUNDARY":
            detail = (f"boundary/{d.get('boundary_subtype', '?')}: "
                      f"predicted {d.get('qa_pred', '')!r} vs gold "
                      f"{d.get('qa_golds', [])!r} — "
                      f"{d.get('fix_direction', '')[:100]}")
        elif d["class"] == "CAPABILITY":
            detail = ("adjudicated capability gap — attempt ONE concrete "
                      "step-level rule anyway (low priority)")
        traj = ""
        acts = (m.get("causal_actions") or []) + (m.get("anti_actions") or [])
        if acts:
            traj = " | key actions: " + " ; ".join(acts[:3])
        lines.append(
            f"{n}. [{marks.get(d['class'], d['class'])}] task {d['task_id']}: "
            f"{d.get('goal', '')[:90]} | {detail}{traj} {ev}".rstrip())
        ex = str(d.get("excerpt") or "").strip()
        if ex:
            indented = "\n".join("     " + ln for ln in ex.splitlines()[:14])
            lines.append(f"   trajectory excerpt:\n{indented}")
    return lines
