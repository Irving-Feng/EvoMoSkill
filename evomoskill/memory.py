"""EvoMoSkill runtime utilities."""
from __future__ import annotations

import json
import os
import re
from collections import Counter


def _norm_key(text: str, limit: int = 80) -> str:
    """Normalize a lesson/pattern text to a stable key for de-dup counting.

    Lowercase, strip non-alphanumeric (keep words), take the first few tokens.
    Two lessons worded differently but about the same failure (e.g. "revisits
    the same cabinet" / "student re-searches an already-checked receptacle")
    won't collide — that's fine; we only need coarse recurrence, and the
    aggregator LLM does the real semantic matching. This key just gives a cheap
    structural count for LLM-guided aggregation to build on.
    """
    t = re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower())
    toks = [w for w in t.split() if len(w) > 3]
    return " ".join(toks[:6])










_SHORT_TID_RE = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*-\d+\b")




_NUMBERED_FIXTURE_RE = re.compile(
    r"\b((?!lost|won|of|step|steps|over|under|top|bar|best|net|cap|max|min|"
    r"per|all|any|the|and|for|with|epoch|trials?|tasks?|pool|arm|last|first)"
    r"[a-z]{3,}) \d+\b")


def _scrub_task_ids(text: str) -> str:
    """Strip task-identifying tokens from teacher-facing feedback text:
    short-tid shapes ('CD-None-DiningTable-311') and numbered fixture
    mentions ('go to microwave 1' → 'go to microwave N')."""
    if not text:
        return text
    t = _SHORT_TID_RE.sub("[task]", str(text))
    t = _NUMBERED_FIXTURE_RE.sub(r"\1 N", t)
    return t


def _fixed_bucket(entry: str) -> str:
    """fixed side: bucket by the base-side diagnosis class ('(was: CLS)')."""
    m = re.search(r"\(was:\s*([A-Za-z_]+)", str(entry))
    return m.group(1).upper() if m else "other"


def _regressed_bucket(entry: str) -> str:
    """regressed side: bucket by the mechanical cause signature
    (never-trajectory / loop-revisit / long-wander / late-failure)."""
    s = str(entry)
    if "no-trajectory" in s:
        return "no_trajectory"
    if "no-action" in s:
        return "no_action"
    if "loop(" in s:
        return "loop_revisit"
    m = re.search(r"steps=(\d+)", s)
    if m and int(m.group(1)) >= 35:
        return "long_wander"
    return "late_failure"


def _deidentify_flip_detail(fd: dict) -> dict:
    """Implementation of deidentify flip detail."""
    out: dict = {}
    fx = [_fixed_bucket(e) for e in (fd.get("fixed") or [])]
    rg = [_regressed_bucket(e) for e in (fd.get("regressed") or [])]
    if fx:
        out["fixed_counts"] = dict(Counter(fx))
    if rg:
        out["regressed_counts"] = dict(Counter(rg))
    return out














_FIXTURE_CLASSES = {
    "countertop", "diningtable", "stoveburner", "fridge", "microwave",
    "sinkbasin", "cabinet", "drawer", "shelf", "dresser", "sidetable",
    "desk", "sofa", "armchair", "coffeemachine", "toaster", "garbagecan",
    "bathtubbasin", "toilet", "safe", "bed", "bookshelf",
    "closet", "ottoman", "footstool", "laundryhamper", "towelholder",
    "toiletpaperhanger", "cart", "floorlamp",
}
_SAFE_VERBS = {
    "go", "take", "put", "open", "close", "clean", "heat", "cool",
    "examine", "use", "toggle", "look", "inventory", "pick", "slice",
}
_ROLE_STOPWORDS = {
    "the", "a", "an", "from", "in", "on", "to", "with", "and", "of",
    "at", "it", "then", "after", "before", "once", "back", "up",
}


_SAFE_FEEDBACK_TOKENS = (
    _FIXTURE_CLASSES | _SAFE_VERBS | _ROLE_STOPWORDS | {
        "target", "object", "destination", "receptacle", "tasks", "task",
        "student", "repeated", "times", "within", "single", "episodes",
        "episode", "revisit", "loop", "no", "progress", "ran", "steps",
        "step", "without", "completing", "complete", "long", "wandering",
        "search", "family", "causal", "action", "was", "never", "executed",
        "fired", "but", "still", "failed", "post", "placement", "exit",
        "problem", "behavior", "evidence", "de", "identified", "empty",
        "handed", "shuttled", "between", "holding", "carried", "carrying",
        "wrong", "fixture", "class", "appliance", "moved", "moving",


        "fixed", "regressed", "must", "stay", "winning", "late", "failure",
        "trajectory", "wander", "screen", "won", "lost", "other", "bucket",
    }
)


def _role_map_action(action: str) -> str:
    """Deterministic role mapping: keep the verb and fixture CLASS names;
    every other content token becomes a role word; instance numbers are
    stripped. 'take mug 1 from countertop 2' →
    'take the target object from countertop'."""
    a = re.sub(r"\s+\d+\b", "", str(action).lower().strip())
    out: list[str] = []
    for t in a.split():
        if t in _SAFE_VERBS or t in _FIXTURE_CLASSES or t in _ROLE_STOPWORDS:
            out.append(t)
        elif re.fullmatch(r"[a-z]+", t):
            out.append("the target object")


    dedup: list[str] = []
    for t in out:
        if t == "the target object" and dedup and \
                dedup[-1] == "the target object":
            continue
        dedup.append(t)
    return " ".join(dedup)


def _behavior_sig(entry: str) -> "tuple | None":
    """Parse one regressed detail entry ('TID (last=..; steps=N; loop(..×M))')
    into (kind, key, rendered-sentence-fragment). None = no usable behavior."""
    s = str(entry)
    if "no-trajectory" in s or "no-action" in s:
        return ("no_action", "no_action",
                "the family causal action was never executed")
    m = re.search(r"loop\((.+?)×(\d+)\)", s)
    steps_m = re.search(r"steps=(\d+)", s)
    steps = int(steps_m.group(1)) if steps_m else 0
    if m:
        act = _role_map_action(m.group(1))
        return ("loop", f"loop:{act}",
                f"the student repeated '{act}' {m.group(2)}+ times within "
                f"single episodes — a revisit loop with no progress")
    if steps >= 35:
        return ("long_wander", "long_wander",
                f"episodes ran {steps}+ steps without completing — long "
                f"wandering / search loop")
    return ("late_failure", "late_failure",
            "the causal action fired but the episode still failed — a "
            "post-causal placement or exit problem")


def behavior_leak_scan(text: str) -> str:
    """Whitelist leak scan for behavior feedback. Returns a hit description,
    '' when clean. Three checks: short-tid shape, numbered fixture, and any
    alphabetic token outside the safe-vocabulary set (object names, scene
    specifics, and anything the mapper failed to role-map all die here)."""
    t = str(text or "")
    m = _SHORT_TID_RE.search(t)
    if m:
        return f"task-id leak: {m.group(0)}"
    m = _NUMBERED_FIXTURE_RE.search(t)
    if m:
        return f"numbered-fixture leak: {m.group(0)}"
    for tok in re.findall(r"[a-z]+", t.lower()):
        if tok not in _SAFE_FEEDBACK_TOKENS:
            return f"off-whitelist token: {tok}"
    return ""


def _behavioral_notes(regressed: "list[str]", min_tasks: int = 2,
                      max_notes: int = 4) -> "list[str]":
    """Aggregate role-mapped behavior sentences over the regressed entries.
    A pattern enters feedback only when it spans >= min_tasks DISTINCT tasks
    (the entries' tid prefixes). Every emitted sentence passes the whitelist
    leak scan; a contaminated sentence is dropped, not scrubbed-and-kept."""
    groups: dict[tuple, dict] = {}
    for e in regressed or []:
        sig = _behavior_sig(e)
        if not sig:
            continue
        kind, key, frag = sig
        tid = str(e).split("(", 1)[0].strip()
        g = groups.setdefault((kind, key), {"frag": frag, "tids": set()})
        g["tids"].add(tid)
    notes: list[str] = []

    for (kind, key), g in sorted(groups.items(),
                                 key=lambda kv: -len(kv[1]["tids"])):
        n = len(g["tids"])
        if n < max(1, int(min_tasks)):
            continue
        note = f"{n} tasks: {g['frag']}"
        if behavior_leak_scan(note):
            continue
        notes.append(note)
        if len(notes) >= max_notes:
            break
    return notes


def render_flip_lines(fd: dict, *, v11: bool, max_items: int = 3) -> list[str]:
    """Implementation of render flip lines."""
    lines: list[str] = []
    if not fd:
        return lines
    if fd.get("fixed_counts") or fd.get("regressed_counts"):
        fc = fd.get("fixed_counts") or {}
        rc = fd.get("regressed_counts") or {}
        if fc:
            lines.append("    fixed: " + ", ".join(
                f"{n}× {k}" for k, n in sorted(fc.items())))
        if rc:
            lines.append("    REGRESSED (must stay winning): " + ", ".join(
                f"{n}× {k}" for k, n in sorted(rc.items())))


        bn = [str(x) for x in (fd.get("behavior_notes") or [])][:4]
        if bn:
            lines.append("    behavior evidence (de-identified):")
            lines.extend(f"      - {n}" for n in bn)
        return lines
    fx = [str(x) for x in (fd.get("fixed") or [])][:max_items]
    rg = [str(x) for x in (fd.get("regressed") or [])][:max_items]
    if v11:
        fx = [_scrub_task_ids(x) for x in fx]
        rg = [_scrub_task_ids(x) for x in rg]
    if fx:
        lines.append("    fixed: " + ", ".join(fx))
    if rg:
        lines.append("    REGRESSED (must stay winning): " + ", ".join(rg))
    return lines


class CrossEpochMemory:
    def __init__(self, path: str, max_rejected: int = 12, max_patterns: int = 40,
                 v10: bool = False, v11: bool = False,
                 v12: bool = False, v12_min_tasks: int = 2):
        self.path = path
        self.max_rejected = max_rejected
        self.max_patterns = max_patterns



        self._v10 = bool(v10)




        self._v11 = bool(v11)



        self._v12 = bool(v12)
        self._v12_min_tasks = max(1, int(v12_min_tasks))
        self.failure_patterns: dict[str, dict] = {}
        self.rejected_candidates: list[dict] = []
        self.accepted_history: list[dict] = []




        self.capability_ledger: dict[str, dict] = {}






        self.capability_fuse: dict[str, dict] = {}



        self.wip_bases: dict[str, dict] = {}
        self.load()


    def load(self) -> None:
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, encoding="utf-8") as f:
                d = json.load(f) or {}
            self.failure_patterns = d.get("failure_patterns", {}) or {}
            self.rejected_candidates = d.get("rejected_candidates", []) or []
            self.accepted_history = d.get("accepted_history", []) or []
            self.capability_ledger = d.get("capability_ledger", {}) or {}
            self.capability_fuse = d.get("capability_fuse", {}) or {}
            self.wip_bases = d.get("wip_bases", {}) or {}




            for rec in self.failure_patterns.values():
                tt = rec.get("task_types")
                if isinstance(tt, list):
                    rec["task_types"] = set(tt)
                elif tt is None:
                    rec["task_types"] = set()
        except Exception:
            pass

    def observe_lessons(self, lessons: list[dict], epoch: int) -> None:
        """Accumulate per-lesson failure patterns (normalized-key recurrence)."""
        for l in lessons:
            key = _norm_key(l.get("text", ""))
            if not key:
                continue
            tt = str(l.get("source_task_type") or "?").split("__")[-1] or "?"
            rec = self.failure_patterns.setdefault(
                key, {"count": 0, "last_epoch": 0, "task_types": set(), "sample": ""})
            rec["count"] += 1
            rec["last_epoch"] = epoch

            if not isinstance(rec["task_types"], set):
                rec["task_types"] = set(rec["task_types"] or [])
            rec["task_types"].add(tt)
            if not rec["sample"]:
                rec["sample"] = (l.get("text", "") or "")[:160]

    def record_decision(self, *, accepted: bool, pkg: dict, gate_report: dict | None,
                        epoch: int, channel_paths: dict | None = None,
                        reason_override: str | None = None) -> None:
        """Implementation of record decision."""
        whole = (gate_report or {}).get("whole", {}) or {}
        delta = whole.get("delta_mean", 0.0)
        reason = reason_override or self._reject_reason(gate_report)
        paths = channel_paths or {}
        channels = []
        if pkg.get("shared"):
            channels.append({"channel": "shared",
                              "summary": pkg["shared"].get("change_summary", []),
                              "body_path": paths.get("shared", "")})
        for rid, c in pkg.get("routed", {}).items():
            channels.append({"channel": f"routed:{rid}",
                             "summary": c.get("change_summary", []),
                             "body_path": paths.get(f"routed:{rid}", "")})
        for nc in pkg.get("new", []) or []:
            fam = str((nc or {}).get("family") or "")
            channels.append({"channel": f"new:{fam or 'expert'}",
                             "summary": nc.get("change_summary", []),
                             "body_path": paths.get(f"new:{fam}", "")})
        entry = {"epoch": epoch, "channels": channels,
                  "delta_mean": round(delta, 4),
                  "reason": reason if not accepted else "accepted"}




        vr = whole.get("v5_ratchet") or {}
        if self._v10 and not vr:



            vr = whole.get("v5_shared_ratchet") or {}
        fd = {}
        if vr.get("fixed_detail"):
            fd["fixed"] = list(vr["fixed_detail"])[:8]
        if vr.get("regressed_detail"):
            fd["regressed"] = list(vr["regressed_detail"])[:8]
        if fd and self._v11:





            _raw_reg = list(fd.get("regressed") or [])
            fd = _deidentify_flip_detail(fd)
            if self._v12 and _raw_reg:
                _notes = _behavioral_notes(_raw_reg, self._v12_min_tasks)
                if _notes:
                    fd["behavior_notes"] = _notes
        if fd:
            entry["flip_detail"] = fd
        if accepted:
            self.accepted_history.append(entry)
            self.accepted_history = self.accepted_history[-12:]
        else:
            self.rejected_candidates.append(entry)
            self.rejected_candidates = self.rejected_candidates[-self.max_rejected:]

    def record_screen_rejection(self, *, family: str, epoch: int,
                                lane_channel: str, best: float, bar: float,
                                per_task: list[dict],
                                body_path: str = "",
                                summary: list | None = None) -> None:
        """Implementation of record screen rejection."""
        lost = [p for p in per_task if p.get("cand", 0) < p.get("base", 0)]
        won = [p for p in per_task if p.get("cand", 0) > p.get("base", 0)]
        cause = (f"screen: best {best:g} vs bar {bar:g} — lost "
                 f"{len(lost)}, won {len(won)} of {len(per_task)} pool tasks")
        fd: dict = {}
        if won:
            fd["fixed"] = [f"{p['task_id']} (screen arm)" for p in won[:8]]
        if lost:
            fd["regressed"] = [f"{p['task_id']} (screen arm)" for p in lost[:8]]
        if fd and self._v11:


            fd = {"fixed_counts": {"screen_won": len(won)},
                  "regressed_counts": {"screen_lost": len(lost)}}
        entry = {"epoch": epoch,
                 "channels": [{"channel": f"screen:{family}",
                               "summary": list(summary or [])[:3],
                               "body_path": body_path},
                              {"channel": lane_channel,
                               "summary": list(summary or [])[:3],
                               "body_path": body_path}],
                 "delta_mean": 0.0, "reason": "screen_block",
                 "screen_cause": cause}
        if fd:
            entry["flip_detail"] = fd
        self.rejected_candidates.append(entry)
        self.rejected_candidates = self.rejected_candidates[-self.max_rejected:]

    def record_generation_refusal(self, *, channel: str, reason: str,
                                  detail: str = "",
                                  epoch: "int | None" = None) -> None:
        """Implementation of record generation refusal."""
        self.rejected_candidates.append(
            {"epoch": epoch if epoch is not None else "?",
             "channels": [{"channel": channel, "summary": [], "body_path": ""}],
             "delta_mean": 0.0, "reason": reason,
             "screen_cause": detail})
        self.rejected_candidates = self.rejected_candidates[-self.max_rejected:]

    @staticmethod
    def _reject_reason(gate_report: dict | None) -> str:
        if not gate_report:
            return "unknown"
        w = gate_report.get("whole", {}) or {}
        if not w.get("net_positive", False):
            return "net_non_positive"
        if not w.get("hard_ok", True):
            return "hard_regression"
        if not w.get("routable_ok", True):
            return "not_routable"
        neg = w.get("neg_xfer", 0)
        if neg and neg > w.get("neg_xfer_cap", 3):
            return f"neg_xfer={neg}"
        return "lcb_or_other"


    def recurring_patterns_block(self, *, min_count: int = 2, limit: int = 10) -> str:
        """For the analyzer/aggregator: patterns that recurred across ≥2 lessons."""
        recs = [r for r in self.failure_patterns.values() if r["count"] >= min_count]
        if not recs:
            return ""
        recs.sort(key=lambda r: -r["count"])
        lines = []
        for r in recs[:limit]:
            tts = sorted(r["task_types"]) if isinstance(r["task_types"], set) else list(r["task_types"])
            lines.append(f"- [recurred {r['count']}× across {','.join(tts)}, "
                         f"last e{r['last_epoch']}] {r['sample']}")
        return "\n".join(lines)

    def rejected_block(self, *, limit: int = 6) -> str:
        """For teach: recently-rejected candidate approaches (mutate, don't repeat)."""
        if not self.rejected_candidates:
            return ""
        lines = []
        for e in self.rejected_candidates[-limit:]:
            chans = ", ".join(c["channel"] for c in e.get("channels", [])) or "?"
            line = (f"- [e{e['epoch']}, {e['reason']}, Δ={e['delta_mean']}] "
                    f"channels={chans}")



            if self._v10 and e.get("screen_cause"):
                line += f" — {e['screen_cause']}"
            lines.append(line)
            if self._v10:
                fd = e.get("flip_detail") or {}
                lines.extend(render_flip_lines(fd, v11=self._v11))
        out = "\n".join(lines)
        return _scrub_task_ids(out) if self._v11 else out

    def accepted_block(self, *, limit: int = 6) -> str:
        """For teach: confirmed wins to build on."""
        if not self.accepted_history:
            return ""
        lines = []
        for e in self.accepted_history[-limit:]:
            chans = ", ".join(c["channel"] for c in e.get("channels", [])) or "?"
            lines.append(f"- [e{e['epoch']}, accepted, Δ={e['delta_mean']}] channels={chans}")
        return "\n".join(lines)

    def teach_memory_block(self) -> str:
        """The full Cross-Epoch Memory block injected into teach prompts."""
        parts = []
        rp = self.recurring_patterns_block()
        if rp:
            parts.append("### Recurring failure patterns (do NOT re-derive these; address them):\n" + rp)
        rj = self.rejected_block()
        if rj:
            parts.append("### Recently-rejected approaches (mutate, do NOT repeat):\n" + rj)
        ac = self.accepted_block()
        if ac:
            parts.append("### Confirmed wins (build on these):\n" + ac)
        return "\n\n".join(parts)


    def set_wip_base(self, channel: str, entry: dict) -> None:
        self.wip_bases[channel] = entry

    def get_wip_base(self, channel: str) -> dict | None:
        return self.wip_bases.get(channel)

    def clear_wip_base(self, channel: str) -> None:
        self.wip_bases.pop(channel, None)

    def recent_rejected_for_channel(self, channel: str, limit: int = 3) -> list[dict]:
        """Most recent rejected entries touching this channel (for the
        anti-repetition guard)."""
        out: list[dict] = []
        for e in reversed(self.rejected_candidates):
            for c in e.get("channels", []):
                if c.get("channel") == channel:
                    out.append({**e, "channel_summary": c.get("summary", []),
                                "body_path": c.get("body_path", "")})
                    break
            if len(out) >= limit:
                break
        return out

    def serialize_for_save(self) -> dict:
        """failure_patterns has sets → json needs lists."""
        out_pats = {}
        for k, r in self.failure_patterns.items():
            out_pats[k] = {
                "count": r["count"], "last_epoch": r["last_epoch"],
                "task_types": sorted(r["task_types"]) if isinstance(r["task_types"], set) else r["task_types"],
                "sample": r["sample"],
            }
        return {"failure_patterns": out_pats,
                "rejected_candidates": self.rejected_candidates,
                "accepted_history": self.accepted_history,
                "capability_ledger": self.capability_ledger,
                "capability_fuse": self.capability_fuse,
                "wip_bases": self.wip_bases}

    def _save_compat(self) -> None:
        """Save using list-serialized patterns (sets aren't JSON-serializable)."""
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        try:
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(self.serialize_for_save(), f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def save(self) -> None:  # noqa: D401 — override above is the real impl
        self._save_compat()
