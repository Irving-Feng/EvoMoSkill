"""baseline store module."""
from __future__ import annotations

import hashlib
import json
import os

_RESULT_FIELDS = ("id", "hard", "soft", "task_type", "gamefile",
                  "task_description", "routed_id", "n_turns", "violations",
                  "question", "context", "answers", "instruction",
                  "instruction_type", "answer_position", "answer_sheet",
                  "spreadsheet_path", "task", "variation")

_TASK_PAYLOAD_FIELDS = (
    "task_type", "task_description", "question", "context", "answers",
    "instruction", "instruction_type", "answer_position", "answer_sheet",
    "spreadsheet_path", "task", "variation", "gamefile",
)


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _spreadsheet_content_hash(task: dict, workbook_root: str = "") -> dict | None:
    relative = str(task.get("spreadsheet_path") or "")
    if not relative and workbook_root and task.get("id") is not None:
        relative = f"spreadsheet/{task['id']}"
    if not relative:
        return None
    path = os.path.abspath(os.path.join(workbook_root, relative))
    if os.path.isfile(path):
        return {"file": _file_sha256(path)}
    if not os.path.isdir(path):
        return {"missing": True}
    files = {}
    for directory, dirnames, filenames in os.walk(path):
        dirnames.sort()
        for name in sorted(filenames):
            item = os.path.join(directory, name)
            if os.path.isfile(item):
                files[os.path.relpath(item, path)] = _file_sha256(item)
    return {"files": files}


def task_payload_hash(task: dict, fields: list[str] | None = None,
                      workbook_root: str = "") -> str:
    fields = fields or [key for key in _TASK_PAYLOAD_FIELDS if key in task]
    payload = {key: task.get(key) for key in fields}
    if "spreadsheet_path" in fields or (workbook_root and task.get("id") is not None):
        payload["_spreadsheet_content"] = _spreadsheet_content_hash(
            task, workbook_root)
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def runtime_signature(cfg) -> str:
    """Bind memoized rollouts to the complete student/router runtime."""
    fields = (
        "bench", "target_model", "target_base_url", "optimizer_model",
        "optimizer_base_url", "gate_temperature", "max_steps",
        "target_max_tokens", "target_timeout", "enable_thinking", "seed",
        "history_length", "react_format_retries", "sb_max_turns",
        "sb_data_root", "sb_use_eval_feedback", "sw_step_limit",
        "sw_max_valid_actions", "alfworld_data", "detox_skill_text",
        "router_mode", "router_cache", "router_temperature",
        "router_min_confidence", "router_allow_abstain", "workers",
        "target_temperature", "optimizer_temperature", "optimizer_max_tokens",
        "transform_adjective_guard", "vacuum_fallback", "qa_section_inject",
        "qa_precedents", "qa_slot_first", "qa_output_checklist",
    )
    payload = {key: getattr(cfg, key, None) for key in fields}
    try:
        from skillopt.model.qwen_backend import OPTIMIZER_CONFIG, TARGET_CONFIG
        payload["target_runtime"] = {
            key: getattr(TARGET_CONFIG, key, None)
            for key in ("deployment", "base_url", "max_tokens", "temperature",
                        "enable_thinking", "timeout_seconds")}
        payload["optimizer_runtime"] = {
            key: getattr(OPTIMIZER_CONFIG, key, None)
            for key in ("deployment", "base_url", "max_tokens", "temperature",
                        "enable_thinking", "timeout_seconds")}
    except ImportError:
        pass
    payload["omit_temperature_for"] = os.environ.get(
        "QWEN_CHAT_OMIT_TEMPERATURE_FOR", "")
    payload["environment"] = {
        key: os.environ.get(key, "")
        for key in (
            "SB_CONTEXT_TOTAL", "SB_SDK_UNIFIED", "SB_LLM_RETRIES",
            "SB_LLM_TIMEOUT_SECONDS", "EVOMOSKILL_ROUTER_TIMEOUT",
            "QWEN_CHAT_TOP_LEVEL_ENABLE_THINKING",
            "QWEN_CHAT_TRANSIENT_RETRIES", "QWEN_CHAT_OMIT_TEMPERATURE_FOR",
        )
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def library_context_signature(library) -> str:
    """Bind cached outcomes to every library-derived prompt component."""
    payload = {
        "precedents": getattr(library, "precedents", {}),
        "qa_output_contract": (getattr(library, "meta", {}) or {}).get(
            "qa_output_contract", {}),
        "detox_on_inject": bool(getattr(library, "detox_on_inject", True)),
        "vacuum_fallback": (getattr(library, "meta", {}) or {}).get(
            "vacuum_fallback", {}),
        "route_cards": [
            {"id": card["id"], "route_card": card["route_card"],
             "signature": card["signature"]}
            for card in library.route_cards()],
        "assignments": (getattr(library, "assignments", [])
                        if getattr(library, "router_mode", "") == "knn" else []),
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _entry_task_matches(entry: dict, library, item: dict) -> bool:
    if entry.get("runtime_signature") != getattr(library, "runtime_signature", ""):
        return False
    if entry.get("context_signature") != library_context_signature(library):
        return False
    fields = entry.get("task_payload_fields")
    expected_fields = [key for key in _TASK_PAYLOAD_FIELDS if key in item]
    return (fields == expected_fields
            and entry.get("task_payload_hash") == task_payload_hash(
                item, fields, getattr(library, "sb_data_root", "")))


def _entry_route_matches(entry: dict, library) -> bool:
    goal = entry.get("goal_key")
    if not isinstance(goal, str) or not goal:
        return False
    raw = library.router_cache.get(goal)
    if raw is None:
        return False
    rid_now = None if raw == "none" else raw
    if rid_now != (entry.get("routed_id") or None):
        return False
    body_now = ""
    if rid_now:
        routed = library.by_id(rid_now)
        if routed is None:
            return False
        body_now = routed.content or ""
    return _hash(body_now) == (entry.get("routed_hash") or _hash(""))


def _hash(text: str | None) -> str:
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()[:12]


def goal_key(goal: str, task_id: str) -> str:
    """EXACTLY the router's cache key (router.py:36) so lookups line up with
    what actual rollouts wrote/read."""
    return (goal or "").strip().lower() or str(task_id)


class BaselineStore:
    """Dict-backed memo: task_id -> entry. Persisted at out_root/baseline/store.json."""

    def __init__(self, out_root: str):
        self.dir = os.path.join(out_root, "baseline")
        self.path = os.path.join(self.dir, "store.json")
        self.entries: dict[str, dict] = {}
        self._load()


    def _load(self) -> None:
        if os.path.exists(self.path):
            try:
                with open(self.path, encoding="utf-8") as f:
                    d = json.load(f)
                if isinstance(d, dict):
                    self.entries = d
            except Exception:
                self.entries = {}

    def save(self) -> None:
        os.makedirs(self.dir, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.entries, f, ensure_ascii=False)
        os.replace(tmp, self.path)


    def valid_for(self, library, tasks: list[dict],
                  ) -> tuple[dict[str, dict], list[dict]]:
        """Split `tasks` into (valid baselines, tasks needing a fresh run).

        valid: {task_id: result-dict} — entries provably identical in injected
        context to what the CURRENT library would do on that task.
        missing: the task items whose baseline must be (re-)run this epoch.
        """
        sh = _hash(library.shared.content)
        valid: dict[str, dict] = {}
        missing: list[dict] = []
        for it in tasks:
            tid = str(it.get("id"))
            e = self.entries.get(tid)
            if e is None or not isinstance(e.get("result"), dict):
                missing.append(it)
                continue
            if not _entry_task_matches(e, library, it):
                missing.append(it)
                continue

            if e.get("shared_hash") != sh:
                missing.append(it)
                continue




            if not _entry_route_matches(e, library):
                missing.append(it)
                continue
            valid[tid] = e["result"]
        return valid, missing


    def record_run(self, run_library, results: list[dict], epoch: int,
                   tasks: list[dict] | None = None) -> int:
        """Record a probe-pool run as baseline entries.

        ``run_library`` must be THE library object the run executed with (for the
        committed run this is the gate's candidate clone, for a backfill it is
        the frozen main library) — content hashes are taken from it, NOT from the
        post-commit library, so a partial commit that dropped a channel never
        records an entry whose hash matches a body that did not actually run.
        Entries that cannot be paired with certainty (no routed_id attached, or
        routed to an id the run library does not contain) are skipped — re-running
        a baseline next epoch is cheap, a wrong pairing is not.
        """
        sh = _hash(run_library.shared.content)
        task_by_id = {str(task.get("id") or ""): task
                      for task in (results if tasks is None else tasks)}
        n = 0
        for r in results or []:
            tid = str(r.get("id") or "")
            if not tid or "routed_id" not in r:
                continue
            rid = r.get("routed_id") or None
            body = ""
            if rid:
                rr = run_library.by_id(rid)
                if rr is None:
                    continue
                body = rr.content or ""
            source = task_by_id.get(tid)
            if source is None:
                continue
            fields = [key for key in _TASK_PAYLOAD_FIELDS if key in source]
            goal = str(r.get("task_description") or r.get("task_desc") or "")
            prev = self.entries.get(tid)
            self.entries[tid] = {
                "task_id": tid,
                "gamefile": str(r.get("gamefile") or ""),
                "goal_key": goal_key(goal, tid),
                "task_payload_fields": fields,
                "task_payload_hash": task_payload_hash(
                    source, fields, getattr(run_library, "sb_data_root", "")),
                "runtime_signature": getattr(run_library, "runtime_signature", ""),
                "context_signature": library_context_signature(run_library),
                "shared_hash": sh,
                "routed_id": rid,
                "routed_hash": _hash(body),
                "epoch": int(epoch),
                "result": {k: r.get(k) for k in _RESULT_FIELDS if k in r},
            }
            self._update_readings(prev, self.entries[tid])
            n += 1
        if n:
            self.save()
        return n


    @staticmethod
    def _mean_hard(trials: list[dict]) -> float:








        from .bench import get_bench
        key = "soft" if get_bench() == "scienceworld" else "hard"
        return (sum(float(r.get(key) or 0.0) for r in trials) / len(trials)
                if trials else 0.0)

    def _update_readings(self, prev: dict | None, entry: dict) -> None:
        """Implementation of update readings."""
        sig = (entry.get("shared_hash"), entry.get("routed_id"),
               entry.get("routed_hash"), entry.get("runtime_signature"),
               entry.get("context_signature"), entry.get("task_payload_hash"))
        readings = []
        if prev and (prev.get("shared_hash"), prev.get("routed_id"),
                     prev.get("routed_hash"), prev.get("runtime_signature"),
                     prev.get("context_signature"),
                     prev.get("task_payload_hash")) == sig:
            readings = [list(r) for r in (prev.get("readings") or [])]
        trials = entry.get("results_k") or (
            [entry["result"]] if isinstance(entry.get("result"), dict) else [])
        previous_trials = (prev or {}).get("results_k") or (
            [(prev or {})["result"]]
            if isinstance((prev or {}).get("result"), dict) else [])
        same_measurement = (
            int((prev or {}).get("epoch", -1)) == int(entry.get("epoch", 0))
            and json.dumps(previous_trials, sort_keys=True, default=str)
            == json.dumps(trials, sort_keys=True, default=str))
        if readings and readings[-1][0] == int(entry.get("epoch", 0)) \
                and same_measurement:
            entry["readings"] = readings[-12:]
            return
        readings.append([int(entry.get("epoch", 0)), self._mean_hard(trials),
                         max(1, len(trials))])
        entry["readings"] = readings[-12:]

    def anchored_readings(self, library, tasks: list[dict],
                          exclude_epoch: int | None = None
                          ) -> dict[str, list]:
        """Implementation of anchored readings."""
        sh = _hash(library.shared.content)
        out: dict[str, list] = {}
        for it in tasks:
            tid = str(it.get("id"))
            e = self.entries.get(tid)
            if not isinstance(e, dict) or not _entry_task_matches(e, library, it):
                continue
            if e.get("shared_hash") != sh:
                continue
            if not _entry_route_matches(e, library):
                continue
            pts = [(float(r[1]), int(r[2]) if len(r) > 2 else 1)
                   for r in (e.get("readings") or [])
                   if exclude_epoch is None or int(r[0]) != int(exclude_epoch)]
            if pts:
                out[tid] = pts
        return out

    def anchored_medians(self, library, tasks: list[dict],
                         exclude_epoch: int | None = None) -> dict[str, float]:
        """Implementation of anchored medians."""
        import statistics
        sh = _hash(library.shared.content)
        out: dict[str, float] = {}
        for it in tasks:
            tid = str(it.get("id"))
            e = self.entries.get(tid)
            if not isinstance(e, dict) or not _entry_task_matches(e, library, it):
                continue
            if e.get("shared_hash") != sh:
                continue
            if not _entry_route_matches(e, library):
                continue
            pts = [float(r[1]) for r in (e.get("readings") or [])
                   if exclude_epoch is None or int(r[0]) != int(exclude_epoch)]
            if pts:
                out[tid] = float(statistics.median(pts))
        return out

    def stats(self) -> dict:
        return {"n_entries": len(self.entries),
                "epochs": sorted({e.get("epoch", 0) for e in self.entries.values()})}


    def valid_for_trials(self, library, tasks: list[dict], k: int,
                         ) -> tuple[dict[str, list[dict]], list[dict]]:
        """Implementation of valid for trials."""
        if k <= 1:
            valid1, missing = self.valid_for(library, tasks)
            return {tid: [r] for tid, r in valid1.items()}, missing
        sh = _hash(library.shared.content)
        valid: dict[str, list[dict]] = {}
        missing: list[dict] = []
        for it in tasks:
            tid = str(it.get("id"))
            e = self.entries.get(tid)
            trials = e.get("results_k") if isinstance(e, dict) else None
            if not isinstance(trials, list) or len(trials) < k:
                missing.append(it)
                continue
            if not _entry_task_matches(e, library, it):
                missing.append(it)
                continue
            if e.get("shared_hash") != sh:
                missing.append(it)
                continue
            if not _entry_route_matches(e, library):
                missing.append(it)
                continue
            valid[tid] = [dict(t) for t in trials[:k]]
        return valid, missing

    def record_trials(self, run_library, trials: list[list[dict]],
                      epoch: int, tasks: list[dict] | None = None) -> int:
        """Record fresh measurements, keyed by their original task payloads.

        When ``tasks`` is a missing-task subset, cached rows in ``trials`` are
        deliberately left untouched so cache hits do not become new readings.
        """
        if not trials:
            return 0
        if len(trials) == 1:
            return self.record_run(run_library, trials[0], epoch, tasks=tasks)
        sh = _hash(run_library.shared.content)
        task_by_id = {str(task.get("id") or ""): task
                      for task in (trials[0] if tasks is None else tasks)}
        by_id: list[dict[str, dict]] = []
        for tr in trials:
            rows = tr or []
            ids = [str(r.get("id") or "") for r in rows]
            if len(set(ids)) != len(ids):
                raise ValueError("baseline trial contains duplicate task IDs")
            by_id.append({str(r.get("id") or ""): r for r in rows})
        n = 0
        for tid, r0 in by_id[0].items():
            if not tid or "routed_id" not in r0:
                continue
            if any(tid not in bi for bi in by_id[1:]):
                continue
            trial_rows = [bi[tid] for bi in by_id]
            rid = r0.get("routed_id") or None
            source = task_by_id.get(tid)
            if source is None:
                continue
            fields = [key for key in _TASK_PAYLOAD_FIELDS if key in source]
            payload_hash = task_payload_hash(
                source, fields, getattr(run_library, "sb_data_root", ""))
            rollout_fields = [key for key in _TASK_PAYLOAD_FIELDS if key in r0]
            rollout_hash = task_payload_hash(
                r0, rollout_fields, getattr(run_library, "sb_data_root", ""))
            goal = goal_key(str(r0.get("task_description")
                                or r0.get("task_desc") or ""), tid)
            if any("routed_id" not in row
                   or (row.get("routed_id") or None) != rid
                   or goal_key(str(row.get("task_description")
                                   or row.get("task_desc") or ""), tid) != goal
                   or task_payload_hash(
                       row, rollout_fields,
                       getattr(run_library, "sb_data_root", "")) != rollout_hash
                   for row in trial_rows[1:]):
                continue
            body = ""
            if rid:
                rr = run_library.by_id(rid)
                if rr is None:
                    continue
                body = rr.content or ""
            prev = self.entries.get(tid)
            self.entries[tid] = {
                "task_id": tid,
                "gamefile": str(r0.get("gamefile") or ""),
                "goal_key": goal,
                "task_payload_fields": fields,
                "task_payload_hash": payload_hash,
                "runtime_signature": getattr(run_library, "runtime_signature", ""),
                "context_signature": library_context_signature(run_library),
                "shared_hash": sh,
                "routed_id": rid,
                "routed_hash": _hash(body),
                "epoch": int(epoch),
                "result": {k: r0.get(k) for k in _RESULT_FIELDS if k in r0},
                "results_k": [
                    {k: bi[tid].get(k) for k in _RESULT_FIELDS if k in bi[tid]}
                    for bi in by_id],
            }
            self._update_readings(prev, self.entries[tid])
            n += 1
        if n:
            self.save()
        return n
