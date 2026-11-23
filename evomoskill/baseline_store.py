"""baseline store module."""
from __future__ import annotations

import hashlib
import json
import os

_RESULT_FIELDS = ("id", "hard", "soft", "task_type", "gamefile",
                  "task_description", "routed_id", "n_turns", "violations")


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

            if e.get("shared_hash") != sh:
                missing.append(it)
                continue




            gk = e.get("goal_key") or goal_key(
                str(it.get("task_description") or it.get("task_desc") or ""), tid)
            raw = library.router_cache.get(gk, None)
            if raw is None:
                missing.append(it)
                continue
            rid_now = None if raw == "none" else raw
            if rid_now != (e.get("routed_id") or None):
                missing.append(it)
                continue



            body_now = ""
            if rid_now:
                r = library.by_id(rid_now)
                if r is None:
                    missing.append(it)
                    continue
                body_now = r.content or ""
            if _hash(body_now) != (e.get("routed_hash") or _hash("")):
                missing.append(it)
                continue
            valid[tid] = e["result"]
        return valid, missing


    def record_run(self, run_library, results: list[dict], epoch: int) -> int:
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
            goal = str(r.get("task_description") or "")
            prev = self.entries.get(tid)
            self.entries[tid] = {
                "task_id": tid,
                "gamefile": str(r.get("gamefile") or ""),
                "goal_key": goal_key(goal, tid),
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
               entry.get("routed_hash"))
        readings = []
        if prev and (prev.get("shared_hash"), prev.get("routed_id"),
                     prev.get("routed_hash")) == sig:
            readings = [list(r) for r in (prev.get("readings") or [])]
        trials = entry.get("results_k") or (
            [entry["result"]] if isinstance(entry.get("result"), dict) else [])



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
            if not isinstance(e, dict):
                continue
            if e.get("shared_hash") != sh:
                continue
            gk = e.get("goal_key") or goal_key(
                str(it.get("task_description") or it.get("task_desc") or ""), tid)
            raw = library.router_cache.get(gk, None)
            if raw is None:
                continue
            rid_now = None if raw == "none" else raw
            if rid_now != (e.get("routed_id") or None):
                continue
            body_now = ""
            if rid_now:
                r = library.by_id(rid_now)
                if r is None:
                    continue
                body_now = r.content or ""
            if _hash(body_now) != (e.get("routed_hash") or _hash("")):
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
            if not isinstance(e, dict):
                continue
            if e.get("shared_hash") != sh:
                continue
            gk = e.get("goal_key") or goal_key(
                str(it.get("task_description") or it.get("task_desc") or ""), tid)
            raw = library.router_cache.get(gk, None)
            if raw is None:
                continue
            rid_now = None if raw == "none" else raw
            if rid_now != (e.get("routed_id") or None):
                continue
            body_now = ""
            if rid_now:
                r = library.by_id(rid_now)
                if r is None:
                    continue
                body_now = r.content or ""
            if _hash(body_now) != (e.get("routed_hash") or _hash("")):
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
            if e.get("shared_hash") != sh:
                missing.append(it)
                continue
            gk = e.get("goal_key") or goal_key(
                str(it.get("task_description") or it.get("task_desc") or ""), tid)
            raw = library.router_cache.get(gk, None)
            if raw is None:
                missing.append(it)
                continue
            rid_now = None if raw == "none" else raw
            if rid_now != (e.get("routed_id") or None):
                missing.append(it)
                continue
            body_now = ""
            if rid_now:
                r = library.by_id(rid_now)
                if r is None:
                    missing.append(it)
                    continue
                body_now = r.content or ""
            if _hash(body_now) != (e.get("routed_hash") or _hash("")):
                missing.append(it)
                continue
            valid[tid] = [dict(t) for t in trials[:k]]
        return valid, missing

    def record_trials(self, run_library, trials: list[list[dict]],
                      epoch: int) -> int:
        """Implementation of record trials."""
        if not trials:
            return 0
        if len(trials) == 1:
            return self.record_run(run_library, trials[0], epoch)
        sh = _hash(run_library.shared.content)
        by_id: list[dict[str, dict]] = []
        for tr in trials:
            by_id.append({str(r.get("id")): r for r in tr or []})
        n = 0
        for tid, r0 in by_id[0].items():
            if not tid or "routed_id" not in r0:
                continue
            if any(tid not in bi for bi in by_id[1:]):
                continue
            rid = r0.get("routed_id") or None
            body = ""
            if rid:
                rr = run_library.by_id(rid)
                if rr is None:
                    continue
                body = rr.content or ""
            goal = str(r0.get("task_description") or "")
            prev = self.entries.get(tid)
            self.entries[tid] = {
                "task_id": tid,
                "gamefile": str(r0.get("gamefile") or ""),
                "goal_key": goal_key(goal, tid),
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
