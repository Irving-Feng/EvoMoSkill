"""EvoMoSkill trainer — frozen-snapshot mini-epoch Route-Teach loop (§5, §6, §7).

Per mini-epoch:
  1. Freeze L^(e) + router.
  2. Channel-Cycle sample (cold-start coverage if the library is empty).
  3. Student rollout on the discovery batch with the frozen library.
  4. Analyzer → free-form lesson hypotheses (teacher signal + counterexamples).
  5. Route → tentative lesson→channel assignment.
  6. Teach → one candidate body per touched channel (+ ≤1 NEW).
  7. Gate → source-isolated LCB + whole-library checks; atomic commit / rollback.
  8. Periodic whole-lib audit → structural operators (promote/demote/merge/split/retire).
  9. Compute per-channel residuals for the next epoch's b_k budget.

Resumable: the library and history are persisted after every epoch.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import time

from skillopt.utils import compute_score

from .aggregator import aggregate, aggregate_cold_start, forced_checkup_brief
from .analyzer import analyze_batch, analyze_robustness
from .assignment import assign_lessons
from .baseline_store import runtime_signature, task_payload_hash
from .config import EvoMoSkillConfig
from .data_integrity import assert_disjoint_splits, items_sha256, load_items
from .gate import evaluate_candidate
from .library import Evidence, SkillLibrary, atomic_write_json, fsync_directory
from .memory import CrossEpochMemory
from .operators import apply_nominations, run_audit
from .rollout import student_rollout, teacher_rollout
from .router import Router
from .sampler import channel_cycle_sample, coverage_cold_start
from .teacher import teach


def _ratchet_msf_kwargs(cfg) -> dict:
    """Ratchet msf kwargs."""
    out: dict = {}
    msf = int(getattr(cfg, "ratchet_min_stable_fix", 0) or 0)
    if msf > 0:
        out["min_stable_fix"] = msf
    if getattr(cfg, "qa_margin_gate", False):
        out["qa_sign_min"] = float(getattr(cfg, "qa_gate_sign_min", 0.8) or 0.8)
        out["qa_max_stable_reg"] = int(getattr(cfg, "qa_gate_max_stable_reg", 1)
                                       or 0)
    if getattr(cfg, "qa_paired_flip_gate", False):


        out["qa_flip_min_net"] = int(getattr(cfg, "qa_flip_min_net", 1) or 0)
        out["qa_flip_max_harm"] = int(getattr(cfg, "qa_flip_max_harm", 2) or 0)



        out["qa_flip_ratio_cfg"] = cfg
    return out


def _qa_success_examples(results: list[dict], limit_per_fam: int = 4
                         ) -> dict[str, list[dict]]:
    """Implementation of qa success examples."""
    from .sampler import _norm_family
    out: dict[str, list[dict]] = {}
    for r in results or []:
        try:
            em = float(r.get("em", r.get("hard", 0)) or 0)
        except (TypeError, ValueError):
            continue
        if em < 1:
            continue
        fam = _norm_family(str(r.get("task_type") or ""))
        if not fam:
            continue
        bucket = out.setdefault(fam, [])
        if len(bucket) >= limit_per_fam:
            continue
        q = str(r.get("question") or r.get("task_description") or "")[:160]
        a = str(r.get("predicted_answer") or "")[:80]
        if q and a:
            bucket.append({"question": q, "answer": a})
    return out



def _short_tid(tid: str) -> str:
    """Implementation of short tid."""
    parts = str(tid).split("__")
    core = parts[2] if len(parts) >= 3 else str(tid)
    for pref in ("pick_and_place_simple-", "pick_and_place-",
                 "pick_two_obj_and_place-", "look_at_obj_in_light-",
                 "pick_heat_then_place_in_recep-",
                 "pick_cool_then_place_in_recep-",
                 "pick_clean_then_place_in_recep-"):
        if core.startswith(pref):
            core = core[len(pref):]
            break
    return core


def _traj_cause_signature(conv_path: str) -> str:
    """Traj cause signature."""
    import re
    try:
        with open(conv_path, encoding="utf-8") as f:
            conv = json.load(f) or []
    except Exception:  # noqa: BLE001
        return "no-trajectory"
    acts: list[str] = []
    for m in conv:
        if not isinstance(m, dict):
            continue
        a = str(m.get("action") or "").strip()
        if a:
            acts.append(" ".join(a.split())[:60])
            continue
        if str(m.get("role")) == "assistant":
            for a in re.findall(r"<action>\s*(.*?)\s*</action>",
                                str(m.get("content") or ""), re.S):
                acts.append(" ".join(a.split())[:60])
    if not acts:
        return "no-action"
    from collections import Counter
    top, topn = Counter(acts).most_common(1)[0]
    sig = f"last={acts[-1][:48]}; steps={len(acts)}"
    if topn >= 5:
        sig += f"; loop({top[:32]}×{topn})"
    return sig


def _no_cand_reason(pkg: dict) -> str:
    """Implementation of no cand reason."""
    ts = (pkg or {}).get("_stats") or {}
    if ts.get("crashed"):
        return f"teach CRASHED ×{ts['crashed']} — see [teach] CRASH lines above"
    if ts.get("jobs"):
        return f"teacher refused all {ts['jobs']} draft(s)"
    return "teach returned nothing"


def _same_result_pool(results: list[dict] | None, items: list[dict]) -> bool:
    if results is None or len(results) != len(items):
        return False
    result_ids = [str(result.get("id") or "") for result in results]
    item_ids = [str(item.get("id") or "") for item in items]
    return (len(set(result_ids)) == len(result_ids)
            and len(set(item_ids)) == len(item_ids)
            and set(result_ids) == set(item_ids))


def _canonical_sha256(value) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


_RESUME_VOLATILE_FIELDS = {
    "out_root", "num_epochs", "max_api_workers", "analyst_workers",
    "target_api_key", "optimizer_api_key", "early_stop_patience",
    "zero_growth_patience", "attr_stop_patience",
}
_CALIBRATION_OWNED_FIELDS = {
    "gate_trials_k", "gate_temperature", "tau_family", "rho_family",
    "tau_global", "rho_global", "ratchet_tau_override",
}
_EXTERNAL_INPUT_FIELDS = (
    "sb_seed_manual", "sb_seed_playoff_manual", "sb_template_bank",
    "v14_search_priors_path",
)


def _workbook_signature(cfg, items: list[dict]) -> str | None:
    if getattr(cfg, "bench", "") != "spreadsheetbench":
        return None
    root = str(getattr(cfg, "sb_data_root", "") or "")
    return _canonical_sha256([
        task_payload_hash(item, workbook_root=root) for item in items
    ])


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ood_probe_path(cfg) -> str:
    if getattr(cfg, "holdout_split_dir", ""):
        return os.path.join(os.path.abspath(os.path.expanduser(
            cfg.holdout_split_dir)), "test", "items.json")
    candidates = []
    if cfg.split_dir:
        candidates.append(os.path.join(os.path.dirname(
            os.path.abspath(cfg.split_dir)), "alfworld_skilldelta_holdout"))
    if getattr(cfg, "skillopt_dir", ""):
        candidates.append(os.path.join(cfg.skillopt_dir, "data", "manifests",
                                       "alfworld_skilldelta_holdout"))
    for candidate in candidates:
        path = os.path.join(candidate, "test", "items.json")
        if os.path.isfile(path):
            return path
    return os.path.join(candidates[0] if candidates else
                        "alfworld_skilldelta_holdout", "test", "items.json")


def _training_compatibility_payload(cfg, train_items: list[dict],
                                    val_items: list[dict]) -> dict:
    """Describe inputs that must not silently change underneath a resume."""
    values = {}
    calibrated = bool(getattr(cfg, "p34_gate", False)
                      and getattr(cfg, "gate_calibrate", False))
    volatile = _RESUME_VOLATILE_FIELDS | (
        _CALIBRATION_OWNED_FIELDS if calibrated else set())
    for key, value in cfg.to_dict().items():
        if key in volatile:
            continue
        if value and (key.endswith("_dir") or key.endswith("_data")
                      or key.endswith("_root")):
            value = os.path.abspath(os.path.expanduser(str(value)))
        values[key] = value
    external_inputs = {}
    for key in _EXTERNAL_INPUT_FIELDS:
        path = str(getattr(cfg, key, "") or "")
        if path:
            external_inputs[key] = _file_sha256(os.path.abspath(
                os.path.expanduser(path)))
    holdout = None
    if getattr(cfg, "ood_probe", False):
        path = _ood_probe_path(cfg)
        holdout = items_sha256(load_items(os.path.dirname(os.path.dirname(path)),
                                          "test"))
    return {
        "config": values,
        "runtime_signature": runtime_signature(cfg),
        "external_input_sha256": external_inputs,
        "holdout_sha256": holdout,
        "train_sha256": items_sha256(train_items),
        "validation_sha256": items_sha256(val_items),
        "train_workbook_sha256": _workbook_signature(cfg, train_items),
        "validation_workbook_sha256": _workbook_signature(cfg, val_items),
    }


def _training_compatibility_signature(cfg, train_items: list[dict],
                                      val_items: list[dict]) -> str:
    return _canonical_sha256(
        _training_compatibility_payload(cfg, train_items, val_items))


class EvoMoSkillTrainer:
    def __init__(self, cfg: EvoMoSkillConfig, train_items: list[dict],
                 val_items: list[dict] | None = None):
        self.cfg = cfg
        self.train_items = train_items
        self.val_items = val_items or []
        assert_disjoint_splits((("train", self.train_items),
                                ("validation", self.val_items)))
        if (getattr(cfg, "ood_probe", False)
                and str(getattr(cfg, "ood_probe_source", "holdout_split") or "")
                != "holdout_split"):
            raise ValueError(
                "ood_probe_source must be 'holdout_split'; legacy modes "
                "can read the final test split and are forbidden during training")
        if cfg.split_dir:
            split_root = os.path.abspath(os.path.expanduser(cfg.split_dir))
            if os.path.isfile(os.path.join(split_root, "test", "items.json")):
                assert_disjoint_splits((
                    ("train", self.train_items),
                    ("validation", self.val_items),
                    ("final_test", load_items(split_root, "test")),
                ))
        os.makedirs(cfg.out_root, exist_ok=True)
        kmax = cfg.kmax_bound(len(train_items))
        # Recovery must not depend on a live index that the interrupted epoch
        # may have damaged or may never have created.
        self._recover_interrupted_epoch()
        resume = os.path.isfile(os.path.join(cfg.out_root, "library.json"))
        self.library = SkillLibrary.load_or_init(cfg.out_root, kmax,
                                                 m_birth=cfg.m_birth, m_gate=cfg.m_gate)
        if resume:
            actual = (self.library.kmax, self.library.m_birth, self.library.m_gate)
            expected = (kmax, int(cfg.m_birth), int(cfg.m_gate))
            if actual != expected:
                raise ValueError(
                    "incompatible resume: saved library capacity/birth/gate "
                    f"{actual} does not match current training configuration "
                    f"{expected}; use the original training population and "
                    "settings, or choose a fresh out_root")

        self.training_signature = _training_compatibility_signature(
            cfg, self.train_items, self.val_items)
        if resume:
            self._validate_resume_config()
            completed = int(self.library.meta.get("epochs_completed", 0) or 0)
            needs_calibration = bool(
                completed > 0 and self.train_items and self.val_items
                and getattr(cfg, "p34_gate", False)
                and getattr(cfg, "gate_calibrate", False))
            if needs_calibration and not os.path.isfile(
                    os.path.join(cfg.out_root, "calibration.json")):
                raise ValueError(
                    "incompatible resume: calibration.json is missing for a run "
                    "with completed epochs; restore it instead of recalibrating "
                    "on a partially evolved library")

        self.library.detox_on_inject = bool(getattr(cfg, "detox_skill_text", True))
        self.library.runtime_signature = runtime_signature(cfg)
        self.library.sb_data_root = str(getattr(cfg, "sb_data_root", "") or "")
        self.library.router_mode = str(getattr(cfg, "router_mode", "") or "")
        self.router = Router(cfg)






        if getattr(cfg, "bench", "alfworld") == "searchqa":
            from .rollout import set_qa_output_contract
            set_qa_output_contract(
                slot_first=bool(getattr(cfg, "qa_slot_first", False)),
                checklist=bool(getattr(cfg, "qa_output_checklist", False)))
            if getattr(cfg, "qa_slot_first", False) \
                    or getattr(cfg, "qa_output_checklist", False):
                self.library.meta["qa_output_contract"] = {
                    "slot_first": bool(getattr(cfg, "qa_slot_first", False)),
                    "checklist": bool(getattr(cfg, "qa_output_checklist",
                                              False))}
            else:




                self.library.meta.pop("qa_output_contract", None)



        if getattr(cfg, "transform_adjective_guard", True):
            n_purged = self.router.purge_guard_conflicts(self.library, cfg)
            if n_purged:
                print(f"  [router guard] purged {n_purged} guard-conflicting "
                      f"cache entries at startup", flush=True)
        self.history: list[dict] = self._load_history()
        self._no_progress = 0






        _v10 = bool(getattr(cfg, "v10_teacher_signal", False))
        self.memory = CrossEpochMemory(
            os.path.join(cfg.out_root, "memory.json"),
            max_rejected=(int(getattr(cfg, "v10_rejected_window", 24))
                          if _v10 else 12),
            v10=_v10,
            v11=bool(getattr(cfg, "v11_coverage_first", False)
                     and getattr(cfg, "v11_deidentified_feedback", True)),
            v12=bool(getattr(cfg, "v12_measure_upgrade", False)
                     and getattr(cfg, "v12_behavioral_feedback", True)),
            v12_min_tasks=int(getattr(cfg, "v12_behavior_min_tasks", 2)
                              or 2))


        # = {task_type: {fix, regress, old, new}} from the case-level verdict.
        self._last_family_fr: dict = {}
        self._last_regressed_families: set[str] = set()
        self._last_gate_had_case_level: bool = False


        self._no_actionable = 0
        self._restore_training_state()


        self._candidate_paths: dict[str, str] = {}





        self._teacher_traj_cache: dict[str, list] = {}
        self._teacher_trajectories: dict[str, list] = {}



        self._teacher_traj_meta: dict[str, dict] = {}
        if getattr(cfg, "teacher_traj_merge", True) \
                and getattr(cfg, "teacher_trajectory_mining", False):
            _v10_partial = bool(getattr(cfg, "v10_teacher_signal", False)
                                and getattr(cfg, "v10_partial_traj_pairs", True))
            tdir = os.path.join(cfg.out_root, "teacher_trajectories")
            if os.path.isdir(tdir):
                for fn in os.listdir(tdir):
                    if not fn.endswith(".json") or fn.startswith("_"):
                        continue
                    try:
                        with open(os.path.join(tdir, fn), encoding="utf-8") as f:
                            d = json.load(f)
                        won = bool(d.get("won"))
                        if d.get("conversation") and (won or _v10_partial):
                            tid = str(d.get("task_id") or fn[:-5])
                            self._teacher_traj_cache[tid] = d["conversation"]
                            fam = str(d.get("family") or "")
                            if not fam and "__" in tid:
                                core = tid.split("__")[2] if len(
                                    tid.split("__")) >= 3 else ""
                                fam = core.split("-")[0] if core else ""
                            self._teacher_traj_meta[tid] = {
                                "won": won, "family": fam,
                                "progress": d.get("progress")}
                    except Exception:  # noqa: BLE001
                        continue
                if self._teacher_traj_cache:
                    print(f"  [teach] trajectory cache restored: "
                          f"{len(self._teacher_traj_cache)} winning "
                          f"trajectories from {tdir}", flush=True)
                self._teacher_trajectories = dict(self._teacher_traj_cache)

        self._preflight_epoch: int = -1
        self._preflight_ok: bool = True
        self._preflight_why: str = ""






        self._fixed_gate, self._fixed_anchor, self._train_gate_ids = \
            self._build_fixed_gate_anchor()
        if self._fixed_gate:
            ng = len(self._fixed_gate)
            from collections import Counter
            gc = Counter(it.get("task_type", "?") for it in self._fixed_gate)
            print(f"  [gate] FIXED stratified gate: pool={ng} "
                  f"({dict(gc)}) (val+train combined, 8/type)", flush=True)








        self._ood_probe_pool: list[dict] = []
        if getattr(cfg, "ood_probe", False):
            src = str(getattr(cfg, "ood_probe_source", "holdout_split") or "")
            if src != "holdout_split":
                raise ValueError(
                    "ood_probe_source must be 'holdout_split'; legacy modes "
                    "can read the final test split and are forbidden during training")
            probe_path = _ood_probe_path(cfg)
            if not os.path.exists(probe_path):
                raise FileNotFoundError(
                    f"ood_probe_source=holdout_split but {probe_path} "
                    f"is missing — run scripts/build_holdout_split.py "
                    f"first (test-split leakage guard)")
            unseen_items = load_items(
                os.path.dirname(os.path.dirname(probe_path)), "test")
            isolation = [("train", self.train_items),
                         ("validation", self.val_items),
                         ("ood_holdout", unseen_items)]
            final_test_path = os.path.join(
                os.path.abspath(os.path.expanduser(cfg.split_dir)),
                "test", "items.json")
            if os.path.isfile(final_test_path):
                isolation.append(("final_test", load_items(cfg.split_dir, "test")))
            assert_disjoint_splits(isolation)
            from collections import defaultdict
            by_fam: dict[str, list] = defaultdict(list)
            for it in unseen_items:
                if it.get("official_exclude"):
                    continue
                fam = str(it.get("task_type", "")).split("__")[-1]
                by_fam[fam].append(it)
            for items in by_fam.values():
                self._ood_probe_pool.extend(items)
            print(f"  [ood probe] source={src} pool: "
                  f"{len(self._ood_probe_pool)} tasks "
                  f"({ {k: len(v) for k, v in by_fam.items()} })",
                  flush=True)



            if getattr(cfg, "v15_ood_recheck", False):
                retired = self._v15_load_retired_probes()
                if retired:
                    before = len(self._ood_probe_pool)
                    self._ood_probe_pool = [
                        it for it in self._ood_probe_pool
                        if str(it.get("id")) not in retired]
                    print(f"  [ood probe][v15] retired-noise filter: "
                          f"{before} → {len(self._ood_probe_pool)} tasks "
                          f"({sorted(retired)} retired)", flush=True)

    def _validate_resume_config(self) -> None:
        path = os.path.join(self.cfg.out_root, "config.json")
        if not os.path.isfile(path):
            raise ValueError(
                "incompatible resume: the previous effective config.json is missing")
        try:
            with open(path, encoding="utf-8") as f:
                previous = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                "incompatible resume: previous effective config.json is unreadable") from exc
        if previous.get("training_signature") != self.training_signature:
            raise ValueError(
                "incompatible resume: model, benchmark, split content, seed, "
                "rollout, routing, or gate settings differ from the saved run; "
                "use the original settings or choose a fresh out_root")

    @staticmethod
    def _transaction_files() -> tuple[str, ...]:
        return (
            "library.json", "shared.md", "route_cards.json",
            "assignments.jsonl", "router_cache.json", "precedents.json",
            "memory.json", os.path.join("baseline", "store.json"),
            "slow_pending.json", "ood_probe_retired.json",
        )

    @staticmethod
    def _transaction_trees() -> tuple[str, ...]:
        return ("routed", "teacher_trajectories", "qa_guard_best", "gate_cache")

    def _transaction_marker(self) -> str:
        return os.path.join(self.cfg.out_root, ".epoch_transaction.json")

    def _transaction_root(self, epoch: int) -> str:
        return os.path.join(self.cfg.out_root, ".epoch_transactions",
                            f"e{epoch:04d}")

    @staticmethod
    def _file_sha256(path: str) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @classmethod
    def _tree_sha256(cls, root: str) -> dict[str, str]:
        hashes = {}
        for directory, dirnames, filenames in os.walk(root):
            dirnames.sort()
            if any(os.path.islink(os.path.join(directory, name))
                   for name in dirnames):
                raise ValueError("epoch transaction contains a symbolic link")
            for name in sorted(filenames):
                path = os.path.join(directory, name)
                if os.path.islink(path) or not os.path.isfile(path):
                    raise ValueError("epoch transaction contains a non-file entry")
                relative = os.path.relpath(path, root)
                hashes[relative] = cls._file_sha256(path)
        return hashes

    @staticmethod
    def _restore_file(backup: str, destination: str, present: bool) -> None:
        if present:
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            tmp = destination + ".restore.tmp"
            try:
                shutil.copy2(backup, tmp)
                os.replace(tmp, destination)
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
        elif os.path.lexists(destination):
            os.remove(destination)

    def _begin_epoch(self, epoch: int) -> None:
        """Hash and persist every pre-epoch input before publishing the marker."""
        if os.path.lexists(self._transaction_marker()):
            raise ValueError("cannot begin an epoch while another transaction is active")
        root = self._transaction_root(epoch)
        if os.path.exists(root):
            shutil.rmtree(root)
        os.makedirs(root)
        manifest = {"version": 1, "epoch": int(epoch), "files": {}, "trees": {}}
        for relative in self._transaction_files():
            source = os.path.join(self.cfg.out_root, relative)
            present = os.path.isfile(source) and not os.path.islink(source)
            if os.path.lexists(source) and not present:
                raise ValueError(f"epoch state is not a regular file: {relative}")
            entry = {"present": present, "sha256": None}
            if present:
                backup = os.path.join(root, "files", relative)
                os.makedirs(os.path.dirname(backup), exist_ok=True)
                shutil.copy2(source, backup)
                entry["sha256"] = self._file_sha256(backup)
            manifest["files"][relative] = entry
        for relative in self._transaction_trees():
            source = os.path.join(self.cfg.out_root, relative)
            present = os.path.isdir(source) and not os.path.islink(source)
            if os.path.lexists(source) and not present:
                raise ValueError(f"epoch state is not a regular directory: {relative}")
            entry = {"present": present, "files": {}}
            if present:
                backup = os.path.join(root, "trees", relative)
                shutil.copytree(source, backup)
                entry["files"] = self._tree_sha256(backup)
            manifest["trees"][relative] = entry
        atomic_write_json(os.path.join(root, "manifest.json"), manifest)
        atomic_write_json(self._transaction_marker(),
                          {"version": 1, "epoch": int(epoch)})
        stale_epoch_dir = os.path.join(self.cfg.out_root, "epochs", f"e{epoch:02d}")
        if os.path.isdir(stale_epoch_dir):
            shutil.rmtree(stale_epoch_dir)

    def _validate_epoch_transaction(self, expected_epoch: int | None = None
                                    ) -> tuple[int, dict]:
        marker_path = self._transaction_marker()
        try:
            with open(marker_path, encoding="utf-8") as f:
                marker = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("cannot recover unreadable epoch transaction marker") from exc
        epoch = marker.get("epoch") if isinstance(marker, dict) else None
        if (isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1
                or marker.get("version") != 1):
            raise ValueError("cannot recover invalid epoch transaction marker")
        if expected_epoch is not None and epoch != expected_epoch:
            raise ValueError("epoch transaction marker does not match the failed epoch")
        root = self._transaction_root(epoch)
        try:
            with open(os.path.join(root, "manifest.json"), encoding="utf-8") as f:
                manifest = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("cannot recover missing or unreadable epoch manifest") from exc
        if (not isinstance(manifest, dict) or manifest.get("version") != 1
                or manifest.get("epoch") != epoch
                or not isinstance(manifest.get("files"), dict)
                or not isinstance(manifest.get("trees"), dict)
                or set(manifest["files"]) != set(self._transaction_files())
                or set(manifest["trees"]) != set(self._transaction_trees())):
            raise ValueError("cannot recover incomplete epoch manifest")
        for relative, entry in manifest["files"].items():
            if (not isinstance(entry, dict) or not isinstance(entry.get("present"), bool)
                    or set(entry) != {"present", "sha256"}):
                raise ValueError(f"invalid epoch file manifest entry: {relative}")
            backup = os.path.join(root, "files", relative)
            if entry["present"]:
                if (os.path.islink(backup) or not os.path.isfile(backup)
                        or self._file_sha256(backup) != entry.get("sha256")):
                    raise ValueError(f"missing or corrupt epoch backup: {relative}")
            elif entry.get("sha256") is not None or os.path.lexists(backup):
                raise ValueError(f"invalid absent-file epoch backup: {relative}")
        for relative, entry in manifest["trees"].items():
            if (not isinstance(entry, dict) or not isinstance(entry.get("present"), bool)
                    or set(entry) != {"present", "files"}
                    or not isinstance(entry.get("files"), dict)):
                raise ValueError(f"invalid epoch tree manifest entry: {relative}")
            backup = os.path.join(root, "trees", relative)
            if entry["present"]:
                if (os.path.islink(backup) or not os.path.isdir(backup)
                        or self._tree_sha256(backup) != entry["files"]):
                    raise ValueError(f"missing or corrupt epoch backup tree: {relative}")
            elif entry["files"] or os.path.lexists(backup):
                raise ValueError(f"invalid absent-tree epoch backup: {relative}")
        return epoch, manifest

    def _restore_epoch_state(self, epoch: int) -> None:
        epoch, manifest = self._validate_epoch_transaction(epoch)
        root = self._transaction_root(epoch)
        # Validate the complete backup above before touching any live state.
        for relative, entry in manifest["files"].items():
            self._restore_file(os.path.join(root, "files", relative),
                               os.path.join(self.cfg.out_root, relative),
                               entry["present"])
        for relative, entry in manifest["trees"].items():
            live = os.path.join(self.cfg.out_root, relative)
            backup = os.path.join(root, "trees", relative)
            staged = live + ".restore.tmp"
            if os.path.isdir(staged):
                shutil.rmtree(staged)
            if entry["present"]:
                shutil.copytree(backup, staged)
            if os.path.isdir(live):
                shutil.rmtree(live)
            elif os.path.lexists(live):
                os.remove(live)
            if entry["present"]:
                os.replace(staged, live)
        stale_epoch_dir = os.path.join(self.cfg.out_root, "epochs", f"e{epoch:02d}")
        if os.path.isdir(stale_epoch_dir):
            shutil.rmtree(stale_epoch_dir)

    def _committed_epoch_count(self) -> int:
        path = os.path.join(self.cfg.out_root, "library.json")
        if not os.path.exists(path):
            return 0
        try:
            with open(path, encoding="utf-8") as f:
                index = json.load(f)
            completed = index["meta"].get("epochs_completed", 0)
        except (OSError, KeyError, AttributeError, TypeError,
                json.JSONDecodeError) as exc:
            raise ValueError("cannot recover with an unreadable live library index") from exc
        if isinstance(completed, bool) or not isinstance(completed, int) or completed < 0:
            raise ValueError("cannot recover invalid committed epoch count")
        return completed

    def _recover_interrupted_epoch(self) -> None:
        if not os.path.lexists(self._transaction_marker()):
            return
        epoch, _manifest = self._validate_epoch_transaction()
        completed = self._committed_epoch_count()
        if epoch < completed:
            raise ValueError("stale epoch transaction predates committed library state")
        if epoch > completed:
            self._restore_epoch_state(epoch)
            print(f"  [resume] rolled back interrupted epoch {epoch}", flush=True)
        else:
            # The authoritative index may have committed before its
            # compatibility exports finished. Rebuild those exports from the
            # committed index rather than rolling back the completed epoch.
            committed = SkillLibrary.load_or_init(
                self.cfg.out_root, self.cfg.kmax_bound(len(self.train_items)),
                m_birth=self.cfg.m_birth, m_gate=self.cfg.m_gate)
            committed.save()
        self._finish_epoch(epoch)

    def _finish_epoch(self, epoch: int) -> None:
        # The marker is the recovery contract. Once it is gone, stale backups
        # are harmless and will be replaced if this epoch is attempted again.
        marker = self._transaction_marker()
        if os.path.lexists(marker):
            os.remove(marker)
            fsync_directory(self.cfg.out_root)
        root = self._transaction_root(epoch)
        if os.path.isdir(root):
            shutil.rmtree(root)
            fsync_directory(os.path.dirname(root))

    def _build_fixed_gate_anchor(self) -> tuple[list[dict], list[dict], set[str]]:
        """Build fixed gate anchor."""
        if not self.val_items or not self.train_items:
            return [], [], set()
        from .sampler import stratified_fixed_split
        gpc = max(1, self.cfg.gate_tasks_per_candidate)
        val_fold, _ = stratified_fixed_split(self.val_items, gpc, 0)
        train_gate, _unused = stratified_fixed_split(self.train_items, gpc, 0)
        train_gate_ids = {str(it["id"]) for it in train_gate}
        combined = val_fold + train_gate




        self._gate_stage1_ids = {str(it["id"]) for it in val_fold}
        return combined, list(combined), train_gate_ids


    def _restore_training_state(self) -> None:
        """Rebuild stopping and residual state from completed epochs only."""
        completed = int(self.library.meta.get("epochs_completed", 0) or 0)
        records_by_epoch = {
            int(rec.get("epoch", 0) or 0): rec for rec in self.history
            if not rec.get("error")
            and int(rec.get("epoch", 0) or 0) <= completed
        }
        records = [records_by_epoch[epoch] for epoch in sorted(records_by_epoch)]
        self._no_progress = 0
        self._no_actionable = 0
        self._zero_growth = 0
        self._last_residuals_val = {}
        for rec in records:
            if rec.get("accepted"):
                self._no_progress = 0
            else:
                self._no_progress += 1
            if rec.get("actionable_diagnoses"):
                self._no_actionable = 0
            else:
                self._no_actionable += 1
            if "zero_growth_streak" in rec:
                self._zero_growth = int(rec.get("zero_growth_streak") or 0)
            elif rec.get("accepted"):
                self._zero_growth = 0
            else:
                self._zero_growth += 1
            if isinstance(rec.get("residuals_val"), dict):
                self._last_residuals_val = dict(rec["residuals_val"])
        if records:
            whole = ((records[-1].get("gate") or {}).get("whole") or {})
            self._last_family_fr = dict(whole.get("family_fr") or {})
            self._last_regressed_families = {
                family for family, values in self._last_family_fr.items()
                if values.get("regress", 0) > values.get("fix", 0)}
            self._last_gate_had_case_level = bool(whole.get("case_level"))

        scores = self.library.meta.get("sb_gate_scores") or {}
        if scores:
            ordered = sorted(scores, key=lambda epoch: int(epoch))
            self._sb_v5_best_hard = max(
                int(scores[epoch].get("hard", 0) or 0) for epoch in ordered)
            self._sb_no_high = 0
            for epoch in reversed(ordered):
                if int(scores[epoch].get("hard", 0) or 0) >= self._sb_v5_best_hard:
                    break
                self._sb_no_high += 1

    def _hist_path(self) -> str:
        return os.path.join(self.cfg.out_root, "history.json")


    def _p34_calibrate(self) -> None:
        cfg = self.cfg
        calib_path = os.path.join(cfg.out_root, "calibration.json")
        if os.path.exists(calib_path):
            try:
                with open(calib_path, encoding="utf-8") as f:
                    rep = json.load(f)
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError("existing calibration.json is unreadable") from exc
            if rep.get("training_signature") != self.training_signature:
                raise ValueError(
                    "incompatible calibration: model, benchmark, split content, "
                    "seed, or gate configuration differs from the current run")
            self._apply_calibration(rep)
            print(f"  [calibrate] reusing existing calibration "
                  f"(τ_family={rep.get('tau_family')} τ_global={rep.get('tau_global')})",
                  flush=True)
            return
        pool = self._fixed_gate
        if not pool:
            print("  [calibrate] no fixed gate pool — skipping calibration "
                  "(default τ/ρ kept)", flush=True)
            return
        from .gate import calibrate_gate_noise
        calib_dir = os.path.join(cfg.out_root, "calib")
        rep = None
        for _ in range(3):
            rep = calibrate_gate_noise(self.library, cfg, self.router, pool,
                                       calib_dir)
            if rep["verdict"] == "go":
                break
            if rep["verdict"] == "escalate_k":
                cfg.gate_trials_k += 1
                print(f"  [calibrate] residual flips {rep['hard_flip_rate']:.1%} "
                      f"in 8–12% → K={cfg.gate_trials_k}, recalibrating", flush=True)
                continue
            cur = float(cfg.gate_temperature if cfg.gate_temperature is not None
                        else 0.7)
            cfg.gate_temperature = 0.05 if cur > 0.05 else 0.0
            print(f"  [calibrate] residual flips {rep['hard_flip_rate']:.1%} "
                  f"> 12% → temperature={cfg.gate_temperature}, recalibrating",
                  flush=True)
        if rep is not None:
            rep["gate_trials_k"] = int(cfg.gate_trials_k)
            rep["gate_temperature"] = cfg.gate_temperature
            rep["training_signature"] = self.training_signature
            atomic_write_json(calib_path, rep)
            self._apply_calibration(rep)

    def _apply_calibration(self, rep: dict) -> None:
        """Write calibrated τ/ρ thresholds into the live config."""
        cfg = self.cfg
        if rep.get("gate_trials_k") is not None:
            cfg.gate_trials_k = int(rep["gate_trials_k"])
        if "gate_temperature" in rep:
            value = rep["gate_temperature"]
            cfg.gate_temperature = None if value is None else float(value)
        for key in ("tau_family", "rho_family", "tau_global", "rho_global"):
            if rep.get(key) is not None:
                setattr(cfg, key, float(rep[key]))
        print(f"  [calibrate] thresholds active: τ_family={cfg.tau_family} "
              f"ρ_family={cfg.rho_family} τ_global={cfg.tau_global} "
              f"ρ_global={cfg.rho_global} (K={cfg.gate_trials_k}, "
              f"temp={cfg.gate_temperature})", flush=True)





        if getattr(cfg, "calib_adaptive_ratchet_tau", False):
            factor = float(getattr(cfg, "ratchet_tau_calib_factor", 1.0)
                           or 1.0)
            base = float(getattr(cfg, "v6_ratchet_tau", 2.0) or 2.0)
            noise_tau = float(rep.get("tau_global") or 0.0) * factor
            cfg.ratchet_tau_override = max(base, noise_tau)
            print(f"  [calibrate] adaptive ratchet τ floor: "
                  f"max({base:g}, {noise_tau:g}) = {cfg.ratchet_tau_override:g}",
                  flush=True)

    def _load_history(self) -> list[dict]:
        p = self._hist_path()
        disk_history = []
        if os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, list):
                    disk_history = [rec for rec in loaded if isinstance(rec, dict)]
            except (OSError, json.JSONDecodeError):
                disk_history = []
        committed = self.library.meta.get("committed_history")
        if isinstance(committed, list):
            records = [copy.deepcopy(rec) for rec in committed
                       if isinstance(rec, dict) and not rec.get("error")]
            # Failed-attempt diagnostics are not optimization state. Keep them
            # without allowing a stale post-crash completion to be replayed.
            records.extend(copy.deepcopy(rec) for rec in disk_history
                           if rec.get("error"))
            return records
        completed = int(self.library.meta.get("epochs_completed", 0) or 0)
        return [rec for rec in disk_history
                if rec.get("error")
                or int(rec.get("epoch", 0) or 0) <= completed]

    def _save_history(self) -> None:
        atomic_write_json(self._hist_path(), self.history)

    def _save_effective_config(self) -> None:
        """Record actual decoding settings without serializing credentials."""
        payload = self.cfg.to_dict()
        payload["training_signature"] = self.training_signature
        compatibility = _training_compatibility_payload(
            self.cfg, self.train_items, self.val_items)
        payload["train_sha256"] = compatibility["train_sha256"]
        payload["validation_sha256"] = compatibility["validation_sha256"]
        for secret_key in ("target_api_key", "optimizer_api_key"):
            if payload.get(secret_key):
                payload[secret_key] = "***REDACTED***"
        try:
            from skillopt.model.qwen_backend import OPTIMIZER_CONFIG, TARGET_CONFIG
            payload["decoding"] = {
                role: {key: getattr(config, key, None)
                       for key in ("deployment", "max_tokens", "temperature",
                                   "enable_thinking", "timeout_seconds")}
                for role, config in (("target", TARGET_CONFIG),
                                     ("optimizer", OPTIMIZER_CONFIG))}
        except ImportError:
            payload["decoding"] = {}
        payload["decoding"]["omit_temperature_for"] = os.environ.get(
            "QWEN_CHAT_OMIT_TEMPERATURE_FOR", "")
        atomic_write_json(os.path.join(self.cfg.out_root, "config.json"), payload)


    def train(self) -> dict:
        cfg = self.cfg
        start_epoch = self.library.meta.get("epochs_completed", 0) + 1
        print(f"\n{'='*60}\n  EvoMoSkill training  epochs={cfg.num_epochs}  "
              f"start={start_epoch}  K={self.library.K}  kmax={self.library.kmax}\n"
              f"  train_items={len(self.train_items)}  workers={cfg.workers}\n{'='*60}",
              flush=True)






        if getattr(cfg, "p34_gate", False) and getattr(cfg, "gate_calibrate", False):
            self._p34_calibrate()
        self.library.runtime_signature = runtime_signature(cfg)
        self._save_effective_config()

        for epoch in range(start_epoch, cfg.num_epochs + 1):
            t0 = time.time()
            epoch_dir = os.path.join(cfg.out_root, "epochs", f"e{epoch:02d}")
            rec: dict = {"epoch": epoch, "timing": {}}
            epoch_library = copy.deepcopy(self.library)
            epoch_memory = copy.deepcopy(self.memory)
            epoch_teacher_cache = copy.deepcopy(self._teacher_traj_cache)
            epoch_teacher_meta = copy.deepcopy(self._teacher_traj_meta)
            epoch_teacher_trajectories = copy.deepcopy(self._teacher_trajectories)
            self._begin_epoch(epoch)
            os.makedirs(epoch_dir, exist_ok=True)

            self.router.current_epoch = epoch



            self.router.set_jsonl(os.path.join(epoch_dir, "routing.jsonl"))




            if getattr(cfg, "v11_coverage_first", False) and getattr(
                    cfg, "v11_router_cache_invalidate", True):
                _sig_now = self._v10_lib_signature()
                _sig_prev = getattr(self, "_v11_lib_sig", None)
                if _sig_prev is not None and _sig_prev != _sig_now \
                        and self.library.router_cache:
                    _n = len(self.library.router_cache)
                    self.library.router_cache.clear()
                    print(f"  [epoch {epoch}][v11] router cache cleared "
                          f"({_n} entries) — library signature changed "
                          f"(epoch-start backstop)", flush=True)
                self._v11_lib_sig = _sig_now
            try:




                from .bench import is_spreadsheetbench as _is_sb
                if getattr(self.cfg, "sb_patch_evolution", False) and _is_sb():
                    self._run_epoch_sb_v4(epoch, epoch_dir, rec)
                elif getattr(self.cfg, "apprentice_ratchet", False):
                    self._run_epoch_v5(epoch, epoch_dir, rec)
                else:
                    self._run_epoch(epoch, epoch_dir, rec)
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                self.library = epoch_library
                self.memory = epoch_memory
                self._teacher_traj_cache = epoch_teacher_cache
                self._teacher_traj_meta = epoch_teacher_meta
                self._teacher_trajectories = epoch_teacher_trajectories
                self._restore_epoch_state(epoch)
                rec["error"] = str(e)
                rec["completed"] = False
                rec["wall_s"] = round(time.time() - t0, 1)
                rec["snapshot"] = self.library.snapshot_summary()
                self.history.append(rec)
                self._save_history()
                self._finish_epoch(epoch)
                raise RuntimeError(
                    f"epoch {epoch} failed; library and optimizer state rolled back") from e
            finally:
                self.router.set_jsonl(None)

            rec["completed"] = True

            rec["wall_s"] = round(time.time() - t0, 1)
            rec["snapshot"] = self.library.snapshot_summary()



            if getattr(cfg, "v11_coverage_first", False):
                _unc = self._uncovered_families()
                rec["family_coverage"] = {
                    "covered": len(self._v5_families()) - len(_unc),
                    "total": len(self._v5_families()),
                    "uncovered": list(_unc)}
                print(f"  [epoch {epoch}][v11] coverage "
                      f"{rec['family_coverage']['covered']}/"
                      f"{rec['family_coverage']['total']}"
                      + (f" — UNCOVERED: {', '.join(_unc)}" if _unc else ""),
                      flush=True)



            _zg_on = bool(getattr(cfg, "v10_teacher_signal", False)
                          and getattr(cfg, "zero_growth_stop", True))
            if _zg_on:
                if rec.get("accepted"):
                    self._zero_growth = 0
                else:
                    self._zero_growth = getattr(self, "_zero_growth", 0) + 1
                rec["zero_growth_streak"] = self._zero_growth
            if getattr(self, "_last_residuals_val", None):
                rec["residuals_val"] = copy.deepcopy(self._last_residuals_val)
            self.history.append(rec)
            self.library.meta["epochs_completed"] = epoch
            self.library.meta["committed_history"] = copy.deepcopy(
                [item for item in self.history if not item.get("error")])
            self.library.save()
            self._save_history()
            self._finish_epoch(epoch)





            if getattr(self.cfg, "apprentice_ratchet", False) \
                    and epoch == int(getattr(self.cfg, "v5_circuit_epoch", 5) or 0):
                if not self._v5_circuit_ok():
                    print(f"\n  [circuit breaker][v5] e{epoch}: warehouse did "
                          f"not grow (need ≥{self.cfg.v5_circuit_min_experts} "
                          f"experts and ≥{self.cfg.v5_circuit_min_families} "
                          f"families above cold-start baseline) — stopping "
                          f"before burning the second half", flush=True)
                    rec["circuit_breaker"] = True
                    self._save_history()
                    break

            if rec.get("accepted"):
                self._no_progress = 0
            else:
                self._no_progress += 1






            if _zg_on:
                zg_pat = max(1, int(getattr(cfg, "zero_growth_patience", 2)))





                _cover_blocked = False
                if getattr(cfg, "v11_coverage_first", False) and getattr(
                        cfg, "v11_zero_growth_cover_guard", True):
                    _unc = self._uncovered_families()
                    if _unc:
                        _cover_blocked = True
                        if self._zero_growth:
                            print(f"  [epoch {epoch}][v11] zero-growth stop "
                                  f"DISARMED — {len(_unc)} families still "
                                  f"uncovered ({', '.join(_unc)}); streak "
                                  f"reset", flush=True)
                        self._zero_growth = 0
                if not _cover_blocked and self._zero_growth >= zg_pat:
                    print(f"\n  [early stop][v10] {self._zero_growth} "
                          f"consecutive zero-growth epochs (no birth commit, "
                          f"no polish replace, no shared accept) — stopping "
                          f"and snapshotting for the final eval", flush=True)
                    rec["early_stop"] = "zero_growth"
                    self._save_history()
                    self._v10_snapshot_for_eval(epoch)
                    break





            if getattr(cfg, "evomoskill_v4", False) \
                    and getattr(cfg, "attribution_early_stop", False) \
                    and getattr(cfg, "attribution", False):
                n_act = len(rec.get("actionable_diagnoses", []) or [])
                if n_act == 0:
                    self._no_actionable += 1
                else:
                    self._no_actionable = 0
                patience = int(getattr(cfg, "attr_stop_patience", 2) or 1)
                if self._no_actionable >= patience:
                    print(f"\n  [early stop][v4] {self._no_actionable} epochs "
                          f"without actionable diagnoses — the remaining "
                          f"failures are capability/ledger items; stopping",
                          flush=True)
                    rec["early_stop"] = "attribution"
                    break
                if self._no_progress >= 6 and n_act == 0:
                    print(f"\n  [early stop][v4] backstop: {self._no_progress} "
                          f"epochs without accept and no actionable diagnoses",
                          flush=True)
                    rec["early_stop"] = "attribution_backstop"
                    break




            _v4_stop_on = bool(getattr(cfg, "evomoskill_v4", False)
                               and getattr(cfg, "attribution_early_stop", False)
                               and getattr(cfg, "attribution", False))
            if (not _v4_stop_on
                    or getattr(cfg, "v10_teacher_signal", False)) \
                    and self._no_progress >= cfg.early_stop_patience:



                if getattr(cfg, "sb_v5_early_stop", False) \
                        and getattr(cfg, "sb_patch_evolution", False) \
                        and getattr(self, "_sb_no_high",
                                    cfg.early_stop_patience) \
                        < cfg.early_stop_patience:
                    print(f"  [sb_v5] {self._no_progress} epochs w/o accept "
                          f"but the combined score made a new high recently "
                          f"— continuing", flush=True)
                else:
                    print(f"\n  [early stop] {cfg.early_stop_patience} epochs w/o accept — stopping",
                          flush=True)
                    break

        self._promote_final()
        self._save_effective_config()
        self._v6_close_env()
        return {"epochs": sum(1 for rec in self.history if not rec.get("error")),
                "final": self.library.snapshot_summary()}


    def _sb_v5_seed_playoff(self, seed_v1: str, epoch_dir: str,
                            gate_temp) -> str:
        """Compare the primary and alternate seed manuals on the gate pool."""
        from . import sb_v4
        cfg = self.cfg
        alternate = str(getattr(cfg, "sb_seed_playoff_manual", "") or "")
        seed_v2 = sb_v4.load_seed_manual(cfg, spec_override=alternate)
        if not seed_v2 or sb_v4.norm_text(seed_v2) == sb_v4.norm_text(
                seed_v1):
            return seed_v1
        items, _vids = sb_v4.build_gate_pool(cfg, list(self.val_items or []),
                                             list(self.train_items or []))
        g = sb_v4.paired_gate(
            items, seed_v1, seed_v2, cfg,
            os.path.join(epoch_dir, "seed_playoff"), "playoff",
            hygiene=bool(getattr(cfg, "sb_gate_hygiene", False)),
            temperature=gate_temp)
        self.library.meta["sb_seed_playoff"] = {
            k: g[k] for k in ("wins", "losses", "margin", "excluded", "n",
                              "base_hard", "cand_hard")}



        winner, tag = (seed_v2, "v2") if g["cand_hard"] > g["base_hard"] \
            else (seed_v1, "v1")
        print(f"  [sb_v5] seed playoff: v1 {g['base_hard']} vs v2 "
              f"{g['cand_hard']} hard (+{g['wins']}/-{g['losses']}) "
              f"→ starting from seed {tag}", flush=True)
        return winner

    def _promote_final_sb_v5(self) -> None:
        """Implementation of promote final sb v5."""
        from . import sb_v4
        cfg = self.cfg
        lib = self.library
        scores = lib.meta.get("sb_gate_scores") or {}
        if not scores:
            scores = lib.meta.get("sb_val_scores") or {}
        if not scores:
            return
        best_ep = max(scores, key=lambda e: (scores[e].get("hard", 0),
                                             scores[e].get("soft", 0.0),
                                             int(e)))
        ck_shared = os.path.join(cfg.out_root, "epochs",
                                 f"e{int(best_ep):02d}", "checkpoint",
                                 "shared.md")
        best_body = None
        if os.path.exists(ck_shared):
            with open(ck_shared, encoding="utf-8") as f:
                best_body = f.read()
        if best_body is None:
            best_body = lib.shared.content
        last_body = lib.shared.content
        start_body = ""
        try:
            with open(os.path.join(
                    cfg.out_root,
                    lib.meta.get("sb_start_manual_file") or "seed_start.md"),
                    encoding="utf-8") as f:
                start_body = f.read()
        except OSError:
            pass
        note = f"sb_v5 best-checkpoint e{best_ep}"
        if start_body.strip():
            cand_body, arb_note = sb_v4.pick_delivery_candidate(
                start_body, best_body, last_body)
            note += arb_note
        else:
            cand_body = best_body
        deliver = cand_body
        if start_body.strip() and sb_v4.norm_text(start_body) \
                != sb_v4.norm_text(cand_body):
            _gt = os.environ.get("TARGET_QWEN_CHAT_TEMPERATURE", "")
            gate_temp = None if _gt.strip().lower() in (
                "none", "null", "default") else 0.1
            items, _vids = sb_v4.build_gate_pool(
                cfg, list(self.val_items or []),
                list(self.train_items or []))
            g = sb_v4.paired_gate(
                items, start_body, cand_body, cfg,
                os.path.join(cfg.out_root, "delivery_gate"), "final",
                hygiene=bool(getattr(cfg, "sb_gate_hygiene", False)),
                temperature=gate_temp)
            need = int(getattr(cfg, "sb_gate_min_margin_combined", 3))
            lib.meta["sb_delivery_gate"] = {
                k: g[k] for k in ("wins", "losses", "margin", "excluded",
                                  "n", "base_hard", "cand_hard")}
            if g["margin"] >= need:
                note += (f" — delivery gate PASS "
                         f"(+{g['wins']}/-{g['losses']} ≥ {need})")
            else:
                deliver = start_body
                note += (f" — delivery gate FAIL "
                         f"(+{g['wins']}/-{g['losses']} < {need}) → "
                         f"delivering the STARTING manual "
                         f"(evolution only goes up)")

        cur_shared = os.path.join(cfg.out_root, "shared.md")
        cur_lib = os.path.join(cfg.out_root, "library.json")
        try:
            if os.path.exists(cur_shared):
                shutil.copy2(cur_shared, cur_shared.replace(
                    "shared.md", "shared_lastepoch.md"))
            if os.path.exists(cur_lib):
                shutil.copy2(cur_lib, cur_lib.replace(
                    "library.json", "library_lastepoch.json"))
        except OSError as e:
            print(f"  [sb_v5] WARN: backup before delivery failed ({e})",
                  flush=True)
        lib.set_shared(deliver, Evidence(
            epoch=int(best_ep), source_task_ids=[], lesson_texts=[],
            operator="rewrite", note=note))
        lib.meta["sb_best_checkpoint"] = {"epoch": int(best_ep),
                                          **scores[best_ep]}
        print(f"  [sb_v5] delivery: e{best_ep} checkpoint "
              f"(combined {scores[best_ep].get('hard')}/"
              f"{scores[best_ep].get('n')}); {note}", flush=True)


    def _run_epoch_sb_v4(self, epoch: int, epoch_dir: str, rec: dict) -> None:
        """Implementation of run epoch sb v4."""
        from skillopt.model import chat_optimizer

        from . import sb_v4
        from .rollout import run_spreadsheetbench_batch_with_chatfn

        cfg = self.cfg
        lib = self.library



        _gt = os.environ.get("TARGET_QWEN_CHAT_TEMPERATURE", "")
        gate_temp = None if _gt.strip().lower() in ("none", "null",
                                                    "default") else 0.1


        if not lib.shared.content.strip():
            seed = sb_v4.load_seed_manual(cfg)


            if seed and getattr(cfg, "sb_seed_playoff", False) \
                    and getattr(cfg, "sb_seed_playoff_manual", "") \
                    and self.val_items:
                seed = self._sb_v5_seed_playoff(seed, epoch_dir, gate_temp)
            if seed:
                lib.set_shared(seed, Evidence(
                    epoch=0, source_task_ids=[], lesson_texts=[],
                    operator="init", note="sb_seed_manual"))
                lib.save()
                print(f"  [sb_v4] seed manual loaded "
                      f"({len(seed)} chars)", flush=True)




            if getattr(cfg, "sb_rejection_memory", False) \
                    and "sb_rejection_memory" not in lib.meta:
                _seed_mem = os.path.join(cfg.out_root,
                                         "rejection_memory_seed.json")
                if os.path.exists(_seed_mem):
                    try:
                        with open(_seed_mem, encoding="utf-8") as f:
                            lib.meta["sb_rejection_memory"] = json.load(f)
                        lib.save()
                        print(f"  [sb_v5] rejection memory seeded "
                              f"({len(lib.meta['sb_rejection_memory'])} "
                              f"entries)", flush=True)
                    except (OSError, json.JSONDecodeError) as e:
                        print(f"  [sb_v5] WARN: rejection memory seed "
                              f"unreadable ({e})", flush=True)



            if getattr(cfg, "sb_delivery_gate", False) \
                    and lib.shared.content.strip():
                try:
                    with open(os.path.join(cfg.out_root, "seed_start.md"),
                              "w", encoding="utf-8") as f:
                        f.write(lib.shared.content)
                    lib.meta["sb_start_manual_file"] = "seed_start.md"
                    lib.save()
                except OSError as e:
                    print(f"  [sb_v5] WARN: could not persist the starting "
                          f"manual ({e})", flush=True)
        manual = lib.shared.content


        roll_dir = os.path.join(epoch_dir, "train_rollout")
        res = run_spreadsheetbench_batch_with_chatfn(
            list(self.train_items), skill_fn=None, skill_content=manual,
            role="student",
            data_root=str(getattr(cfg, "sb_data_root", "") or ""),
            out_root=roll_dir,
            max_api_workers=min(int(getattr(cfg, "max_api_workers", 16) or 16),
                                max(1, len(self.train_items))),
            max_completion_tokens=int(getattr(cfg, "target_max_tokens", 32768)),
            result_ids=[str(it.get("id")) for it in self.train_items],
            inject_skill=bool(manual.strip()),
            temperature=None,
            max_turns=int(getattr(cfg, "sb_max_turns", 30)),
            use_eval_feedback=bool(getattr(cfg, "sb_use_eval_feedback", True)))
        wins = sum(int(r.get("hard") or 0) for r in res)
        win_rate = wins / max(1, len(res))
        rec["sb_train_wins"] = wins
        rec["sb_train_n"] = len(res)
        print(f"  [sb_v4] train rollout: {wins}/{len(res)} "
              f"({win_rate:.1%})", flush=True)


        outcomes = lib.meta.setdefault("sb_train_outcomes", {})
        for r in res:
            tid = str(r.get("id") or "")
            o = outcomes.setdefault(
                tid, {"wins": 0, "fails": 0, "last_fail_epoch": 0})
            if r.get("hard"):
                o["wins"] += 1
            else:
                o["fails"] += 1
                o["last_fail_epoch"] = epoch
        pred_dir = os.path.join(roll_dir, "predictions")
        failures = sb_v4.classify_failures(
            res, pred_dir if getattr(cfg, "sb_failure_typing", False) else "",
            subtyping=bool(getattr(cfg, "sb_none_value_subtyping", False)))
        sig_counts: dict[str, int] = {}
        for f in failures:
            sig_counts[f["signature"]] = sig_counts.get(f["signature"], 0) + 1
        rec["sb_failure_types"] = sig_counts
        if sig_counts:
            print(f"  [sb_v4] failure signatures: {sig_counts}", flush=True)






        _v5_pool = str(getattr(cfg, "sb_gate_pool", "val")) \
            == "val_plus_train" and bool(self.val_items)

        _dual_on = bool(getattr(cfg, "sb_dual_subset_gate", False))
        _gate_holdout_ids: set[str] = set()
        if _v5_pool:
            _n_tr = int(getattr(cfg, "sb_gate_train_items", 48) or 48)
            _st = sorted(self.train_items, key=lambda it: str(it.get("id")))
            if len(_st) >= _n_tr + 8:
                _gate_holdout_ids = {str(it.get("id"))
                                     for it in _st[-_n_tr:]}
            else:
                _v5_pool = False
                print("  [sb_v5] WARN: train split too small for "
                      "val_plus_train — falling back to the legacy val "
                      "gate", flush=True)
        if getattr(cfg, "sb_gate_from_val", False) and self.val_items:
            if _v5_pool:
                gate_items = list(self.val_items) + [
                    it for it in sorted(self.train_items,
                                        key=lambda i: str(i.get("id")))
                    if str(it.get("id")) in _gate_holdout_ids]
            else:
                gate_items = list(self.val_items)
            val_ids = {str(it.get("id")) for it in self.val_items}
        else:

            gate_items = sorted(self.train_items,
                                key=lambda it: str(it.get("id")))[:24]
            val_ids = {str(it.get("id")) for it in gate_items}
            _v5_pool = False










        if getattr(cfg, "sb_mining_exclude_holdout", True):
            _mining_excl = _gate_holdout_ids
        else:
            _mining_excl = set()
        pool = [f for f in failures
                if f["id"] not in _mining_excl]
        if getattr(cfg, "sb_hard_mining", False) \
                and win_rate >= float(getattr(cfg, "sb_hard_mining_winrate",
                                              0.85)):
            cur = {f["id"] for f in pool}
            hist = sorted(
                (tid for tid, o in outcomes.items()
                 if o["fails"] > 0 and tid not in cur
                 and tid not in _mining_excl),
                key=lambda t: (-outcomes[t]["last_fail_epoch"],
                               -outcomes[t]["fails"]))
            by_id = {str(it.get("id")): it for it in self.train_items}
            for tid in hist:
                if len(pool) >= int(getattr(cfg, "sb_mining_max_tasks", 8)):
                    break
                it = by_id.get(tid) or {}
                pool.append({
                    "id": tid,
                    "task_type": str(it.get("task_type") or ""),
                    "instruction": str(it.get("instruction")
                                       or it.get("task_description")
                                       or "")[:600],
                    "signature": "historical",
                    "fail_reason": "(failed in an earlier epoch)",
                    "n_pass": 0, "n_cases": 0})
        pool = pool[:int(getattr(cfg, "sb_mining_max_tasks", 8))]
        rec["sb_mining_pool"] = [f["id"] for f in pool]


        accepted: list[dict] = []
        ckpt_leg: list[dict] | None = None
        _rej_on = bool(getattr(cfg, "sb_rejection_memory", False))
        rej_mem = list(lib.meta.get("sb_rejection_memory", []) or []) \
            if _rej_on else []
        if pool:
            _ppe = int(getattr(cfg, "sb_patches_per_epoch", 3))
            _samples = max(1, int(getattr(cfg, "sb_teacher_samples", 1)))

            _tpl_on = bool(getattr(cfg, "sb_template_proposals", False))
            _tbank = sb_v4.load_template_bank(
                str(getattr(cfg, "sb_template_bank", ""))) if _tpl_on else []
            patches: list[dict] = []



            for _si in range(_samples):
                sys_p, user_p = sb_v4.build_patch_prompt(
                    manual, pool, _ppe,
                    int(getattr(cfg, "sb_patch_max_chars", 1200)),
                    rejection_memory=rej_mem if _rej_on else None,
                    bucket=bool(getattr(cfg, "sb_v5_failure_buckets",
                                        False)),
                    examples=bool(getattr(cfg, "sb_patch_examples", False)),
                    example_max_chars=int(getattr(
                        cfg, "sb_patch_example_max_chars", 500)),
                    clusters=bool(getattr(cfg, "sb_patch_clusters", False)),
                    bucket_rotate=_si,
                    template_bank=_tbank or None)
                try:
                    text, _usage = chat_optimizer(
                        system=sys_p, user=user_p,
                        max_completion_tokens=int(getattr(
                            cfg, "optimizer_max_tokens", 16000)),
                        stage="sb_v4_patch")
                except Exception as e:  # noqa: BLE001 — teacher failure
                    text = ""
                    print(f"  [sb_v4] WARN: teacher call failed: {e}",
                          flush=True)
                patches.extend(sb_v4.parse_patches(text))
            patches = patches[:_ppe * _samples]
            rec["sb_patches_proposed"] = len(patches)
            train_ids = {str(it.get("id")) for it in self.train_items}
            _ex_on = bool(getattr(cfg, "sb_patch_examples", False))
            _dd_on = bool(getattr(cfg, "sb_dedup_merge", False))

            _tpl_cap = int(getattr(cfg, "sb_template_max_chars", 2000))
            clean = []
            for p in patches:
                reason = sb_v4.sb_rule_lint(
                    p["rule"] + " " + p.get("counterexample", ""),
                    train_ids,
                    int(getattr(cfg, "sb_patch_max_chars", 1200)))




                if not reason and _tpl_on and p.get("template"):
                    _skel, _treason = sb_v4.resolve_template(
                        p["template"], _tbank)
                    if _treason:
                        reason = _treason
                    else:
                        p["example"] = _skel





                if not reason and (_ex_on or (_tpl_on and p.get("template"))
                                   ) and p.get("example"):

                    _ex_cap = (_tpl_cap if (_tpl_on and p.get("template"))
                               else int(getattr(
                                   cfg, "sb_patch_example_max_chars", 500)))
                    reason = sb_v4.sb_example_lint(
                        p["example"], train_ids, _ex_cap)
                if not _ex_on and not (_tpl_on and p.get("template")):
                    p["example"] = ""
                if not reason and sb_v4.norm_text(
                        p["rule"]) in sb_v4.norm_text(manual):
                    reason = "duplicates an existing manual rule"


                if not reason and _dd_on:
                    dup, score = sb_v4.find_near_duplicate(
                        p["rule"], manual,
                        float(getattr(cfg, "sb_dedup_jaccard", 0.6)))
                    if dup:
                        reason = (f"near-duplicate of an existing rule "
                                  f"(jaccard {score:.2f}): {dup[:60]}")
                if reason:
                    print(f"  [sb_v4] lint reject: {reason} | "
                          f"{p['rule'][:80]}", flush=True)
                    if _rej_on:
                        rej_mem = sb_v4.rejection_memory_append(
                            rej_mem, p["rule"], reason,
                            int(getattr(cfg, "sb_rejection_memory_max",
                                        20)))
                else:
                    clean.append(p)





            gate_dir = os.path.join(epoch_dir, "gate")
            hygiene = bool(getattr(cfg, "sb_gate_hygiene", False))

            base_leg = sb_v4.run_gate_leg(
                gate_items, manual, cfg,
                os.path.join(gate_dir, "base"), "base",
                temperature=gate_temp)
            base_by_id = {str(r.get("id")): r for r in base_leg}
            committed = manual
            train_base_by_id: dict | None = None

            _groups = sb_v4.group_clusters(
                clean, bool(getattr(cfg, "sb_patch_clusters", False)))
            for i, grp in enumerate(_groups):
                cand = committed
                for p in grp:
                    cand = sb_v4.apply_patch_to_manual(cand, p)
                g = sb_v4.paired_gate(
                    gate_items, None, cand, cfg, gate_dir,
                    f"p{i}", hygiene=hygiene, base_by_id=base_by_id,
                    temperature=gate_temp)


                if getattr(cfg, "sb_gate_detail_persist", False):
                    try:
                        with open(os.path.join(gate_dir, f"p{i}_gate.json"),
                                  "w", encoding="utf-8") as f:
                            json.dump({k: g[k] for k in
                                       ("wins", "losses", "margin",
                                        "excluded", "n", "detail",
                                        "base_hard", "cand_hard")},
                                      f, ensure_ascii=False, indent=1)
                    except OSError:
                        pass
                if _v5_pool:


                    ok, why = sb_v4.combined_verdict(
                        g, val_ids,
                        int(getattr(cfg, "sb_gate_min_margin_combined", 3)),
                        int(getattr(cfg, "sb_gate_max_harm", 2)),
                        dual_subset=_dual_on)
                else:
                    ok, why = sb_v4.gate_verdict(
                        g, int(getattr(cfg, "sb_gate_min_margin", 1)),
                        int(getattr(cfg, "sb_gate_max_harm", 2)))






                if not _v5_pool and not ok and getattr(
                        cfg, "sb_gate_train_evidence", False) \
                        and g["margin"] >= 0 \
                        and g["losses"] <= int(getattr(
                            cfg, "sb_gate_max_harm", 2)):
                    pool_ids = {f["id"] for f in pool}
                    holdout = [it for it in self.train_items
                               if str(it.get("id")) not in pool_ids][:48]
                    if train_base_by_id is None:


                        train_base_by_id = {
                            str(r.get("id")): r for r in sb_v4.run_gate_leg(
                                holdout, manual, cfg,
                                os.path.join(gate_dir, "train_base"),
                                "train-base", temperature=gate_temp)}
                    tg = sb_v4.paired_gate(
                        holdout, None, cand, cfg, gate_dir, f"p{i}_train",
                        hygiene=hygiene, base_by_id=train_base_by_id,
                        temperature=gate_temp)
                    ok, why = sb_v4.train_evidence_verdict(
                        g, tg, int(getattr(cfg, "sb_gate_max_harm", 2)))
                rec.setdefault("sb_gate_log", []).append(
                    {"patch": (" ‖ ".join(p["rule"][:100] for p in grp)
                               if len(grp) > 1 else grp[0]["rule"][:120]),
                     "cluster": grp[0].get("cluster", "") if len(grp) > 1
                     else "",
                     "verdict": why})
                print(f"  [sb_v4] gate p{i}: {why} | "
                      f"{grp[0]['rule'][:80]}"
                      + (f"  (+{len(grp) - 1} cluster-mates)"
                         if len(grp) > 1 else ""), flush=True)
                if ok:
                    for p in grp:
                        accepted.append({**p, "gate": {k: g[k] for k in
                                                       ("wins", "losses",
                                                        "margin",
                                                        "excluded")}})
                    committed = cand
                elif _rej_on:
                    for p in grp:
                        rej_mem = sb_v4.rejection_memory_append(
                            rej_mem, p["rule"], why,
                            int(getattr(cfg, "sb_rejection_memory_max",
                                        20)))


            if accepted:
                base_hard = sum(int(r.get("hard") or 0)
                                for r in base_leg
                                if not sb_v4.is_infra_failure(r))
                ckpt_leg = sb_v4.run_gate_leg(
                    gate_items, committed, cfg,
                    os.path.join(gate_dir, "checkpoint"), "checkpoint",
                    temperature=gate_temp)
                ckpt_hard = sum(int(r.get("hard") or 0)
                                for r in ckpt_leg
                                if not sb_v4.is_infra_failure(r))
                if _v5_pool:





                    _fm, _fw, _fl = sb_v4.fuse_paired_margin(
                        base_leg, ckpt_leg)
                    _fuse_fire = _fm < 0
                    print(f"  [sb_v4] fuse check (paired): "
                          f"+{_fw}/-{_fl} margin {_fm} "
                          f"(absolute {ckpt_hard} vs {base_hard})",
                          flush=True)
                else:
                    _fuse_fire = ckpt_hard < base_hard
                if _fuse_fire:
                    print(f"  [sb_v4] interaction fuse: committed "
                          f"{ckpt_hard} < base {base_hard} on gate set — "
                          f"reverting all {len(accepted)} patches",
                          flush=True)
                    rec["sb_interaction_revert"] = True
                    accepted = []
                    ckpt_leg = base_leg
                else:
                    lib.set_shared(committed, Evidence(
                        epoch=epoch,
                        source_task_ids=[s for p in accepted
                                         for s in p.get("support", [])][:16],
                        lesson_texts=[p["rule"][:200] for p in accepted],
                        gate_delta=float(ckpt_hard - base_hard),
                        operator="rewrite", note="sb_v4_patch"))
                    lib.save()
                    manual = committed
            if not accepted and ckpt_leg is None:


                ckpt_leg = base_leg
        rec["accepted"] = bool(accepted) or (
            epoch == 1 and bool(lib.shared.content.strip()))
        rec["sb_patches_accepted"] = len(accepted)


        if getattr(cfg, "sb_best_checkpoint", False) and self.val_items:



            score_items = gate_items if _v5_pool else list(self.val_items)
            scores = lib.meta.setdefault("sb_val_scores", {})
            gate_scores = lib.meta.setdefault("sb_gate_scores", {}) \
                if _v5_pool else None
            _reuse = _same_result_pool(ckpt_leg, score_items)
            if _reuse:
                score_leg = ckpt_leg
            elif str(epoch) not in scores:

                score_leg = sb_v4.run_gate_leg(
                    score_items, manual, cfg,
                    os.path.join(epoch_dir, "val_score"), "val_score",
                    temperature=gate_temp)
            else:
                score_leg = None
            if score_leg is not None:
                h = sum(int(r.get("hard") or 0) for r in score_leg)
                s = sum(float(r.get("soft") or 0.0) for r in score_leg)
                rec_hard, rec_n = h, len(score_leg)
                if gate_scores is not None:
                    gate_scores[str(epoch)] = {
                        "hard": h, "n": len(score_leg),
                        "soft": round(s / max(1, len(score_leg)), 4)}
                    v_leg = [r for r in score_leg
                             if str(r.get("id")) in val_ids]
                    vh = sum(int(r.get("hard") or 0) for r in v_leg)
                    vs = sum(float(r.get("soft") or 0.0) for r in v_leg)
                    scores[str(epoch)] = {
                        "hard": vh, "n": len(v_leg),
                        "soft": round(vs / max(1, len(v_leg)), 4)}


                    if h > getattr(self, "_sb_v5_best_hard", -1):
                        self._sb_v5_best_hard = h
                        self._sb_no_high = 0
                    else:
                        self._sb_no_high = getattr(
                            self, "_sb_no_high", 0) + 1
                    rec["sb_combined_hard"] = f"{h}/{len(score_leg)}"
                else:
                    scores[str(epoch)] = {
                        "hard": h, "n": len(score_leg),
                        "soft": round(s / max(1, len(score_leg)), 4)}
                ck = os.path.join(epoch_dir, "checkpoint")
                os.makedirs(ck, exist_ok=True)
                with open(os.path.join(ck, "shared.md"), "w",
                          encoding="utf-8") as f:
                    f.write(manual)
                lib.save()
                rec["sb_val_hard"] = f"{rec_hard}/{rec_n}"
                print(f"  [sb_v4] val checkpoint: {rec_hard}/{rec_n} hard",
                      flush=True)

        if _rej_on:
            lib.meta["sb_rejection_memory"] = rej_mem
            lib.save()


    def _run_epoch(self, epoch: int, epoch_dir: str, rec: dict) -> None:
        cfg = self.cfg
        lib = self.library


        if lib.K == 0 and not lib.shared.content.strip():
            cold_n = min(cfg.batch_size, len(self.train_items))
            cold_items = coverage_cold_start(self.train_items, cold_n, cfg.seed + epoch)
            plan = {
                "selected_channels": [], "channel_budgets": {}, "channel_samples": {},
                "discovery_items": cold_items, "all_discovery_items": cold_items,
                "roles": self._cold_roles(),
            }
            print(f"\n  [epoch {epoch}] COLD START: coverage batch of {len(cold_items)}",
                  flush=True)
        else:
            plan = channel_cycle_sample(lib, self.train_items, cfg, epoch,
                                        router=self.router,
                                        residuals=self._last_residuals(),
                                        roles=self._fixed_roles())

        rec["n_discovery"] = len(plan["all_discovery_items"])
        rec["selected_channels"] = plan["selected_channels"]
        roles = plan["roles"]

        with open(os.path.join(epoch_dir, "plan.json"), "w") as f:
            json.dump({
                "selected_channels": plan["selected_channels"],
                "channel_budgets": plan["channel_budgets"],
                "n_discovery": len(plan["all_discovery_items"]),
                "n_gate": len(roles["gate"]), "n_anchor": len(roles["anchor"]),
                "n_audit": len(roles["audit"]),
            }, f, indent=2, ensure_ascii=False)


        rollout_dir = os.path.join(epoch_dir, "student_rollout")
        results = student_rollout(plan["all_discovery_items"], library=lib,
                                  router=self.router, cfg=cfg, out_dir=rollout_dir)
        hard, soft = compute_score(results)
        rec["rollout_hard"] = round(hard, 4)
        rec["rollout_n"] = len(results)
        rec["rollout_soft"] = round(soft, 4)
        print(f"  [epoch {epoch}] student rollout: hard={hard:.4f} n={len(results)}",
              flush=True)


        teacher_ref_dir = ""
        if cfg.teacher_mode in ("llm_rollout", "both"):
            failures = [r for r in results if not r.get("hard")]
            n_t = min(len(failures), max(2, int(cfg.teacher_rollout_threshold * len(plan["all_discovery_items"]))))
            if n_t > 0:
                t_items = [{**self._item_by_id(r["id"]), "id": r["id"]} for r in failures[:n_t]
                           if self._item_by_id(r["id"]) is not None]
                t_items = [t for t in t_items if t]
                if t_items:
                    teacher_ref_dir = os.path.join(epoch_dir, "teacher_rollout")
                    teacher_rollout(t_items, cfg=cfg, out_dir=teacher_ref_dir)



        teacher_trajectories: dict[str, list[dict]] = {}
        if getattr(cfg, "teacher_trajectory_mining", False):
            from .rollout import run_teacher_rollouts
            failures = [r for r in results if not r.get("hard")]

            items_by_id = {str(it["id"]): it for it in plan["all_discovery_items"]}
            failures_with_gf = []
            for r in failures:
                it = items_by_id.get(str(r["id"]))
                if it:
                    failures_with_gf.append({**it, "hard": r.get("hard"),
                                             "task_type": r.get("task_type"),
                                             "task_description": r.get("task_description")})









            if getattr(cfg, "sb_teacher_contrast", False):
                _fail_by_id = {str(r["id"]): r for r in failures}
                for _it in failures_with_gf:
                    _r = _fail_by_id.get(str(_it.get("id"))) or {}
                    _code_path = os.path.join(
                        rollout_dir, "predictions", str(_it["id"]), "code.py")
                    _code_tail = ""
                    try:
                        with open(_code_path, encoding="utf-8") as _f:
                            _code_tail = _f.read()[-1500:]
                    except Exception:  # noqa: BLE001
                        pass
                    _it["_student_failure"] = {
                        "fail_reason": str(_r.get("fail_reason") or ""),
                        "code_tail": _code_tail,
                    }
            if failures_with_gf:
                cache_dir = os.path.join(cfg.out_root, "teacher_trajectories")
                teacher_trajectories = run_teacher_rollouts(
                    failures_with_gf, cfg, cache_dir,
                    max_per_family=cfg.max_teacher_rollouts_per_family,
                )
                rec["teacher_trajectories"] = len(teacher_trajectories)

        self._teacher_trajectories = teacher_trajectories


        pred_dir = os.path.join(rollout_dir, "predictions")
        lesson_records = analyze_batch(results, lib, cfg,
                                      pred_dir=pred_dir,
                                      teacher_ref_dir=teacher_ref_dir,
                                      memory=self.memory)
        rec["n_lesson_tasks"] = len(lesson_records)
        all_lessons = [l for r in lesson_records for l in r["lessons"]]
        rec["n_lessons"] = len(all_lessons)


        self.memory.observe_lessons(all_lessons, epoch)



        v4_attr = bool(getattr(cfg, "evomoskill_v4", False)
                       and getattr(cfg, "attribution", False))
        diags: list = []
        if v4_attr:
            from .attribution import actionable, attribute_failures, save_diagnostics
            ledger = (self.memory.capability_ledger
                      if getattr(cfg, "capability_ledger", True) else {})
            diags = attribute_failures(results, lib, cfg, pred_dir=pred_dir,
                                       source="discovery", epoch=epoch,
                                       ledger=ledger)
            if diags:
                save_diagnostics(diags, epoch_dir)
            act = actionable(diags)
            rec["diagnoses"] = {c: sum(1 for d in diags if d["class"] == c)
                                for c in ("COVERAGE", "MISGUIDE", "MISSING",
                                          "ROUTING", "CAPABILITY", "BOUNDARY")}
            rec["actionable_diagnoses"] = [
                {"task_id": d["task_id"], "family": d["family"],
                 "class": d["class"]} for d in act]
            if getattr(cfg, "birth_queue", True):
                self._update_birth_queue(results, epoch, rec)






            if getattr(cfg, "birth_queue", True) \
                    and not (lib.K == 0 and not lib.shared.content.strip()):
                diags = self._force_birth_head_diags(diags, lib, epoch)
            rec["capability_ledger_size"] = len(ledger)
            print(f"  [epoch {epoch}][v4] attribution: {rec['diagnoses']} "
                  f"actionable={len(act)} ledger={len(ledger)}", flush=True)

        if not all_lessons and not (v4_attr and diags):
            rec["accepted"] = False
            rec["action"] = "skip_no_lessons"
            print("  [epoch] no lessons produced — skipping teach/gate", flush=True)
            return


        assignment = assign_lessons(all_lessons, lib, cfg)
        rec["route"] = {k: (len(v) if isinstance(v, list) else {kk: len(vv) for kk, vv in v.items()})
                        for k, v in assignment.items() if k != "drop"}
        with open(os.path.join(epoch_dir, "assignment.json"), "w") as f:
            json.dump(assignment, f, ensure_ascii=False, indent=2)





        cold_start = (lib.K == 0 and not lib.shared.content.strip())
        if cold_start:
            brief_pkg = aggregate_cold_start(assignment, lib, cfg)
        else:
            brief_pkg = aggregate(assignment, cfg)



        if v4_attr and diags and getattr(cfg, "diagnosis_briefs", True):
            from .aggregator import diagnosis_brief_pkg
            brief_pkg = diagnosis_brief_pkg(
                diags=diags, library=lib, cfg=cfg, memory=self.memory,
                birth_queue=(self._birth_queue()
                             if getattr(cfg, "birth_queue", True) else {}),
                repair_queue=(self._repair_queue()
                              if getattr(cfg, "p34_gate", False) else {}),
                lesson_brief_pkg=brief_pkg,
                birth_head=(self._birth_head(epoch)
                            if getattr(cfg, "birth_queue", True) else None),



                success_examples=(_qa_success_examples(results)
                                  if getattr(cfg, "qa_success_mining", False)
                                  else None))
            rec["diagnosis_briefs"] = True





            if all_lessons:
                from collections import defaultdict

                from .sampler import _norm_family
                fam_lessons: dict[str, list] = defaultdict(list)
                for l in all_lessons:
                    tt = _norm_family(str(l.get("source_task_type") or ""))
                    if tt and tt != "_unknown_":
                        fam_lessons[tt].append(l)
                for b in brief_pkg.get("new", []) or []:
                    fam = str(b.get("family") or "")
                    if fam and not b.get("source_lessons"):
                        b["source_lessons"] = fam_lessons.get(fam, [])[:8]








        if not cold_start:
            self._guarantee_teach_briefs(plan, brief_pkg, results, epoch, pred_dir, rec)
        rec["aggregate"] = {
            "shared": bool(brief_pkg.get("shared")),
            "routed": list(brief_pkg.get("routed", {}).keys()),
            "new": len(brief_pkg.get("new", []) or []),
        }
        with open(os.path.join(epoch_dir, "brief_pkg.json"), "w") as f:
            json.dump({k: (bool(v) if k != "routed" and k != "new" else
                           (list(v.keys()) if k == "routed" else len(v)))
                       for k, v in brief_pkg.items()}, f, ensure_ascii=False, indent=2)






        if cfg.skip_teach_zero_hit and not cold_start:
            self._prune_zero_hit_briefs(brief_pkg, epoch, rec)




        if not cold_start and int(getattr(cfg, "teach_stall_freeze", 0) or 0) > 0:
            self._prune_frozen_briefs(brief_pkg, plan, epoch, rec)




        if getattr(cfg, "p34_gate", False) and getattr(cfg, "repair_queue", False) \
                and not cold_start:
            self._inject_repair_briefs(plan, brief_pkg, results, epoch, rec)
        pkg = teach(brief_pkg, lib, cfg, pred_dir=pred_dir, memory=self.memory,
                    teacher_trajectories=teacher_trajectories)
        self._record_detox(pkg, epoch_dir)



        pkg = self._filter_overlapping_new(pkg, epoch, rec)







        slow_pending = self._merge_slow_pending(pkg, lib, epoch, rec)




        if getattr(cfg, "evomoskill_v4", False) \
                and getattr(cfg, "candidate_archive", True):
            self._archive_candidates(pkg, epoch_dir, epoch)
        rec["teach"] = {"shared": bool(pkg["shared"]),
                        "routed": list(pkg["routed"].keys()),
                        "new": bool(pkg["new"])}
        if not (pkg["shared"] or pkg["routed"] or pkg["new"]):
            rec["accepted"] = False
            rec["action"] = "skip_no_candidate"
            return
        with open(os.path.join(epoch_dir, "candidate_pkg.json"), "w") as f:
            json.dump({k: (v if k == "routed" else (bool(v) if k != "routed" else v))
                       for k, v in pkg.items()}, f, ensure_ascii=False, indent=2, default=str)


        writing_ids = {str(it["id"]) for it in plan["all_discovery_items"]}
        gr = evaluate_candidate(
            candidate_pkg=pkg, library=lib, cfg=cfg, router=self.router,
            roles=roles, epoch_dir=epoch_dir, writing_task_ids=writing_ids,
            stage1_ids=getattr(self, "_gate_stage1_ids", None))
        rec["gate"] = {"accept": gr.accept,
                       "local": gr.local,
                       "whole": gr.whole}
        with open(os.path.join(epoch_dir, "gate_result.json"), "w") as f:
            json.dump(gr.to_dict(), f, ensure_ascii=False, indent=2, default=str)





        commit_pkg = gr.committed_pkg if getattr(gr, "committed_pkg", None) else pkg
        dropped = getattr(gr, "dropped_channels", []) or []
        if dropped:
            rec["gate_dropped_channels"] = dropped


        prev_bodies: dict = {}
        if getattr(cfg, "p34_gate", False):
            prev_bodies["shared"] = (lib.shared.content or "")
            for rid in list((commit_pkg.get("routed") or {}).keys()):
                r = lib.by_id(rid)
                if r is not None:
                    prev_bodies[rid] = {"content": r.content or "",
                                        "route_card": r.route_card or "",
                                        "signature_keywords": list(r.signature_keywords or []),
                                        "version": r.version}
        if gr.accept:
            self._commit(commit_pkg, gr, epoch, rec)
            rec["action"] = "accept" + (" (partial)" if dropped else "")
            rec["accepted"] = True






            if getattr(cfg, "p34_gate", False) \
                    and getattr(cfg, "gate_baseline_memo", False):


                ct = getattr(gr, "committed_trials", None)
                if ct is not None:
                    from .baseline_store import BaselineStore
                    store = BaselineStore(cfg.out_root)
                    clone, trials = ct
                    n_rec = store.record_trials(
                        clone, trials, epoch,
                        tasks=list(roles.get("anchor") or roles.get("gate") or []))
                    rec["baseline_recorded"] = n_rec
                    print(f"  [epoch {epoch}] baseline store: +{n_rec} K-trial "
                          f"entries from the committed run (next epoch's "
                          f"baseline ≈ free)", flush=True)
            else:
                committed_runs = getattr(gr, "committed_runs", None) or []
                if committed_runs and getattr(cfg, "gate_fused", False) \
                        and getattr(cfg, "gate_baseline_memo", False):
                    from .baseline_store import BaselineStore
                    store = BaselineStore(cfg.out_root)
                    n_rec = sum(store.record_run(
                        run_lib, res, epoch,
                        tasks=list(roles.get("anchor") or roles.get("gate") or []))
                                for run_lib, res in committed_runs)
                    rec["baseline_recorded"] = n_rec
                    print(f"  [epoch {epoch}] baseline store: +{n_rec} entries from "
                          f"the committed run (next epoch's baseline ≈ free)", flush=True)




            if getattr(cfg, "p34_gate", False) \
                    and getattr(cfg, "compress_after_accept", False):
                self._p34_post_compress(commit_pkg, prev_bodies, gr, epoch, rec)


            if getattr(cfg, "p34_gate", False) \
                    and getattr(cfg, "channel_rollback", False):
                self._record_commit_ledger(commit_pkg, prev_bodies, gr, epoch)
            tag = f" (partial, dropped {','.join(dropped)})" if dropped else ""
            print(f"  [epoch {epoch}] COMMIT{tag} — K={lib.K} "
                  f"shared_tok={lib.shared_tokens()}", flush=True)
        else:
            rec["action"] = "reject"
            rec["accepted"] = False
            print(f"  [epoch {epoch}] REJECT — library unchanged", flush=True)
            self._mark_rejected(pkg, epoch)


            if getattr(cfg, "p34_gate", False) \
                    and getattr(cfg, "repair_queue", False):
                self._count_failed_repairs(pkg, epoch, rec)



        if getattr(cfg, "evomoskill_v4", False):
            try:
                self._v4_post_gate(pkg, gr, epoch, epoch_dir, rec)
            except Exception as e:  # noqa: BLE001 — bookkeeping must not kill training
                import traceback
                traceback.print_exc()
                rec["v4_post_gate_error"] = str(e)


        self._update_family_fr_and_stall(pkg, gr, epoch, rec)


        if getattr(cfg, "p34_gate", False):
            self._update_repair_queue(gr, epoch, rec)
            if getattr(cfg, "channel_rollback", False):
                self._check_rollback_ledger(gr, epoch, rec)


        self.memory.record_decision(accepted=gr.accept, pkg=pkg,
                                    gate_report={"whole": gr.whole}, epoch=epoch,
                                    channel_paths=getattr(self, "_candidate_paths", {}))


        self._consume_slow_pending(slow_pending, bool(gr.accept), epoch)



        if not gr.accept and getattr(gr, "dropped_channels", None):
            dropped_c = gr.dropped_channels
            self.memory.rejected_candidates.append({
                "epoch": epoch,
                "channels": [{"channel": dc,
                              "summary": ["dropped by attribution-driven partial "
                                          "commit; confirmation run failed"]}
                             for dc in dropped_c],
                "delta_mean": (gr.whole or {}).get("delta_mean", 0.0),
                "reason": "partial_commit_failed"})
            self.memory.rejected_candidates = \
                self.memory.rejected_candidates[-self.memory.max_rejected:]
        self.memory.save()


        self._last_residuals_val = self._compute_residuals(results)
        lib.save()






        self._retire_dead_experts(epoch, rec)


        if epoch % cfg.audit_every == 0 and lib.K > 0:
            noms = run_audit(lib, cfg, epoch)
            rec["audit_nominations"] = noms
            if noms:
                alog = apply_nominations(lib, noms, cfg, self.router, roles, epoch, epoch_dir)
                rec["audit_log"] = alog
                print(f"  [epoch {epoch}] audit: {len(noms)} nominations, "
                      f"{sum(1 for a in alog if a.get('committed'))} committed", flush=True)








        if (getattr(cfg, "use_slow_update", False) and not cold_start
                and lib.K > 0 and epoch % max(1, cfg.slow_update_every) == 0):
            from .slow_update import run_slow_update_cycle
            run_slow_update_cycle(self, epoch, epoch_dir, roles, rec)


    def _commit(self, pkg, gr, epoch, rec) -> None:
        lib = self.library
        ev_delta = (gr.whole or {}).get("delta_mean", 0.0)
        if pkg.get("shared"):
            ev = Evidence(epoch=epoch, source_task_ids=[l.get("source_task_id") for l in pkg["shared"].get("source_lessons", []) if l.get("source_task_id")],
                          lesson_texts=[l.get("text", "") for l in pkg["shared"].get("source_lessons", [])],
                          gate_delta=ev_delta, operator="rewrite")
            lib.set_shared(pkg["shared"]["content"], ev)
        for rid, c in pkg.get("routed", {}).items():
            ev = Evidence(epoch=epoch, source_task_ids=[l.get("source_task_id") for l in c.get("source_lessons", []) if l.get("source_task_id")],
                          lesson_texts=[l.get("text", "") for l in c.get("source_lessons", [])],
                          gate_delta=ev_delta, operator="rewrite")
            lib.replace_routed_content(rid, c["content"], c["route_card"],
                                       c["signature_keywords"], ev)
            r = lib.by_id(rid)
            if r is not None:
                r.gate_accepts += 1

        new_list = pkg.get("new") or []
        if isinstance(new_list, dict):
            new_list = [new_list]
        accepted = gr.new_candidates or []
        acc_ids = {nc["id"] for nc in accepted}
        if new_list and acc_ids:
            from .library import RoutedSkill

            for nc in new_list:
                aid = None

                for ac in accepted:
                    if ac.get("content") == nc.get("content"):
                        aid = ac["id"]
                        break
                if aid is None:
                    continue



                if not lib.capacity_available():
                    rec["birth_blocked_at_capacity"] = rec.get(
                        "birth_blocked_at_capacity", []) + [aid]
                    print(f"  [epoch {epoch}] birth {aid} blocked: at kmax capacity "
                          f"({lib.K}/{lib.kmax})", flush=True)
                    continue
                lessons = nc.get("source_lessons", [])
                sk = RoutedSkill(
                    id=aid, content=nc["content"], route_card=nc.get("route_card", ""),
                    signature_keywords=nc.get("signature_keywords", []),
                    support_task_ids=nc.get("support_task_ids", []),
                    born_epoch=epoch,
                    family=str(nc.get("family") or ""))
                if getattr(self.cfg, "evomoskill_v4", False):
                    sk.ab_verified = True

                ev = Evidence(epoch=epoch, source_task_ids=[l.get("source_task_id") for l in lessons if l.get("source_task_id")],
                              lesson_texts=[l.get("text", "") for l in lessons],
                              gate_delta=ev_delta, operator="birth")
                sk.add_evidence(ev)
                sk.record_lineage("birth", epoch)
                sk.gate_accepts += 1
                lib.add_routed(sk)
        lib.save()


    def _fixed_roles(self) -> dict[str, list[dict]]:
        """Roles with Gate/Anchor fixed (val+train combined, 48); Discovery = train
        minus audit minus the train-gate subset (source isolation)."""
        from .sampler import build_roles
        return build_roles(self.train_items, self.cfg, 0,
                           fixed_gate=self._fixed_gate or None,
                           fixed_anchor=self._fixed_anchor or None,
                           train_exclude_ids=self._train_gate_ids or None)

    def _cold_roles(self) -> dict[str, list[dict]]:
        """Cold-start roles: fixed val gate/anchor + discovery=train minus audit."""
        return self._fixed_roles()

    def _last_residuals(self) -> dict[str, int]:
        return getattr(self, "_last_residuals_val", {})

    def _compute_residuals(self, results: list[dict]) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in results:
            rid = r.get("routed_id")
            if not rid:
                continue
            if not r.get("hard"):
                out[rid] = out.get(rid, 0) + 1
        return out

    def _mark_rejected(self, pkg: dict, epoch: int) -> None:
        """Implementation of mark rejected."""
        for rid in pkg.get("routed", {}):
            r = self.library.by_id(rid)
            if r is not None:
                r.gate_rejects += 1
                r.last_epoch = epoch

    def _prune_zero_hit_briefs(self, brief_pkg: dict, epoch: int, rec: dict) -> None:
        """Implementation of prune zero hit briefs."""
        lib = self.library
        pruned = []
        for rid in list(brief_pkg.get("routed", {}).keys()):
            r = lib.by_id(rid)
            if r is not None and r.routing_hits == 0 and r.born_epoch < epoch:
                brief_pkg["routed"].pop(rid)
                pruned.append(rid)
        if pruned:
            rec["teach_skipped_zero_hit"] = pruned
            print(f"  [epoch {epoch}] teach skipped 0-hit experts: {pruned}",
                  flush=True)

    def _prune_frozen_briefs(self, brief_pkg: dict, plan: dict, epoch: int,
                             rec: dict) -> None:
        """Implementation of prune frozen briefs."""
        lib = self.library
        freeze = int(getattr(self.cfg, "teach_stall_freeze", 0) or 0)
        thr = int(getattr(self.cfg, "teach_trigger_recurring", 2) or 0)
        reg_trigger = bool(getattr(self.cfg, "teach_trigger_regression", True))



        repair_fams = set((lib.meta.get("repair_queue") or {}).keys()) \
            if getattr(self.cfg, "p34_gate", False) else set()
        frozen = []
        for rid in list(brief_pkg.get("routed", {}).keys()):
            r = lib.by_id(rid)
            if r is None:
                continue
            if int(getattr(r, "teaches_since_real_gain", 0)) < freeze:
                continue
            fam = self._dominant_family(rid)
            if fam in repair_fams:
                continue
            recurring = len(self._family_memory_patterns(plan, rid, top=20)) >= thr \
                if thr > 0 else True
            regressed = reg_trigger and fam in self._last_regressed_families
            if recurring or regressed:
                continue
            brief_pkg["routed"].pop(rid)
            frozen.append(f"{rid}(×{r.teaches_since_real_gain})")
        if frozen:
            rec["teach_frozen"] = frozen
            print(f"  [epoch {epoch}] [B5] teach frozen (no-op) for stalled "
                  f"experts w/o fresh trigger: {frozen}", flush=True)

    def _guarantee_teach_briefs(self, plan: dict, brief_pkg: dict,
                                results: list[dict], epoch: int,
                                pred_dir: str, rec: dict) -> None:
        """Implementation of guarantee teach briefs."""
        lib = self.library
        recurring_thr = int(getattr(self.cfg, "teach_trigger_recurring", 2) or 0)
        reg_trigger = bool(getattr(self.cfg, "teach_trigger_regression", True))
        forced: list[str] = []
        skipped_no_trigger: list[str] = []
        for rid in plan.get("selected_channels", []):
            if rid in (brief_pkg.get("routed") or {}):
                continue
            r = lib.by_id(rid)
            if r is None or r.status != "active":
                continue
            fam = self._dominant_family(rid)
            recurring = self._family_has_recurring(rid, plan, recurring_thr)
            regressed = reg_trigger and fam in self._last_regressed_families
            if not (recurring or regressed):
                skipped_no_trigger.append(rid)
                continue
            sample_ids = {str(it["id"])
                          for it in plan.get("channel_samples", {}).get(rid, [])}
            chan_results = [res for res in results if str(res.get("id")) in sample_ids]
            rob_lessons: list[dict] = []
            if bool(getattr(self.cfg, "teach_robustness_hunt", False)):
                wins = [res for res in chan_results if res.get("hard")]
                n_w = int(getattr(self.cfg, "robustness_wins_per_channel", 2))
                if n_w > 0 and wins:
                    rob_lessons = analyze_robustness(wins[:n_w], lib, self.cfg,
                                                     pred_dir=pred_dir,
                                                     memory=self.memory)
            mem_pats = self._family_memory_patterns(plan, rid)
            brief = forced_checkup_brief(rid, chan_results, mem_pats, rob_lessons)
            brief_pkg.setdefault("routed", {})[rid] = brief
            forced.append(rid)
        if forced:
            rec["forced_teach"] = forced
            print(f"  [epoch {epoch}] [A1 teach-trigger] forced briefs for "
                  f"{forced}", flush=True)
        if skipped_no_trigger:
            rec["teach_skipped_no_trigger"] = skipped_no_trigger
            print(f"  [epoch {epoch}] [A1 teach-trigger] {len(skipped_no_trigger)} "
                  f"selected-but-0-lesson channel(s) NOT taught (no recurring "
                  f"pattern / no regression): {skipped_no_trigger}", flush=True)

    def _family_has_recurring(self, rid: str, plan: dict, thr: int) -> bool:
        """Implementation of family has recurring."""
        if thr <= 0:
            return True
        return len(self._family_memory_patterns(plan, rid, top=20)) >= thr

    def _dominant_family(self, rid: str) -> str:
        """Normalized task family this expert serves (for A1 regression + B5)."""
        from .gate import _dominant_type_of
        return _dominant_type_of(self.library, rid, self.cfg)

    def _update_family_fr_and_stall(self, pkg: dict, gr, epoch: int, rec: dict) -> None:
        """Implementation of update family fr and stall."""
        whole = (gr.whole if gr is not None else None) or {}
        fam_fr = whole.get("family_fr") or {}
        self._last_family_fr = fam_fr
        self._last_regressed_families = {
            t for t, d in fam_fr.items() if d.get("regress", 0) > d.get("fix", 0)}
        self._last_gate_had_case_level = bool(whole.get("case_level"))
        freeze = int(getattr(self.cfg, "teach_stall_freeze", 0) or 0)
        if freeze <= 0 or not fam_fr:
            return
        lib = self.library


        repair_fams = set((lib.meta.get("repair_queue") or {}).keys()) \
            if getattr(self.cfg, "p34_gate", False) else set()
        cand_rids = list((pkg.get("routed") or {}).keys())
        frozen_now: list[str] = []
        for rid in cand_rids:
            r = lib.by_id(rid)
            if r is None:
                continue
            fam = self._dominant_family(rid)
            if fam in repair_fams:
                continue
            fix = (fam_fr.get(fam) or {}).get("fix", 0)
            if fix and fix > 0:
                r.teaches_since_real_gain = 0
            else:
                r.teaches_since_real_gain = int(getattr(r, "teaches_since_real_gain", 0)) + 1
            if r.teaches_since_real_gain >= freeze:
                frozen_now.append(f"{rid}(×{r.teaches_since_real_gain})")
        if frozen_now:
            rec["teach_stall_frozen"] = frozen_now
            print(f"  [epoch {epoch}] [B5 stall-freeze] Rewrite frozen for "
                  f"{frozen_now} (teach no-op until new recurring pattern / "
                  f"operator)", flush=True)

    def _family_memory_patterns(self, plan: dict, rid: str, top: int = 5) -> list[dict]:
        """Top recurring cross-epoch failure patterns whose task types overlap this
        channel's family (material B for the forced checkup brief)."""
        def _norm(tt: str) -> str:
            t = str(tt or "").split("__")[-1]
            return t[:-len("_simple")] if t.endswith("_simple") else t
        items = plan.get("channel_samples", {}).get(rid, [])
        types = {_norm(it.get("task_type")) for it in items} - {""}
        pats = []
        for pat in self.memory.failure_patterns.values():
            tt = pat.get("task_types") or set()
            if not isinstance(tt, set):
                tt = set(tt)
            if types & {_norm(t) for t in tt}:
                pats.append(pat)
        pats.sort(key=lambda r: -int(r.get("count", 0)))
        return pats[:top]

    def _retire_dead_experts(self, epoch: int, rec: dict) -> None:
        """Implementation of retire dead experts."""
        if not getattr(self.cfg, "auto_retire_zero_hit", True):
            return
        lib = self.library
        retired = []
        for r in list(lib.active):






            if r.routing_hits == 0 and r.born_epoch < epoch - 1 \
                    and not getattr(r, "ab_verified", False):
                lib.retire(r.id, epoch, reason="0-hit dead expert (P24 auto-sweep)")
                retired.append(r.id)
        if retired:
            lib.save()
            rec["auto_retired"] = retired
            print(f"  [epoch {epoch}] auto-retired dead experts: {retired}", flush=True)

    def _filter_overlapping_new(self, pkg: dict, epoch: int, rec: dict) -> dict:
        """Implementation of filter overlapping new."""
        thr = getattr(self.cfg, "birth_overlap_threshold", 0.4)
        new_list = pkg.get("new") or []
        if not thr or thr <= 0 or not new_list or not self.library.active:
            return pkg
        from .library import tokenize
        from .sampler import _jaccard
        active_toks = [(r.id, tokenize(" ".join(r.signature_keywords or []) + " "
                                       + (r.route_card or "")))
                       for r in self.library.active]
        kept, dropped = [], []
        for nc in new_list:
            toks = tokenize(" ".join(nc.get("signature_keywords", []) or []) + " "
                            + str(nc.get("route_card") or ""))
            best_id, best_sim = None, 0.0
            for rid, rtoks in active_toks:
                sim = _jaccard(toks, rtoks)
                if sim > best_sim:
                    best_id, best_sim = rid, sim
            if toks and best_sim > thr:
                dropped.append({"card": str(nc.get("route_card", ""))[:80],
                                "overlaps": best_id, "sim": round(best_sim, 3)})
            else:
                kept.append(nc)
        if dropped:
            pkg["new"] = kept
            rec["birth_overlap_dropped"] = dropped
            print(f"  [epoch {epoch}] birth overlap guard: dropped {len(dropped)} "
                  f"duplicate candidate(s) {dropped}", flush=True)
        return pkg

    def _item_by_id(self, tid: str) -> dict | None:
        for it in self.train_items:
            if str(it.get("id")) == str(tid):
                return it
        return None


    def _merge_slow_pending(self, pkg: dict, lib: SkillLibrary, epoch: int,
                            rec: dict) -> dict | None:
        """Load slow_pending.json (written by the last slow_update cycle) and merge
        its protected-block guidance into the teach candidate package so the gate
        evaluates it. Returns the pending dict (None if no pending). The caller
        consumes (deletes) the file after the gate regardless of accept/reject."""
        if not getattr(self.cfg, "slow_update_gated", False):
            return None
        from .library import replace_protected_field
        from .slow_update import _family_expert_map
        pending_path = os.path.join(self.cfg.out_root, "slow_pending.json")
        if not os.path.exists(pending_path):
            return None
        try:
            with open(pending_path, encoding="utf-8") as f:
                pending = json.load(f)
        except Exception:
            return None
        if not pending or pending.get("status") != "pending_gated":
            return None
        fam_map = _family_expert_map(lib)
        slow_channels: list[str] = []

        sg = str(pending.get("shared_guidance") or "").strip()
        if sg:
            base = pkg.get("shared")
            if base and (base.get("content") or "").strip():
                cur = base["content"]
            else:
                cur = lib.shared.content
            merged = replace_protected_field(cur, "shared", sg)
            pkg["shared"] = {
                "content": merged,
                "route_card": (base or {}).get("route_card", ""),
                "signature_keywords": (base or {}).get("signature_keywords", []),
                "source_lessons": (base or {}).get("source_lessons", []),
                "change_summary": (base or {}).get("change_summary", [])
                                   + [f"[slow_update e{pending.get('produced_epoch')}] shared guidance"],
                "brief_summary": (base or {}).get("brief_summary", ""),
                "patch_mode": (base or {}).get("patch_mode", False),
                "slow": True,
            }
            slow_channels.append("shared")

        for fam, rules in (pending.get("family_rules") or {}).items():
            rid = fam_map.get(fam)
            if not rid:
                continue
            r = lib.by_id(rid)
            if r is None:
                continue
            base = pkg.get("routed", {}).get(rid)
            if base and (base.get("content") or "").strip():
                cur = base["content"]
            else:
                cur = r.content
            merged = replace_protected_field(cur, "routed", str(rules or "").strip())
            pkg.setdefault("routed", {})[rid] = {
                "content": merged,
                "route_card": (base or {}).get("route_card", r.route_card),
                "signature_keywords": (base or {}).get("signature_keywords",
                                                       r.signature_keywords),
                "source_lessons": (base or {}).get("source_lessons", []),
                "change_summary": (base or {}).get("change_summary", [])
                                   + [f"[slow_update e{pending.get('produced_epoch')}] {fam} core rules"],
                "brief_summary": (base or {}).get("brief_summary", ""),
                "patch_mode": (base or {}).get("patch_mode", False),
                "slow": True,
            }
            slow_channels.append(f"routed:{rid}({fam})")
        if slow_channels:
            rec["slow_merged"] = {"produced_epoch": pending.get("produced_epoch"),
                                  "channels": slow_channels,
                                  "categories": pending.get("categories")}
            print(f"  [epoch {epoch}] [B6] merged slow_update guidance into the "
                  f"candidate package: {slow_channels} (gate will decide)", flush=True)
        return pending

    def _consume_slow_pending(self, pending: dict | None, accepted: bool,
                              epoch: int) -> None:
        """One-shot: delete slow_pending.json after the gate. On reject, memoize the
        dropped guidance as a do-not-fix candidate (B5/B6 cross-epoch memory)."""
        if not pending:
            return
        pending_path = os.path.join(self.cfg.out_root, "slow_pending.json")
        try:
            os.remove(pending_path)
        except FileNotFoundError:
            pass
        if not accepted:
            self.memory.rejected_candidates.append({
                "epoch": epoch,
                "channels": [{"channel": f"slow_update(e{pending.get('produced_epoch')})",
                              "summary": ["slow guidance REJECTED by the fused gate "
                                          "(case-level verdict failed)"]}],
                "delta_mean": 0.0,
                "reason": "slow_update_gated_reject",
            })
            self.memory.rejected_candidates = \
                self.memory.rejected_candidates[-self.memory.max_rejected:]
            self.memory.save()
            print(f"  [epoch {epoch}] [B6] slow_update guidance REJECTED by gate — "
                  f"dropped + memoized (do-not-fix)", flush=True)
        else:
            print(f"  [epoch {epoch}] [B6] slow_update guidance COMMITTED via gate",
                  flush=True)


    def _family_pool_items(self, fam: str) -> list[dict]:
        """Fixed gate-pool items of one family (family-normalized match)."""
        from .sampler import _norm_family
        return [it for it in self._fixed_gate
                if _norm_family(it.get("task_type")) == fam]

    def _expert_for_family(self, fam: str):
        for r in self.library.active:
            if self._dominant_family(r.id) == fam:
                return r
        return None

    def _repair_queue(self) -> dict:
        return self.library.meta.setdefault("repair_queue", {})

    def _rollback_ledger(self) -> dict:
        return self.library.meta.setdefault("rollback_ledger", {})

    def _update_repair_queue(self, gr, epoch: int, rec: dict) -> None:
        """Family floor: a family scoring below the floor ON THE
        BASELINE SIDE (i.e. the current library's own ability) enters the
        repair queue; families at/above the floor leave it."""
        fam_scores = getattr(gr, "family_scores", None) or {}
        if not fam_scores:
            return
        floor = int(getattr(self.cfg, "family_floor", 4) or 0)
        if floor <= 0:
            return
        queue = self._repair_queue()
        entered, exited = [], []
        for fam, d in fam_scores.items():
            if fam in ("", "_unknown_"):
                continue
            score = float(d.get("old", d.get("new", 0.0)))
            if score < floor:
                if fam not in queue:
                    queue[fam] = {"attempts": 0, "since": epoch}
                    entered.append(f"{fam}({score:.1f}/{d.get('n')})")
            elif fam in queue:
                queue.pop(fam)
                exited.append(fam)
        if entered:
            rec["repair_queue_entered"] = entered
            print(f"  [epoch {epoch}] [P34 repair] below floor ({floor}): "
                  f"{entered} → repair queue", flush=True)
        if exited:
            rec["repair_queue_exited"] = exited
            print(f"  [epoch {epoch}] [P34 repair] reached floor: {exited} "
                  f"— out of queue", flush=True)

    def _inject_repair_briefs(self, plan, brief_pkg, results, epoch, rec) -> None:
        """Every queued (below-floor) family gets a teach brief this epoch —
        tagged repair=True (lenient family gate) and, after
        repair_max_rounds failed attempts, full_rewrite=True (from-scratch
        body). Below-floor families can never be frozen out."""
        queue = self._repair_queue()
        if not queue:
            return
        from .aggregator import forced_checkup_brief
        max_rounds = int(getattr(self.cfg, "repair_max_rounds", 3) or 3)
        injected = []
        for fam, q in queue.items():
            r = self._expert_for_family(fam)
            if r is None:
                continue
            rid = r.id
            full_rewrite = int(q.get("attempts", 0)) >= max_rounds
            existing = (brief_pkg.get("routed") or {}).get(rid)
            if existing is not None:
                existing["repair"] = True
                if full_rewrite:
                    existing["full_rewrite"] = True
                injected.append(f"{rid}(existing+repair)")
                continue
            sample_ids = {str(it["id"])
                          for it in plan.get("channel_samples", {}).get(rid, [])}
            chan_results = [res for res in results if str(res.get("id")) in sample_ids]
            if not chan_results:
                fam_ids = {str(it["id"]) for it in self._family_pool_items(fam)}
                chan_results = [res for res in results
                                if str(res.get("id")) in fam_ids]
            mem_pats = self._family_memory_patterns(plan, rid, top=8)
            brief = forced_checkup_brief(rid, chan_results, mem_pats, [])
            brief["repair"] = True
            if full_rewrite:
                brief["full_rewrite"] = True
            brief_pkg.setdefault("routed", {})[rid] = brief
            injected.append(f"{rid}({'full_rewrite' if full_rewrite else 'repair'})")
        if injected:
            rec["repair_briefs"] = injected
            print(f"  [epoch {epoch}] [P34 repair] briefs injected: {injected}",
                  flush=True)

    def _count_failed_repairs(self, pkg, epoch, rec) -> None:
        """REJECT of a repair-tagged candidate = one failed repair attempt."""
        queue = self._repair_queue()
        if not queue:
            return
        bumped = []
        for rid, c in (pkg.get("routed") or {}).items():
            if not isinstance(c, dict) or not c.get("repair"):
                continue
            fam = self._dominant_family(rid) or str(c.get("family") or "")
            if fam in queue:
                queue[fam]["attempts"] = int(queue[fam].get("attempts", 0)) + 1
                bumped.append(f"{fam}(attempt {queue[fam]['attempts']})")
        if bumped:
            rec["repair_attempts"] = bumped
            print(f"  [epoch {epoch}] [P34 repair] failed attempts: {bumped}",
                  flush=True)


    def _birth_queue(self) -> dict:
        """Queue families without experts for at most one birth proposal per round."""
        return self.library.meta.setdefault("birth_queue", {})

    def _update_birth_queue(self, results: list[dict], epoch: int,
                            rec: dict) -> None:
        from .gate import _dominant_type_of
        from .sampler import _norm_family
        lib = self.library
        covered: set[str] = set()
        for r in lib.active:
            fam = _dominant_type_of(lib, r.id, self.cfg)
            if fam:
                covered.add(fam)
        queue = self._birth_queue()
        fam_fail: dict[str, int] = {}
        for res in results:
            if res.get("hard"):
                continue
            fam = _norm_family(str(res.get("task_type") or ""))
            if fam and fam != "_unknown_":
                fam_fail[fam] = fam_fail.get(fam, 0) + 1
        changed = []
        for fam in list(queue):
            if fam in covered:
                queue.pop(fam)
                changed.append(f"{fam}(covered→out)")
        for fam, n in sorted(fam_fail.items(), key=lambda kv: -kv[1]):
            if fam in covered:
                continue
            q = queue.setdefault(fam, {"attempts": 0, "since": epoch,
                                       "failures": 0})
            if int(q.get("failures", 0)) != n:
                q["failures"] = n
                changed.append(f"{fam}(fail={n})")
        if changed:
            rec["birth_queue"] = {k: dict(v) for k, v in queue.items()}
            print(f"  [epoch {epoch}][v4 birth queue] {changed} "
                  f"queue={list(queue)}", flush=True)

    def _birth_head(self, epoch: int) -> str:
        """Queue head family for this epoch's single NEW slot, honoring
        cooldowns: a family whose escalated full-rewrite attempt also failed
        steps back for birth_cooldown_epochs so stronger-lever families get
        the slot. Falls back to the earliest-cooling-down family when every
        family is in cooldown."""
        queue = self._birth_queue()
        if not queue:
            return ""





        _no_card = set(getattr(getattr(self, "cfg", None),
                               "no_card_families", None) or [])
        if _no_card:
            queue = {f: q for f, q in queue.items() if f not in _no_card}
            if not queue:
                return ""
        avail = [(f, q) for f, q in queue.items()
                 if int(q.get("cooldown_until", 0) or 0) <= epoch]
        if not avail:
            avail = sorted(queue.items(),
                           key=lambda kv: (int(kv[1].get("cooldown_until", 0) or 0),
                                           kv[0]))[:1]
        avail.sort(key=lambda kv: (-int(kv[1].get("failures", 0) or 0), kv[0]))
        return avail[0][0]

    def _force_birth_head_diags(self, diags: list, lib, epoch: int) -> list:
        """Force a birth application for the queue-head family when
        this epoch's diagnoses don't cover it. Materials = the family's fixed
        pool task goals (task definitions — whitelisted, zero rollouts).
        At most one forced family (the highest-ranked uncovered queue entry),
        so each round adds at most one expert."""
        from .gate import _dominant_type_of
        queue = self._birth_queue()
        if not queue:
            return diags
        covered: set = set()
        for r in lib.active:
            fam = _dominant_type_of(lib, r.id, self.cfg)
            if fam:
                covered.add(fam)
        head = self._birth_head(epoch)
        if not head or head in covered:
            return diags
        if any(d.get("family") == head for d in diags):
            return diags
        q = queue[head]
        items = self._family_pool_items(head)
        attempts = int(q.get("attempts", 0))
        synth = []
        for i, it in enumerate(items):
            synth.append({
                "task_id": f"birthq_{head}_{i}",
                "goal": str(it.get("task_description") or ""),
                "family": head, "class": "COVERAGE",
                "source": "birth_queue", "epoch": epoch,
                "adjudicated_by": "deterministic",
                "culprit_rule": "", "culprit_channel": "",
                "missing_rule": "", "evidence_steps": [],
                "fix_direction": f"birth queue: family '{head}' still has "
                                 f"no expert after {attempts} attempt(s) "
                                 f"— write the family expert",
                "mechanical": {},
            })
        if synth:
            print(f"  [epoch {epoch}][v4 birth queue] head family '{head}' "
                  f"has no fresh diagnosis this epoch — forcing a birth "
                  f"application from {len(synth)} pool-task goals "
                  f"(attempt {attempts + 1})", flush=True)
            return diags + synth
        return diags

    def _record_detox(self, pkg: dict, epoch_dir: str) -> None:
        """Implementation of record detox."""
        entries: list[dict] = []

        def _scan(cand: dict | None, channel: str) -> None:
            d = (cand or {}).get("detox") or {}
            if int(d.get("stripped") or 0):
                entries.append({"channel": channel,
                                "stripped": int(d["stripped"]),
                                "markers": d.get("markers", [])})

        if pkg.get("shared"):
            _scan(pkg["shared"], "shared")
        for rid, c in (pkg.get("routed") or {}).items():
            _scan(c, f"routed:{rid}")
        for i, c in enumerate(pkg.get("new") or []):
            _scan(c, f"new:{i}:{(c or {}).get('family', '')}")
        for c in pkg.get("shared_variants") or []:
            _scan(c, f"shared_variant:{(c or {}).get('variant_idx')}")
        for rid, cs in (pkg.get("routed_variants") or {}).items():
            for c in cs or []:
                _scan(c, f"routed:{rid}:variant:{(c or {}).get('variant_idx')}")
        if not entries:
            return
        p = os.path.join(epoch_dir, "detox_diff.json")
        existing: list = []
        if os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as f:
                    existing = json.load(f) or []
            except Exception:  # noqa: BLE001
                existing = []
        existing.extend(entries)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)

    def _archive_candidates(self, pkg: dict, epoch_dir: str, epoch: int) -> None:
        """Archive candidate text under epochs/eXX/candidates/."""
        cdir = os.path.join(epoch_dir, "candidates")
        os.makedirs(cdir, exist_ok=True)
        self._candidate_paths = {}

        def _dump(name: str, c: dict) -> str:
            mp = os.path.join(cdir, f"{name}.md")
            jp = os.path.join(cdir, f"{name}.json")
            try:
                with open(mp, "w", encoding="utf-8") as f:
                    f.write(str(c.get("content") or ""))
                meta = {"epoch": epoch}
                for k in ("kind", "id", "family", "repair", "birth",
                          "full_rewrite", "patch_mode", "change_summary",
                          "brief_summary", "target_diagnoses",
                          "family_section", "wip_based", "routing_card_only",
                          "rejection_response"):
                    if k in c:
                        meta[k] = c.get(k)
                with open(jp, "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False, indent=2,
                              default=str)
                return mp
            except Exception:  # noqa: BLE001
                return ""

        if pkg.get("shared"):
            self._candidate_paths["shared"] = _dump("shared", pkg["shared"])
        for rid, c in (pkg.get("routed") or {}).items():
            if isinstance(c, dict):
                self._candidate_paths[f"routed:{rid}"] = _dump(
                    f"routed_{rid}", c)
        new_list = pkg.get("new") or []
        if isinstance(new_list, dict):
            new_list = [new_list]
        for i, nc in enumerate(new_list):
            fam = str((nc or {}).get("family") or "") or f"idx{i}"
            self._candidate_paths[f"new:{fam}"] = _dump(f"new_{fam}", nc)

    def _v4_post_gate(self, pkg: dict, gr, epoch: int, epoch_dir: str,
                      rec: dict) -> None:
        """Birth-queue attempts, WIP bases, diagnosis-elimination accounting,
        family-section migration, gate-side lesion map."""
        cfg = self.cfg
        whole = (gr.whole if gr is not None else None) or {}
        verdicts = whole.get("channel_verdicts") or {}
        table = whole.get("task_table") or {}
        new_list = pkg.get("new") or []
        if isinstance(new_list, dict):
            new_list = [new_list]


        if getattr(cfg, "birth_queue", True) and new_list:
            queue = self._birth_queue()
            ids = list(getattr(gr, "new_candidate_ids", []) or [])
            acc_contents = {(a.get("content") or "").strip()
                            for a in (gr.new_candidates or [])} if gr.accept else set()
            for i, nc in enumerate(new_list):
                fam = str((nc or {}).get("family") or "")
                if not fam or fam not in queue:
                    continue
                accepted_nc = gr.accept and \
                    (nc.get("content") or "").strip() in acc_contents
                if accepted_nc:
                    queue.pop(fam, None)
                    self.memory.clear_wip_base(f"new:{fam}")
                    self._migrate_family_section(fam, epoch, rec)
                    print(f"  [epoch {epoch}][v4 birth] family '{fam}' expert "
                          f"COMMITTED — off the birth queue", flush=True)
                else:
                    queue[fam]["attempts"] = int(queue[fam].get("attempts", 0)) + 1
                    max_rounds = int(getattr(cfg, "birth_max_rounds", 3) or 3)
                    if queue[fam]["attempts"] >= max_rounds + 1:



                        cd = int(getattr(cfg, "birth_cooldown_epochs", 3) or 3)
                        queue[fam]["cooldown_until"] = epoch + cd
                        print(f"  [epoch {epoch}][v4 birth] family '{fam}' "
                              f"failed its full-rewrite escalation — cooldown "
                              f"until e{epoch + cd}", flush=True)
                    print(f"  [epoch {epoch}][v4 birth] family '{fam}' birth "
                          f"REJECTED (attempt {queue[fam]['attempts']})",
                          flush=True)


        elim_report: dict[str, dict] = {}
        if getattr(cfg, "diagnosis_elimination", True):
            def _elim(cand: dict) -> dict | None:
                targs = [str(t.get("task_id"))
                         for t in (cand or {}).get("target_diagnoses", []) or []
                         if t.get("task_id")]
                if not targs or not table:
                    return None
                elim = [t for t in targs if table.get(t, {}).get("stable_fix")]
                return {"targets": len(targs), "eliminated": len(elim),
                        "rate": round(len(elim) / len(targs), 3),
                        "eliminated_ids": elim}
            if pkg.get("shared"):
                e = _elim(pkg["shared"])
                if e:
                    elim_report["shared"] = e
            for rid, c in (pkg.get("routed") or {}).items():
                e = _elim(c)
                if e:
                    elim_report[f"routed:{rid}"] = e
            for i, nc in enumerate(new_list):
                e = _elim(nc)
                if e:
                    fam = str((nc or {}).get("family") or "")
                    elim_report[f"new:{fam or i}"] = e
            if elim_report:
                rec["diagnosis_elimination"] = elim_report
                print(f"  [epoch {epoch}][v4 elimination] "
                      f"{ {k: v['rate'] for k, v in elim_report.items()} }",
                      flush=True)



        if getattr(cfg, "wip_base", True):
            chans: list[tuple[str, dict, str]] = []
            if pkg.get("shared"):
                chans.append(("shared", pkg["shared"], "shared"))
            for rid, c in (pkg.get("routed") or {}).items():
                if isinstance(c, dict):
                    chans.append((f"routed:{rid}", c, f"routed:{rid}"))
            ids = list(getattr(gr, "new_candidate_ids", []) or [])
            for i, nc in enumerate(new_list):
                vkey = f"new:{ids[i]}" if i < len(ids) else None
                chans.append((f"new:{str((nc or {}).get('family') or '')}",
                              nc, vkey))
            stall_max = int(getattr(cfg, "wip_stall_rewrite", 3) or 3)
            for ch_key, cand, vkey in chans:
                if not isinstance(cand, dict):
                    continue
                committed = bool(gr.accept and vkey
                                 and (verdicts.get(vkey) or {}).get("accept"))
                if committed:
                    self.memory.clear_wip_base(ch_key)
                    continue
                v = verdicts.get(vkey or "") or {}
                if not v:
                    continue
                sfix = int(v.get("stable_fix", 0) or 0)
                sreg = int(v.get("stable_reg", 0) or 0)
                rate = (elim_report.get(ch_key) or {}).get("rate")
                prev = self.memory.get_wip_base(ch_key) or {}
                stall = int(prev.get("stall", 0))
                if rate is not None:
                    stall = 0 if rate > 0 else stall + 1
                if sfix > 0 or sreg == 0:
                    entry = {
                        "content": cand.get("content", ""),
                        "route_card": cand.get("route_card", ""),
                        "signature_keywords": cand.get("signature_keywords", []),
                        "family": cand.get("family", ""),
                        "epoch": epoch, "stable_fix": sfix,
                        "stable_reg": sreg, "stall": stall,
                        "target_diagnoses": cand.get("target_diagnoses", []),
                        "full_rewrite_next": stall >= stall_max,
                    }
                    self.memory.set_wip_base(ch_key, entry)
                    if entry["full_rewrite_next"]:
                        print(f"  [epoch {epoch}][v4 WIP] {ch_key}: diagnosis "
                              f"elimination 0 for {stall} rounds → next brief "
                              f"escalates to FULL REWRITE", flush=True)



        if getattr(cfg, "attribution", True):
            self._gate_side_attribution(epoch_dir, epoch, rec)

    def _migrate_family_section(self, fam: str, epoch: int, rec: dict) -> None:
        """The family's expert is born → its shared family section
        moves into the expert."""
        from .teacher import extract_family_section, remove_family_section
        lib = self.library
        sec = extract_family_section(lib.shared.content or "", fam)
        if not sec:
            return
        r = self._expert_for_family(fam)
        if r is not None:
            r.content = (r.content.rstrip()
                         + "\n\n## (migrated from the shared family section)\n"
                         + sec.strip() + "\n")
            lib._write_routed_body(r)
        ev = Evidence(epoch=epoch, source_task_ids=[], lesson_texts=[],
                      gate_delta=0.0, operator="rewrite",
                      note=f"v4: family section '{fam}' migrated to the "
                           f"newborn expert")
        lib.set_shared(remove_family_section(lib.shared.content or "", fam), ev)
        rec.setdefault("family_section_migrated", []).append(fam)
        print(f"  [epoch {epoch}][v4] family section '{fam}' migrated from "
              f"shared to expert {r.id if r else '?'}", flush=True)

    def _gate_side_attribution(self, epoch_dir: str, epoch: int,
                               rec: dict) -> None:
        """Re-attribute the gate BASELINE failures from their saved
        trajectories — the family lesion map on the gate side. Runs only on
        tasks whose conversations were actually recorded (memo-reused
        baselines have none)."""
        from .attribution import attribute_failures, save_diagnostics
        all_diags: list[dict] = []
        for tag in ("p34_s1", "p34_s2"):
            p = os.path.join(epoch_dir, f"{tag}_trials.json")
            if not os.path.exists(p):
                continue
            try:
                with open(p, encoding="utf-8") as f:
                    d = json.load(f)
            except Exception:  # noqa: BLE001
                continue
            base = (d.get("baseline") or [[]])
            tr0 = base[0] if base else []
            pred_dir = os.path.join(epoch_dir, f"{tag}_base_k0", "predictions")
            fails = []
            for r in tr0:
                if r.get("hard"):
                    continue
                cp = os.path.join(pred_dir, str(r.get("id")),
                                  "conversation.json")
                if os.path.exists(cp):
                    fails.append(r)
            if fails:
                all_diags.extend(attribute_failures(
                    fails, self.library, self.cfg, pred_dir=pred_dir,
                    source="gate", epoch=epoch, ledger={}))
        if all_diags:
            save_diagnostics(all_diags, epoch_dir, name="attribution_gate.json")
            rec["gate_diagnoses"] = len(all_diags)

    def _record_commit_ledger(self, commit_pkg, prev_bodies, gr, epoch) -> None:
        """Rollback ledger: remember the previous accepted
        version of each committed channel + its commit-time family score as
        the reference. Persisted in library.meta."""
        ledger = self._rollback_ledger()
        fam_scores = getattr(gr, "family_scores", None) or {}
        if commit_pkg.get("shared") and "shared" in prev_bodies:
            new_global = round(sum(float(d.get("new", 0.0))
                                   for d in fam_scores.values()), 3)
            ledger["shared"] = {"content": prev_bodies["shared"], "epoch": epoch,
                                "ref_score": new_global, "below_count": 0}
        for rid in (commit_pkg.get("routed") or {}):
            prev = prev_bodies.get(rid)
            if prev is None:
                continue
            fam = self._dominant_family(rid)
            ref = (fam_scores.get(fam) or {}).get("new")
            if ref is None:
                continue
            ledger[f"routed:{rid}"] = {
                "content": prev["content"], "route_card": prev["route_card"],
                "signature_keywords": prev["signature_keywords"],
                "version": prev["version"], "epoch": epoch,
                "family": fam, "ref_score": float(ref), "below_count": 0}
        if ledger:
            self.library.save()

    def _check_rollback_ledger(self, gr, epoch, rec) -> None:
        """Auto-revert a channel whose family score stays below its commit-time
        reference (beyond ρ) for rollback_patience consecutive gates."""
        ledger = self._rollback_ledger()
        if not ledger:
            return
        fam_scores = getattr(gr, "family_scores", None) or {}
        if not fam_scores:
            return
        rho = float(getattr(self.cfg, "rho_family", 1.0))
        patience = int(getattr(self.cfg, "rollback_patience", 2) or 2)
        rolled = []
        for ch in list(ledger.keys()):
            e = ledger[ch]
            if ch == "shared":
                cur = round(sum(float(d.get("old", 0.0))
                                for d in fam_scores.values()), 3)
            else:
                d = fam_scores.get(e.get("family") or "")
                if d is None:
                    continue
                cur = float(d.get("old", 0.0))
            if cur < float(e.get("ref_score", 0.0)) - rho:
                e["below_count"] = int(e.get("below_count", 0)) + 1
            else:
                e["below_count"] = 0
            if e["below_count"] < patience:
                continue
            ev = Evidence(epoch=epoch, source_task_ids=[], lesson_texts=[],
                          gate_delta=0.0, operator="rewrite",
                          note="P34 channel rollback: below commit-time "
                               "reference on consecutive gates")
            if ch == "shared":
                self.library.set_shared(e["content"], ev)
            else:
                rid = ch.split(":", 1)[1]
                try:
                    self.library.replace_routed_content(
                        rid, e["content"], e.get("route_card", ""),
                        e.get("signature_keywords", []), ev)
                except KeyError:
                    pass
            ledger.pop(ch)
            rolled.append(ch)
        if rolled:
            rec["rollback"] = rolled
            self.library.save()
            print(f"  [epoch {epoch}] [P34 rollback] reverted to previous "
                  f"accepted version: {rolled}", flush=True)

    def _p34_post_compress(self, commit_pkg, prev_bodies, gr, epoch, rec) -> None:
        """Length is judged AFTER acceptance. A committed channel that
        grew >×compress_trigger_ratio over its previous version is compressed
        toward ×compress_target_ratio, and the compressed body re-verified on
        the family gate (K trials @ gate temp). Compressed wins only if it
        holds within noise of the original; otherwise the original (longer)
        body stays. Compression NEVER blocks a repair."""
        cfg = self.cfg
        trigger = float(getattr(cfg, "compress_trigger_ratio", 1.5) or 0)
        target_ratio = float(getattr(cfg, "compress_target_ratio", 1.25) or 1.0)
        if trigger <= 0:
            return
        from .library import enforce_protected_block
        from .teacher import enforce_body_cap
        log_entries: list[dict] = []

        def _maybe_compress(channel: str, kind: str, rid: str | None,
                            prev_len: int, new_content: str) -> str | None:
            if prev_len <= 0 or len(new_content) <= prev_len * trigger:
                return None
            target = max(1, int(prev_len * target_ratio))
            comp, how = enforce_body_cap(new_content, target, kind=kind, cfg=cfg)
            if how not in ("compacted", "compacted_over_soft_cap") \
                    or not comp.strip() or comp.strip() == new_content.strip():
                log_entries.append({"channel": channel,
                                    "status": f"compress_failed({how})"})
                return None
            comp, _restored = enforce_protected_block(new_content, comp, kind)
            fam = self._dominant_family(rid) if rid else ""
            if not self._p34_reverify(kind, rid, fam, new_content, comp, epoch):
                log_entries.append({"channel": channel,
                                    "status": "kept_original (compressed lost score)"})
                return None
            log_entries.append({"channel": channel, "status": "compressed",
                                "chars": [len(new_content), len(comp)]})
            return comp

        for rid in (commit_pkg.get("routed") or {}):
            prev = prev_bodies.get(rid) or {}
            r = self.library.by_id(rid)
            if r is None:
                continue
            comp = _maybe_compress(rid, "routed", rid,
                                   len(prev.get("content") or ""), r.content or "")
            if comp is not None:
                ev = Evidence(epoch=epoch, source_task_ids=[], lesson_texts=[],
                              gate_delta=0.0, operator="rewrite",
                              note="P34 post-accept compression (re-verified)")
                self.library.replace_routed_content(rid, comp, r.route_card,
                                                    r.signature_keywords, ev)
                r2 = self.library.by_id(rid)
                if r2 is not None:
                    r2.record_lineage("compress", epoch)
        if commit_pkg.get("shared"):
            new_content = self.library.shared.content or ""
            comp = _maybe_compress("shared", "shared", None,
                                   len(prev_bodies.get("shared") or ""), new_content)
            if comp is not None:
                ev = Evidence(epoch=epoch, source_task_ids=[], lesson_texts=[],
                              gate_delta=0.0, operator="rewrite",
                              note="P34 post-accept compression (re-verified)")
                self.library.set_shared(comp, ev)
        if log_entries:
            rec["post_compress"] = log_entries
            self.library.save()
            print(f"  [epoch {epoch}] [P34 compress] {log_entries}", flush=True)

    def _p34_reverify(self, kind: str, rid: str | None, fam: str,
                      body_a: str, body_b: str, epoch: int) -> bool:
        """Compressed-vs-original family re-check: K trials @ gate temperature.
        Compressed is kept iff its total score ≥ original − ρ_family·K."""
        cfg = self.cfg
        import copy as _copy

        from .rollout import build_env_for_items, close_env, rollout_on_env
        cfg = _copy.copy(cfg)
        cfg.router_cache = False
        K = max(1, int(getattr(cfg, "gate_trials_k", 1) or 1))
        temp = getattr(cfg, "gate_temperature", None)
        rho = float(getattr(cfg, "rho_family", 1.0))
        items = list(self._fixed_gate) if kind == "shared" \
            else self._family_pool_items(fam)
        if not items:
            return False
        try:
            env = build_env_for_items(items, len(items), cfg.seed,
                                      history_length=int(getattr(
                                          cfg, "history_length", 2)))
        except Exception:  # noqa: BLE001
            env = None
        try:
            scores: dict[str, float] = {}
            for tag, body in (("orig", body_a), ("comp", body_b)):
                if kind == "shared":
                    clone = self.library.eval_clone(shared_override=body)
                else:
                    r = self.library.by_id(rid)
                    clone = self.library.eval_clone(routed_overrides={rid: {
                        "content": body, "route_card": r.route_card,
                        "signature_keywords": r.signature_keywords}})
                tot = 0.0
                for k_i in range(K):
                    d = os.path.join(cfg.out_root, "compress_reverify",
                                     f"e{epoch:02d}_{tag}_k{k_i}")
                    os.makedirs(d, exist_ok=True)
                    if env is not None:
                        res = rollout_on_env(env, items, library=clone,
                                             router=self.router, cfg=cfg,
                                             out_dir=d, temperature=temp)
                    else:
                        from .gate import _run_fresh_env
                        res = _run_fresh_env(items, clone, self.router, cfg, d)
                    tot += sum(float(x.get("hard", 0)) for x in res)
                scores[tag] = tot
            ok = scores["comp"] >= scores["orig"] - rho * K
            print(f"    [P34 reverify] {kind}:{rid or 'shared'} family={fam or 'pool'} "
                  f"orig={scores['orig']} comp={scores['comp']} "
                  f"(tol ρ·K={rho * K}) → {'keep compressed' if ok else 'keep original'}",
                  flush=True)
            return ok
        finally:
            if env is not None:
                close_env(env)

    def _promote_final(self) -> None:
        """Pick the best library snapshot by the audit split."""




        from .bench import is_spreadsheetbench as _is_sb



        if getattr(self.cfg, "sb_delivery_gate", False) \
                and getattr(self.cfg, "sb_patch_evolution", False) \
                and _is_sb():
            self._promote_final_sb_v5()
        elif getattr(self.cfg, "sb_best_checkpoint", False) \
                and getattr(self.cfg, "sb_patch_evolution", False) \
                and _is_sb():
            scores = self.library.meta.get("sb_val_scores") or {}
            last_ep = str(self.library.meta.get("epochs_completed", 0))
            if scores:
                best_ep = max(
                    scores, key=lambda e: (scores[e].get("hard", 0),
                                           scores[e].get("soft", 0.0)))
                ck_shared = os.path.join(
                    self.cfg.out_root, "epochs", f"e{int(best_ep):02d}",
                    "checkpoint", "shared.md")
                if best_ep != last_ep and os.path.exists(ck_shared):
                    cur_shared = os.path.join(self.cfg.out_root, "shared.md")
                    cur_lib = os.path.join(self.cfg.out_root, "library.json")
                    try:
                        if os.path.exists(cur_shared):
                            shutil.copy2(cur_shared, cur_shared.replace(
                                "shared.md", "shared_lastepoch.md"))
                        if os.path.exists(cur_lib):
                            shutil.copy2(cur_lib, cur_lib.replace(
                                "library.json", "library_lastepoch.json"))
                        with open(ck_shared, encoding="utf-8") as f:
                            best_body = f.read()
                        self.library.set_shared(best_body, Evidence(
                            epoch=int(best_ep), source_task_ids=[],
                            lesson_texts=[], operator="rewrite",
                            note=f"sb_best_checkpoint restore e{best_ep} "
                                 f"(val {scores[best_ep].get('hard')}/"
                                 f"{scores[best_ep].get('n')})"))
                        self.library.meta["sb_best_checkpoint"] = {
                            "epoch": int(best_ep), **scores[best_ep]}
                        print(f"  [sb_v4] best-checkpoint restore: e{best_ep} "
                              f"(val {scores[best_ep].get('hard')}/"
                              f"{scores[best_ep].get('n')}) over e{last_ep}; "
                              f"last-epoch files kept as *_lastepoch.*",
                              flush=True)
                    except OSError as e:
                        print(f"  [sb_v4] WARN: best-checkpoint restore "
                              f"failed ({e}) — delivering last epoch",
                              flush=True)

        self.library.save()
        atomic_write_json(os.path.join(self.cfg.out_root, "final_summary.json"), {
            "snapshot": self.library.snapshot_summary(),
            "epochs": sum(1 for rec in self.history if not rec.get("error")),
            "history": self.history,
        })
        print(f"\n  [final] K={self.library.K} shared_tok={self.library.shared_tokens()} "
              f"avg_routed_tok={round(self.library.avg_routed_tokens(),1)}", flush=True)




















    def _v5_family_ledger(self) -> dict:
        return self.library.meta.setdefault("v5_family_ledger", {})

    def _v5_apprentices(self) -> dict:
        return self.library.meta.setdefault("v5_apprentices", {})

    def _v5_birth_attempts(self) -> dict:
        return self.library.meta.setdefault("v5_birth_attempts", {})

    def _v5_cooldowns(self) -> dict:
        return self.library.meta.setdefault("v5_birth_cooldown", {})

    def _v5_exclude_ids(self) -> set:
        """Ids the audit + fixed gate roles already occupy — rotating
        measure sets must never touch them (source isolation)."""
        roles = self._fixed_roles()
        ids = {str(it["id"]) for it in roles.get("audit", [])}
        ids |= {str(it["id"]) for it in (self._fixed_gate or [])}
        return ids

    def _run_epoch_v5(self, epoch: int, epoch_dir: str, rec: dict) -> None:
        """Implementation of run epoch v5."""
        lib = self.library




        if getattr(self.cfg, "qa_precedents", False):
            try:
                _fam_all = self._v5_families()
                _missing = [f for f in _fam_all if not lib.precedents.get(f)]
                _att = lib.meta.setdefault("qa_precedents_attempts_by_family",
                                           {})




                _max_att = int(getattr(self.cfg,
                                       "qa_precedents_max_attempts", 3) or 3)
                _due = [f for f in _missing
                        if int(_att.get(f, 0) or 0) < _max_att]
                if _due:
                    self._v5_qa_precedents_op(epoch, epoch_dir, rec,
                                              only_families=_due)
            except Exception as e:  # noqa: BLE001 — precedents are an add-on;
                import traceback
                traceback.print_exc()
                rec["qa_precedents_error"] = str(e)
        cold = lib.K == 0 and not (lib.shared.content or "").strip()



        if getattr(self.cfg, "qa_library_cleanse", False):
            try:
                self._v6_qa_cleanse_op(epoch, epoch_dir, rec)
            except Exception as e:  # noqa: BLE001 — a cleanse flap must
                import traceback
                traceback.print_exc()
                rec["qa_cleanse_error"] = str(e)



        if getattr(self.cfg, "qa_rule_audit", False):
            try:
                self._v7_qa_rule_audit_op(epoch, epoch_dir, rec)
            except Exception as e:  # noqa: BLE001 — an audit flap must
                import traceback
                traceback.print_exc()
                rec["qa_rule_audit_error"] = str(e)


        if getattr(self.cfg, "qa_form_precedents", False):
            try:
                self._v7_qa_form_precedents_op(epoch, epoch_dir, rec)
            except Exception as e:  # noqa: BLE001 — mining must never
                import traceback
                traceback.print_exc()
                rec["qa_form_precedents_error"] = str(e)
        if cold:
            self._run_epoch_v5_cold(epoch, epoch_dir, rec)
        else:
            self._run_epoch_v5_steady(epoch, epoch_dir, rec)



        if getattr(self.cfg, "qa_val_guard", False):
            try:
                self._v6_qa_guard_op(epoch, epoch_dir, rec)
            except Exception as e:  # noqa: BLE001 — a guard flap must
                import traceback
                traceback.print_exc()
                rec["qa_val_guard_error"] = str(e)

    def _v5_qa_precedents_op(self, epoch: int, epoch_dir: str,
                             rec: dict,
                             only_families: list | None = None,
                             ores_override: dict | None = None,
                             count_attempts: bool = True) -> bool:
        """Implementation of v5 qa precedents op."""
        cfg = self.cfg
        lib = self.library
        from . import precedents as _prec
        _att = lib.meta.setdefault("qa_precedents_attempts_by_family", {})
        if count_attempts:
            for _f in (only_families or []):
                _att[_f] = int(_att.get(_f, 0) or 0) + 1
            lib.save()
        from .baseline_store import BaselineStore
        from .gate import _qa_flips, _ratchet_rows, _v5_save_trials
        from .sampler import _norm_family, global_rotating_set
        train_ids = {str(it.get("id")) for it in self.train_items}
        golds_by_id = {str(it.get("id")): [str(a) for a in
                                           (it.get("answers") or [])]
                       for it in self.train_items}
        max_cards = int(getattr(cfg, "qa_precedents_max_per_family", 3) or 3)
        max_chars = int(getattr(cfg, "qa_precedents_max_card_chars", 600)
                        or 600)
        if ores_override is not None:
            ores = {f: v for f, v in ores_override.items() if v}
        else:
            ores = _prec.mine_ore(self.train_items,
                                  f4=bool(getattr(cfg, "qa_precedents_f4_mine",
                                                  False)))
        if only_families is not None:
            ores = {f: v for f, v in ores.items() if f in set(only_families)}
        rec["qa_precedents_ore"] = {f: len(v) for f, v in ores.items()}
        mined: dict[str, list[dict]] = {}
        lint_rej: dict[str, list[str]] = {}
        for fam, fam_ores in sorted(ores.items()):
            try:
                cards = _prec.write_cards_for_family(
                    fam, fam_ores, max_cards=max_cards * 2)
            except Exception as e:  # noqa: BLE001 — teacher flap on one
                print(f"  [epoch {epoch}][v5-F] card writing failed for "
                      f"{fam}: {e}", flush=True)
                continue
            ok = []
            for c in cards:
                why_not = _prec.lint_card(c, train_ids=train_ids,
                                          golds_by_id=golds_by_id,
                                          max_card_chars=max_chars)
                if why_not:
                    lint_rej.setdefault(fam, []).append(why_not)
                    continue
                ok.append(c)
                if len(ok) >= max_cards:
                    break
            if ok:
                mined[fam] = ok
        rec["qa_precedents_mined"] = {f: len(v) for f, v in mined.items()}
        if lint_rej:
            rec["qa_precedents_lint_rejects"] = lint_rej
        if not mined:
            rec["qa_precedents"] = "mined nothing usable"
            print(f"  [epoch {epoch}][v5-F] precedent mining found no "
                  f"usable cards (ore={rec['qa_precedents_ore']})", flush=True)
            return False


        K = max(1, int(getattr(cfg, "ratchet_shared_k", 2) or 2))
        _pool_src = self.train_items
        if getattr(cfg, "qa_shared_pool_from_val", False) and self.val_items:
            _pool_src = list(self.val_items)
        glob = global_rotating_set(_pool_src, epoch, cfg,
                                   exclude_ids=self._v5_exclude_ids())
        if not glob:
            rec["qa_precedents"] = "no measurement pool"
            return False
        store = BaselineStore(cfg.out_root)
        ledger = {"baseline": 0, "candidate": 0}
        base_clone = lib.eval_clone()
        old_trials = self._v5_measure_arm(
            base_clone, glob, K, epoch_dir, "v5prec_base", None,
            store=store, ledger=ledger, epoch=epoch)
        cand_clone = lib.eval_clone()
        cand_clone.precedents = {f: [dict(c) for c in v]
                                 for f, v in lib.precedents.items()}
        for f, v in mined.items():
            cand_clone.precedents.setdefault(f, []).extend(
                dict(c) for c in v)
        new_trials = self._v5_measure_arm(
            cand_clone, glob, K, epoch_dir, "v5prec_cand", None,
            store=None, ledger=ledger, epoch=epoch, use_store=False,
            lkey="candidate")
        _v5_save_trials(epoch_dir, "v5prec", old_trials, new_trials)
        rows = _ratchet_rows(old_trials, new_trials)
        fam_of: dict[str, str] = {}
        for it in glob:
            fam_of[str(it.get("id"))] = _norm_family(str(
                it.get("task_type") or ""))
        fam_flips: dict[str, dict] = {}
        for tid, r in rows.items():
            k_ = max(1, len(r["old"]))
            fl = _qa_flips(sum(r["old"]) / k_, sum(r["new"]) / k_)
            if not fl:
                continue
            ent = fam_flips.setdefault(fam_of.get(tid, ""),
                                       {"cured": 0, "harmed": 0})
            ent["cured" if fl > 0 else "harmed"] += 1
        min_net = int(getattr(cfg, "qa_flip_min_net", 1) or 1)






        admitted: dict[str, list[dict]] = {}
        for fam, cards in mined.items():
            d = fam_flips.get(fam, {"cured": 0, "harmed": 0})
            if d["cured"] - d["harmed"] >= min_net and d["harmed"] == 0:
                admitted[fam] = cards
        rec["qa_precedents_flips"] = fam_flips
        rec["qa_precedents_admitted"] = sorted(admitted)
        if not admitted:
            rec["qa_precedents"] = ("gate rejected all families "
                                    f"(flips={fam_flips})")
            print(f"  [epoch {epoch}][v5-F] precedent GATE REJECT all: "
                  f"{fam_flips}", flush=True)
            return False
        for fam, cards in admitted.items():
            lib.precedents.setdefault(fam, [])
            lib.precedents[fam].extend(cards)
            lib.precedents[fam] = lib.precedents[fam][-max_cards:]
        lib.save()
        rec["qa_precedents"] = f"admitted {sorted(admitted)}"
        print(f"  [epoch {epoch}][v5-F] precedents ADMITTED for "
              f"{sorted(admitted)} (flips={fam_flips}, "
              f"cards={ {f: len(v) for f, v in admitted.items()} })",
              flush=True)
        return True

    def _v5_families(self) -> list:
        from .sampler import _norm_family, _task_type_of
        fams = sorted({_norm_family(_task_type_of(it))
                       for it in self.train_items})
        return [f for f in fams if f and f != "_unknown_"]

    def _v5_expert_for(self, fam: str):
        """Implementation of v5 expert for."""
        for rid, a in self._v5_apprentices().items():
            if a.get("family") == fam:
                r = self.library.by_id(rid)
                if r is not None and r.status == "active":
                    return r
        from .gate import _dominant_type_of
        for r in self.library.active:
            if _dominant_type_of(self.library, r.id, self.cfg) == fam:
                return r
        return None

    def _uncovered_families(self) -> list:
        """Implementation of uncovered families."""
        return [f for f in self._v5_families()
                if self._v5_expert_for(f) is None]


    def _v6_qa_cleanse_op(self, epoch: int, epoch_dir: str,
                          rec: dict) -> None:
        """Implementation of v6 qa cleanse op."""
        cfg = self.cfg
        lib = self.library
        if getattr(cfg, "bench", "alfworld") != "searchqa":
            return
        meta = lib.meta.setdefault("qa_cleanse", {})
        if meta.get("done") or int(meta.get("attempts", 0) or 0) >= 2:
            return
        meta["attempts"] = int(meta.get("attempts", 0) or 0) + 1
        from .baseline_store import BaselineStore
        from .gate import _qa_flips, _ratchet_rows, _v5_save_trials
        from .teacher import qa_cleanse_rewrite, qa_memorized_lines

        units = [("shared", "shared", lib.shared.content or "")]
        for r in lib.active:
            units.append(("routed", r.id, r.content or ""))
        hits_by_unit = {}
        for kind, cid, content in units:
            hits = qa_memorized_lines(content, cfg)
            if hits:
                hits_by_unit[(kind, cid)] = (content, hits)
        rec["qa_cleanse_hits"] = {f"{k}:{c}": len(h[1])
                                  for (k, c), h in hits_by_unit.items()}
        if not hits_by_unit:
            meta["done"] = True
            meta["result"] = "clean (no memorized-answer lines)"
            lib.save()
            rec["qa_cleanse"] = "clean"
            return
        print(f"  [epoch {epoch}][v6-M1] cleanse: memorized-answer lines "
              f"in { {f'{k}:{c}': len(h[1]) for (k, c), h in hits_by_unit.items()} }",
              flush=True)






        _drop_mode = bool(getattr(cfg, "qa_cleanse_drop_mode", False))
        rewrites: dict = {}
        lint_fail: list = []
        for (kind, cid), (content, hits) in hits_by_unit.items():
            newc = None
            if _drop_mode:
                drop_set = {ln for ln, _g in hits}
                kept = [ln for ln in content.splitlines()
                        if ln not in drop_set]
                newc = "\n".join(kept).strip()
                if not newc or qa_memorized_lines(newc, cfg):
                    newc = None
            else:
                for _try in range(2):
                    newc = qa_cleanse_rewrite(kind, cid, content, hits)
                    if not newc or not newc.strip():
                        newc = None
                        continue
                    if qa_memorized_lines(newc, cfg):
                        newc = None
                        continue
                    if len(newc) > len(content) * 1.15:
                        newc = None
                        continue
                    break
            if newc is None:
                lint_fail.append(f"{kind}:{cid}")
            else:
                rewrites[(kind, cid)] = newc
        if _drop_mode:
            rec["qa_cleanse_mode"] = "drop"
        if lint_fail:
            rec["qa_cleanse_lint_fail"] = lint_fail
        if not rewrites:
            meta["done"] = True
            meta["result"] = "teacher rewrite failed — kept original"
            lib.save()
            rec["qa_cleanse"] = meta["result"]
            return

        if not self.val_items:
            meta["done"] = True
            meta["result"] = "no val split — kept original"
            lib.save()
            rec["qa_cleanse"] = meta["result"]
            return
        K = max(1, int(getattr(cfg, "ratchet_shared_k", 2) or 2))
        pool = list(self.val_items)
        store = BaselineStore(cfg.out_root)
        ledger = {"baseline": 0, "candidate": 0}
        base_clone = lib.eval_clone()
        old_trials = self._v5_measure_arm(base_clone, pool, K, epoch_dir,
                                          "v6cleanse_base", None,
                                          store=store, ledger=ledger,
                                          epoch=epoch)
        shared_ov = rewrites.get(("shared", "shared"))
        routed_ov = {cid: {"content": newc}
                     for (kind, cid), newc in rewrites.items()
                     if kind == "routed"}
        cand_clone = lib.eval_clone(shared_override=shared_ov,
                                    routed_overrides=routed_ov)
        new_trials = self._v5_measure_arm(cand_clone, pool, K, epoch_dir,
                                          "v6cleanse_cand", None,
                                          store=None, ledger=ledger,
                                          epoch=epoch, use_store=False,
                                          lkey="candidate")
        _v5_save_trials(epoch_dir, "v6cleanse", old_trials, new_trials)
        rows = _ratchet_rows(old_trials, new_trials)
        cured = harmed = 0
        for _tid, r in rows.items():
            k_ = max(1, len(r["old"]))
            fl = _qa_flips(sum(r["old"]) / k_, sum(r["new"]) / k_)
            if fl > 0:
                cured += 1
            elif fl < 0:
                harmed += 1
        import math
        harm_cap = max(1, int(math.floor(len(rows) * 0.01)))
        accept = (cured - harmed >= 0) and harmed <= harm_cap
        rec["qa_cleanse_gate"] = {"pool": len(rows), "K": K,
                                  "cured": cured, "harmed": harmed,
                                  "harm_cap": harm_cap, "accept": accept}
        if not accept:
            meta["done"] = True
            meta["result"] = (f"gate rejected (cured {cured} / harmed "
                              f"{harmed} on {len(rows)} val tasks) — kept "
                              f"original")
            lib.save()
            rec["qa_cleanse"] = meta["result"]
            print(f"  [epoch {epoch}][v6-M1] cleanse GATE REJECT: "
                  f"{rec['qa_cleanse_gate']}", flush=True)
            return

        ev = Evidence(
            epoch=epoch, source_task_ids=[], lesson_texts=[],
            gate_delta=float(cured - harmed), operator="rewrite",
            note=("Answer-span cleanup: memorized-answer lines rewritten to "
                  "decision procedures (val-gated, zero-regression)"))
        if shared_ov is not None:
            lib.set_shared(shared_ov, ev)
        for (kind, cid), newc in rewrites.items():
            if kind != "routed":
                continue
            r = lib.by_id(cid)
            if r is None:
                continue
            lib.replace_routed_content(cid, newc, r.route_card,
                                       list(r.signature_keywords), ev)
        lib.router_cache.clear()
        meta["done"] = True
        meta["result"] = (f"cleansed {len(rewrites)} units "
                          f"({sorted(f'{k}:{c}' for (k, c) in rewrites)}); "
                          f"gate cured {cured} / harmed {harmed} on "
                          f"{len(rows)} val tasks")
        lib.save()
        rec["qa_cleanse"] = meta["result"]
        print(f"  [epoch {epoch}][v6-M1] cleanse COMMITTED: "
              f"{meta['result']}", flush=True)


    def _v7_qa_rule_audit_op(self, epoch: int, epoch_dir: str,
                             rec: dict) -> None:
        """Implementation of v7 qa rule audit op."""
        cfg = self.cfg
        if getattr(cfg, "bench", "alfworld") != "searchqa":
            return
        lib = self.library
        meta = lib.meta.setdefault("qa_rule_audit", {})
        if meta.get("done") or int(meta.get("attempts", 0) or 0) >= 2:
            return
        meta["attempts"] = int(meta.get("attempts", 0) or 0) + 1
        from .baseline_store import BaselineStore
        from .gate import _qa_flips, _ratchet_rows, _v5_save_trials
        from .teacher import qa_hardcode_lint_v2, qa_memorized_lines, qa_rule_audit_unit
        units = [("shared", "shared", lib.shared.content or "")]
        for r in lib.active:
            units.append(("routed", r.id, r.content or ""))
        max_units = max(1, int(getattr(cfg, "qa_rule_audit_max_units", 6)
                               or 6))
        units = units[:max_units]
        revised: dict = {}
        healthy: list = []
        failed: list = []
        for kind, cid, content in units:
            if not content.strip():
                continue
            out = qa_rule_audit_unit(kind, cid, content)
            if out is None:
                failed.append(f"{kind}:{cid} (teacher)")
                continue
            out = out.strip()
            if not out:
                healthy.append(f"{kind}:{cid}")
                continue
            if qa_memorized_lines(out, cfg):
                failed.append(f"{kind}:{cid} (memorized after audit)")
                continue
            if getattr(cfg, "qa_hardcode_lint_v2", False):
                _hit, _why = qa_hardcode_lint_v2(out, cfg)
                if _hit:
                    failed.append(f"{kind}:{cid} (lint: {_why[:60]})")
                    continue
            if not (0.5 * len(content) <= len(out) <= 1.15 * len(content)):
                failed.append(f"{kind}:{cid} (length out of band)")
                continue
            revised[(kind, cid)] = out
        rec["qa_rule_audit_healthy"] = healthy
        if failed:
            rec["qa_rule_audit_failed"] = failed
        if not revised:
            meta["done"] = True
            meta["result"] = (f"healthy {len(healthy)} / failed {len(failed)}"
                              " — library unchanged")
            lib.save()
            rec["qa_rule_audit"] = meta["result"]
            print(f"  [epoch {epoch}][v7-J] rule audit: {meta['result']}",
                  flush=True)
            return
        if not self.val_items:
            meta["done"] = True
            meta["result"] = "no val split — kept original"
            lib.save()
            rec["qa_rule_audit"] = meta["result"]
            return
        K = max(1, int(getattr(cfg, "ratchet_shared_k", 2) or 2))
        pool = list(self.val_items)
        store = BaselineStore(cfg.out_root)
        ledger = {"baseline": 0, "candidate": 0}
        base_clone = lib.eval_clone()
        old_trials = self._v5_measure_arm(base_clone, pool, K, epoch_dir,
                                          "v7audit_base", None,
                                          store=store, ledger=ledger,
                                          epoch=epoch)
        shared_ov = revised.get(("shared", "shared"))
        routed_ov = {cid: {"content": newc}
                     for (kind, cid), newc in revised.items()
                     if kind == "routed"}
        cand_clone = lib.eval_clone(shared_override=shared_ov,
                                    routed_overrides=routed_ov)
        new_trials = self._v5_measure_arm(cand_clone, pool, K, epoch_dir,
                                          "v7audit_cand", None,
                                          store=None, ledger=ledger,
                                          epoch=epoch, use_store=False,
                                          lkey="candidate")
        _v5_save_trials(epoch_dir, "v7audit", old_trials, new_trials)
        rows = _ratchet_rows(old_trials, new_trials)
        cured = harmed = 0
        for _tid, r in rows.items():
            k_ = max(1, len(r["old"]))
            fl = _qa_flips(sum(r["old"]) / k_, sum(r["new"]) / k_)
            if fl > 0:
                cured += 1
            elif fl < 0:
                harmed += 1
        import math
        harm_cap = max(1, int(math.floor(len(rows) * 0.01)))
        accept = (cured - harmed >= 0) and harmed <= harm_cap
        rec["qa_rule_audit_gate"] = {"pool": len(rows), "K": K,
                                     "cured": cured, "harmed": harmed,
                                     "harm_cap": harm_cap, "accept": accept}
        if not accept:
            meta["done"] = True
            meta["result"] = (f"gate rejected (cured {cured} / harmed "
                              f"{harmed} on {len(rows)} val tasks) — kept "
                              f"original")
            lib.save()
            rec["qa_rule_audit"] = meta["result"]
            print(f"  [epoch {epoch}][v7-J] rule audit GATE REJECT: "
                  f"{rec['qa_rule_audit_gate']}", flush=True)
            return
        ev = Evidence(
            epoch=epoch, source_task_ids=[], lesson_texts=[],
            gate_delta=float(cured - harmed), operator="rewrite",
            note=("Rule audit: contradictions/duplicates/stale "
                  "rules repaired (val-gated, zero-regression)"))
        if shared_ov is not None:
            lib.set_shared(shared_ov, ev)
        for (kind, cid), newc in revised.items():
            if kind != "routed":
                continue
            r = lib.by_id(cid)
            if r is None:
                continue
            lib.replace_routed_content(cid, newc, r.route_card,
                                       list(r.signature_keywords), ev)
        lib.router_cache.clear()
        meta["done"] = True
        meta["result"] = (f"audited {len(revised)} units "
                          f"({sorted(f'{k}:{c}' for (k, c) in revised)}); "
                          f"gate cured {cured} / harmed {harmed} on "
                          f"{len(rows)} val tasks")
        lib.save()
        rec["qa_rule_audit"] = meta["result"]
        print(f"  [epoch {epoch}][v7-J] rule audit COMMITTED: "
              f"{meta['result']}", flush=True)


    def _v7_qa_form_precedents_op(self, epoch: int, epoch_dir: str,
                                  rec: dict) -> None:
        """Write worked-example precedent cards for boundary-form failures."""
        cfg = self.cfg
        if getattr(cfg, "bench", "alfworld") != "searchqa":
            return
        lib = self.library
        every = max(1, int(getattr(cfg, "qa_form_precedents_every", 6) or 6))
        if (epoch - 1) % every != 0:
            return
        meta = lib.meta.setdefault("qa_form_precedents", {})
        if int(meta.get("attempts", 0) or 0) >= 2:
            return
        meta["attempts"] = int(meta.get("attempts", 0) or 0) + 1
        lib.save()
        fam = str(getattr(cfg, "qa_form_precedents_family", "qa_other")
                  or "qa_other")
        from . import precedents as _prec
        from .gate import _v5_k_trials
        from .sampler import _norm_family, _task_type_of, family_alias
        als = family_alias(fam)
        pool = [it for it in self.train_items
                if _norm_family(_task_type_of(it)) in als]
        import random as _rnd
        _rnd.Random(int(getattr(cfg, "seed", 42)) + epoch * 7919
                    ).shuffle(pool)
        cap = max(8, int(getattr(cfg, "qa_form_precedents_max_items", 120)
                         or 120))
        pool = pool[:cap]
        if not pool:
            rec["qa_form_precedents"] = "no family train items"
            return
        temp = getattr(cfg, "gate_temperature", None)
        ledger = {"candidate": 0}
        trials = _v5_k_trials(lib, pool, 1, temp,
                              os.path.join(epoch_dir, "v7form_mine"), None,
                              cfg, self.router, ledger, "candidate")
        by_id = {str(it.get("id")): it for it in pool}
        min_f1 = float(getattr(cfg, "qa_form_precedents_min_f1", 0.5) or 0.5)
        failures: list = []
        n_em0 = 0
        for r in (trials[0] if trials else []):
            if not r.get("agent_ok", True):
                continue
            em = float(r.get("em", r.get("hard", 0)) or 0)
            f1 = float(r.get("f1", r.get("soft", 0)) or 0)
            if em >= 1.0:
                continue
            n_em0 += 1
            if f1 >= min_f1:
                it = by_id.get(str(r.get("id")))
                if it is not None:
                    failures.append({"item": it,
                                     "pred": str(r.get("predicted_answer")
                                                 or "")})
        ores = _prec.f5_form_ores(failures, family=fam)
        rec["qa_form_precedents"] = {"pool": len(pool), "em0": n_em0,
                                     "boundary_failures": len(failures),
                                     "ores": len(ores)}
        print(f"  [epoch {epoch}][v7-F5] form mining {fam}: pool "
              f"{len(pool)} → EM=0 {n_em0} → boundary {len(failures)} → "
              f"ores {len(ores)}", flush=True)
        if not ores:
            return
        admitted = self._v5_qa_precedents_op(
            epoch, epoch_dir, rec, only_families=[fam],
            ores_override={fam: ores}, count_attempts=False)
        rec["qa_form_precedents"]["admitted"] = bool(admitted)


    def _v6_qa_guard_op(self, epoch: int, epoch_dir: str,
                        rec: dict) -> None:
        """Implementation of v6 qa guard op."""
        cfg = self.cfg
        lib = self.library
        if getattr(cfg, "bench", "alfworld") != "searchqa":
            return
        if not self.val_items:
            return
        every = max(1, int(getattr(cfg, "qa_val_guard_every", 4) or 4))
        meta = lib.meta.setdefault("qa_val_guard", {"history": []})
        hist: list = meta.setdefault("history", [])
        if hist and epoch - int(meta.get("last_epoch", -10 ** 9)) < every:
            return
        import copy

        from .baseline_store import BaselineStore
        from .gate import _qa_flips, _ratchet_rows, _v5_save_trials
        K = max(1, int(getattr(cfg, "qa_val_guard_k", 3) or 3))
        drop = float(getattr(cfg, "qa_val_guard_drop", 2.0) or 2.0)
        pool = list(self.val_items)
        store = BaselineStore(cfg.out_root)
        ledger = {"baseline": 0, "candidate": 0}
        cur_clone = lib.eval_clone()
        cur_trials = self._v5_measure_arm(cur_clone, pool, K, epoch_dir,
                                          "v6guard_cur", None, store=store,
                                          ledger=ledger, epoch=epoch)
        snap_dir = os.path.join(cfg.out_root, "qa_guard_best")
        have_snap = os.path.exists(os.path.join(snap_dir, "library.json"))
        meta["last_epoch"] = epoch
        if not have_snap:

            self._v6_qa_guard_snapshot(lib, snap_dir)
            tot = self._v5_anchor_total(
                cur_trials, {str(it["id"]) for it in pool}) / max(1, K)
            hist.append({"epoch": epoch, "total": tot, "event": "init"})
            meta["best_epoch"] = epoch
            lib.save()
            rec["qa_val_guard"] = f"init snapshot @e{epoch} (total {tot:g})"
            print(f"  [epoch {epoch}][v6-O1] guard init: snapshot best "
                  f"(val total {tot:g}/{len(pool)})", flush=True)
            return
        snap_lib = SkillLibrary.load_or_init(snap_dir, lib.kmax,
                                             lib.m_birth, lib.m_gate)
        snap_lib.detox_on_inject = getattr(lib, "detox_on_inject", True)
        snap_lib.runtime_signature = getattr(lib, "runtime_signature", "")
        snap_lib.sb_data_root = getattr(lib, "sb_data_root", "")
        snap_lib.router_mode = getattr(lib, "router_mode", "")
        best_trials = self._v5_measure_arm(snap_lib, pool, K, epoch_dir,
                                           "v6guard_best", None,
                                           store=store, ledger=ledger,
                                           epoch=epoch)
        _v5_save_trials(epoch_dir, "v6guard", best_trials, cur_trials)
        rows = _ratchet_rows(best_trials, cur_trials)
        net = 0
        for _tid, r in rows.items():
            k_ = max(1, len(r["old"]))

            net += _qa_flips(sum(r["old"]) / k_, sum(r["new"]) / k_)
        pool_ids = {str(it["id"]) for it in pool}
        cur_total = self._v5_anchor_total(cur_trials, pool_ids) / max(1, K)
        best_total = self._v5_anchor_total(best_trials, pool_ids) / max(1, K)
        entry = {"epoch": epoch, "cur_total": cur_total,
                 "best_total": best_total, "paired_net_vs_best": net}
        if net > 0:
            self._v6_qa_guard_snapshot(lib, snap_dir)
            meta["best_epoch"] = epoch
            entry["event"] = "new_best"
            hist.append(entry)
            lib.save()
            rec["qa_val_guard"] = (f"new best @e{epoch} "
                                   f"(paired net +{net})")
            print(f"  [epoch {epoch}][v6-O1] guard: NEW BEST "
                  f"(cur {cur_total:g} vs best {best_total:g}, paired net "
                  f"+{net}) — snapshot updated", flush=True)
        elif net <= -drop:
            entry["event"] = "rollback"
            hist.append(entry)

            lib.shared = snap_lib.shared
            lib.routed = snap_lib.routed
            lib.dormant = snap_lib.dormant
            lib.precedents = copy.deepcopy(snap_lib.precedents)
            lib.router_cache.clear()
            lib.save()
            rec["qa_val_guard"] = (f"ROLLBACK @e{epoch} to best "
                                   f"@e{meta.get('best_epoch')} "
                                   f"(paired net {net} ≤ −{drop:g})")
            rec.setdefault("rollback", []).append(
                f"qa_val_guard:e{meta.get('best_epoch')}")
            print(f"  [epoch {epoch}][v6-O1] guard ROLLBACK: cur "
                  f"{cur_total:g} vs best {best_total:g} (paired net "
                  f"{net} ≤ −{drop:g}) — restored best snapshot "
                  f"@e{meta.get('best_epoch')}", flush=True)
        else:
            entry["event"] = "watch"
            hist.append(entry)
            lib.save()
            rec["qa_val_guard"] = (f"watch (cur {cur_total:g} vs best "
                                   f"{best_total:g}, paired net {net})")
            print(f"  [epoch {epoch}][v6-O1] guard: watch "
                  f"(cur {cur_total:g} vs best {best_total:g}, paired net "
                  f"{net})", flush=True)

    @staticmethod
    def _v6_qa_guard_snapshot(lib, snap_dir: str) -> None:
        """Copy the current library files as the guard's best snapshot."""
        import shutil
        lib.save()
        os.makedirs(snap_dir, exist_ok=True)
        for fn in ("library.json", "shared.md", "precedents.json"):
            src = os.path.join(lib.out_root, fn)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(snap_dir, fn))
        rsrc = os.path.join(lib.out_root, "routed")
        rdst = os.path.join(snap_dir, "routed")
        if os.path.exists(rdst):
            shutil.rmtree(rdst)
        if os.path.exists(rsrc):
            shutil.copytree(rsrc, rdst)

    def _v5_measure_set(self, fam: str, epoch: int) -> dict:
        from .sampler import family_measure_set
        universe = self.train_items
        val_fam: list = []








        if getattr(self.cfg, "qa_family_pool_from_val", False) \
                and getattr(self.cfg, "bench", "alfworld") == "searchqa" \
                and self.val_items:
            from .sampler import _norm_family, _task_type_of, family_alias
            cap = max(0, int(getattr(self.cfg, "qa_family_pool_val_cap", 64)
                             or 64))
            als = family_alias(fam)
            val_fam = sorted(
                (it for it in self.val_items
                 if _norm_family(_task_type_of(it)) in als),
                key=lambda it: str(it.get("id")))[:cap]
            if val_fam:
                universe = list(self.train_items) + val_fam
        m = family_measure_set(
            universe, fam, epoch, self.cfg,
            anchor_items=self._family_pool_items(fam),
            exclude_ids=self._v5_exclude_ids())
        if val_fam:
            m["val"] = val_fam
        return m

    def _v11_router_cache_invalidate(self, reason: str) -> None:
        """Implementation of v11 router cache invalidate."""
        if not (getattr(self.cfg, "v11_coverage_first", False)
                and getattr(self.cfg, "v11_router_cache_invalidate", True)):
            return
        n = len(self.library.router_cache)
        if n:
            self.library.router_cache.clear()
            print(f"  [v11] router cache cleared ({n} entries) — {reason}",
                  flush=True)

    def _v5_measure_arm(self, lib_clone, items, K: int, epoch_dir: str,
                        tag: str, env, *, store=None, ledger=None,
                        epoch: int = 0, use_store: bool = True,
                        lkey: str = "baseline") -> list:
        """Implementation of v5 measure arm."""
        from .gate import _v5_k_trials
        temp = getattr(self.cfg, "gate_temperature", None)
        ledger = ledger if ledger is not None else {}
        missing = list(items)
        trials: list = []
        if use_store and store is not None:
            valid, missing = store.valid_for_trials(lib_clone, items, K)
            trials = [[valid[str(it["id"])][k_i] for it in items
                       if str(it["id"]) in valid] for k_i in range(K)]
        if missing:






            _cfg_arm = self.cfg
            if getattr(self.cfg, "v11_coverage_first", False) and getattr(
                    self.cfg, "v11_measure_fresh_route", True):
                import dataclasses as _dc
                _cfg_arm = _dc.replace(self.cfg, router_cache=False)
            fresh = _v5_k_trials(lib_clone, missing, K, temp,
                                 os.path.join(epoch_dir, tag), env,
                                 _cfg_arm, self.router, ledger, lkey)
            if trials and any(trials):
                trials = [trials[k_i] + fresh[k_i] for k_i in range(K)]
            else:
                trials = fresh
            if use_store and store is not None:
                store.record_trials(lib_clone, fresh, epoch, tasks=missing)
        return trials

    def _v11_fresh_confirm(self, fam: str, v: dict, base_clone, cand_clone,
                           m: dict, epoch_dir: str, env, ledger: dict,
                           epoch: int, K: int, rec: dict) -> bool:
        """Implementation of v11 fresh confirm."""
        import random as _rnd

        from .gate import _ratchet_rows
        from .sampler import _norm_family, _task_type_of, family_alias
        als = family_alias(fam)
        used = {str(it["id"]) for it in m["all"]}
        excl = self._v5_exclude_ids()
        fresh = sorted((it for it in self.train_items
                        if _norm_family(_task_type_of(it)) in als
                        and str(it["id"]) not in used
                        and str(it["id"]) not in excl),
                       key=lambda it: str(it["id"]))
        n = max(2, int(getattr(self.cfg, "v11_fresh_confirm_n", 6) or 6))
        _rnd.Random(int(getattr(self.cfg, "seed", 42)) + epoch * 31337
                    ).shuffle(fresh)
        fresh = fresh[:n]
        tau = float(getattr(self.cfg, "v6_ratchet_tau", 2.0) or 2.0)
        orig_margin = float(v.get("margin_anchored",
                                  v.get("margin", 0.0)) or 0.0)
        entry = {"family": fam, "epoch": epoch, "n_fresh": len(fresh),
                 "orig_margin": orig_margin}
        if len(fresh) < 2:
            entry["outcome"] = "reject_thin_pool"
            rec.setdefault("v11_fresh_confirm", []).append(entry)
            print(f"  [epoch {epoch}][v11] {fam}: fresh-confirm pool too "
                  f"thin ({len(fresh)} tasks) — noise-band margin "
                  f"{orig_margin:g} rejected", flush=True)
            return False
        f_old = self._v5_measure_arm(
            base_clone, fresh, K, epoch_dir, f"v11fresh_{fam}_base", env,
            store=None, ledger=ledger, epoch=epoch, use_store=False,
            lkey="baseline")
        f_new = self._v5_measure_arm(
            cand_clone, fresh, K, epoch_dir, f"v11fresh_{fam}_cand", env,
            store=None, ledger=ledger, epoch=epoch, use_store=False,
            lkey="candidate")
        rows = _ratchet_rows(f_old, f_new)
        fm = float(sum(sum(r["new"]) - sum(r["old"]) for r in rows.values()))
        freg = sum(1 for r in rows.values()
                   if all(x == 1 for x in r["old"])
                   and all(x == 0 for x in r["new"]))
        pooled = orig_margin + fm




        ok = bool(pooled >= tau and fm >= 1.0 and freg == 0)
        entry.update({"outcome": "accept" if ok else "reject",
                      "fresh_margin": fm, "fresh_stable_reg": freg,
                      "pooled_margin": pooled})
        rec.setdefault("v11_fresh_confirm", []).append(entry)
        print(f"  [epoch {epoch}][v11] {fam}: fresh-confirm "
              f"{'PASS' if ok else 'FAIL'} — orig {orig_margin:g} + fresh "
              f"{fm:g} = {pooled:g} (τ={tau:g}), fresh stable_reg={freg} "
              f"on {len(fresh)} fresh tasks", flush=True)
        return ok

    def _v5_stable_failures(self, trials: list) -> list:
        """Tasks that FAILED on ALL K trials of an arm — the reproducible
        pain points the brief is written from (single-trial flukes are
        noise, not evidence)."""
        if not trials:
            return []
        fails: dict = {}
        seen: dict = {}
        for tr in trials:
            for r in tr or []:
                tid = str(r.get("id"))
                seen[tid] = seen.get(tid, 0) + 1
                if not r.get("hard"):
                    fails.setdefault(tid, []).append(r)
        k = len(trials)
        out = []
        for tid, rs in fails.items():
            if seen.get(tid, 0) == k and len(rs) == k:
                out.append(rs[0])
        return out

    def _v5_stable_successes(self, trials: list) -> list:
        """Implementation of v5 stable successes."""
        if not trials:
            return []
        wins: dict = {}
        seen: dict = {}
        for tr in trials:
            for r in tr or []:
                tid = str(r.get("id"))
                seen[tid] = seen.get(tid, 0) + 1
                if r.get("hard"):
                    wins.setdefault(tid, []).append(r)
        k = len(trials)
        out = []
        for tid, rs in wins.items():
            if seen.get(tid, 0) == k and len(rs) == k:
                out.append(rs[0])
        return out

    def _v5_anchor_total(self, trials: list, anchor_ids: set) -> float:
        from .gate import _gate_score_key
        mkey = _gate_score_key()
        tot = 0.0
        for tr in trials or []:
            for r in tr or []:
                if str(r.get("id")) in anchor_ids:
                    tot += float(r.get(mkey) or 0.0)
        return tot

    def _v12_effective_coverage(self) -> dict:
        """Implementation of v12 effective coverage."""
        tau = float(getattr(self.cfg, "v6_ratchet_tau", 2.0) or 2.0)
        latest: dict = {}
        for r in self.history:
            ep = r.get("epoch", 0)
            for fam, v in (r.get("v5_family_verdicts") or {}).items():
                if v.get("accept") and v.get("margin") is not None:
                    latest[fam] = (ep, float(v.get("margin")))
        served, effective, weak = [], [], []
        fams = list(self._v5_families())
        for fam in fams:
            if self._v5_expert_for(fam) is None:
                continue
            served.append(fam)
            ep_m = latest.get(fam)
            if ep_m is not None and ep_m[1] >= tau:
                effective.append(fam)
            else:
                weak.append(fam)
        return {"served": served, "effective": effective, "weak": weak,
                "n_effective": len(effective), "n_families": len(fams),
                "tau": tau,
                "margins": {f: list(latest[f]) for f in served
                            if f in latest}}

    def _v5_warm_router_cache(self, trials: list) -> int:
        """Cache positive routes from committed trials for subsequent baseline comparisons."""
        from .baseline_store import goal_key
        n = 0
        for tr in trials or []:
            for r in tr or []:
                rid = r.get("routed_id")
                if not rid:
                    continue
                gk = goal_key(str(r.get("task_description") or ""),
                              str(r.get("id")))
                if self.library.router_cache.get(gk) != rid:
                    self.library.router_cache[gk] = rid
                    n += 1
        return n

    def _v5_pick_family(self, epoch: int) -> str:
        """Prioritize recently admitted experts, then rank families by training
        frequency times failure rate, subject to cooldowns and birth budgets."""
        from .sampler import _norm_family, _task_type_of
        ledger = self._v5_family_ledger()
        attempts = self._v5_birth_attempts()
        cooldowns = self._v5_cooldowns()
        apps = self._v5_apprentices()
        cap_two = int(getattr(self.cfg, "two_obj_birth_cap", 3) or 0)
        train_n: dict = {}
        for it in self.train_items:
            f = _norm_family(_task_type_of(it))
            train_n[f] = train_n.get(f, 0) + 1

        def _lev(f: str) -> float:
            d = ledger.get(f) or {}
            n_trials = int(d.get("n_trials") or 0)
            wins = float(d.get("wins") or 0.0)
            fail_rate = (1.0 - wins / n_trials) if n_trials else 1.0
            return train_n.get(f, 0) * fail_rate

        want_birth = bool(getattr(self.cfg, "ratchet_birth", True))
        want_polish = bool(getattr(self.cfg, "ratchet_polish", True))


        win = int(getattr(self.cfg, "v5_polish_priority_window", 2) or 0)
        if want_polish and win > 0:
            recent = []
            for rid, a in apps.items():
                if a.get("polished"):
                    continue
                if int(a.get("epoch", -1)) < epoch - win:
                    continue
                fam = a.get("family") or ""
                if fam and self._v5_expert_for(fam) is not None:
                    recent.append(fam)
            if recent:
                recent.sort(key=lambda f: (-_lev(f), f))
                return recent[0]


        without, with_e = [], []
        for f in self._v5_families():
            if self._v5_expert_for(f) is not None:
                if want_polish:
                    with_e.append(f)
                continue
            if not want_birth:
                continue
            if int(cooldowns.get(f, 0) or 0) > epoch:
                continue
            from .sampler import alias_in
            if alias_in(f, "pick_two_obj") and cap_two > 0 \
                    and int(attempts.get(f, 0)) >= cap_two:
                continue
            without.append(f)
        without.sort(key=lambda f: (-_lev(f), f))
        with_e.sort(key=lambda f: (-_lev(f), f))
        pick = without or with_e
        return pick[0] if pick else ""

    def _v5_birth_routability(self, nc: dict, lib_clone, items: list,
                              ) -> tuple:
        """Implementation of v5 birth routability."""
        from .gate import _birth_routability, _rewrite_route_card_for, _routing_hygiene_probe
        cfg = self.cfg
        rmin = int(getattr(cfg, "birth_routability_min", 6))
        hits, n_f, captured = _birth_routability(lib_clone, nc, items,
                                                 self.router, cfg,
                                                 collect_ids=True)
        if hits < rmin:
            card = _rewrite_route_card_for(nc, items, cfg)
            if card.get("route_card"):
                nc2 = {**nc, "route_card": card["route_card"],
                       "signature_keywords": card.get(
                           "signature_keywords",
                           nc.get("signature_keywords", []))}
                clone2 = self.library.eval_clone(
                    shared_override=lib_clone.shared.content, add_routed=[nc2])
                hits2, _, captured2 = _birth_routability(
                    clone2, nc2, items, self.router, cfg, collect_ids=True)
                if hits2 > hits:
                    hits, nc, lib_clone, captured = hits2, nc2, clone2, captured2
                    nc.update({"route_card": nc2["route_card"],
                               "signature_keywords": nc2["signature_keywords"]})
        hyg = _routing_hygiene_probe(
            lib_clone, nc["id"], str(nc.get("family") or ""),
            self._fixed_gate or self.train_items, self.router, cfg,
            n=int(getattr(cfg, "ratchet_hygiene_n", 8)),
            adjudicate_base=self.library)




        if getattr(cfg, "card_content_check", False) and nc.get("route_card"):
            from .router import card_content_check as _ccc
            narrowed = _ccc(str(nc.get("route_card") or ""),
                            str(nc.get("content") or ""))
            if narrowed and narrowed != nc.get("route_card"):
                print(f"  [card-check] {nc.get('id')} card narrowed: "
                      f"'{str(nc.get('route_card'))[:60]}...' → "
                      f"'{narrowed[:60]}...'", flush=True)
                nc["route_card"] = narrowed
                lib_clone = self.library.eval_clone(
                    shared_override=lib_clone.shared.content, add_routed=[nc])
        return hits, n_f, rmin, hyg, nc, captured

    def _v5_commit_apprentice(self, nc: dict, fam: str, v: dict,
                              epoch: int, rec: dict) -> bool:
        lib = self.library
        if not lib.capacity_available():
            rec.setdefault("birth_blocked_at_capacity", []).append(nc.get("id"))
            print(f"  [epoch {epoch}][v5] birth {nc.get('id')} blocked at "
                  f"kmax capacity ({lib.K}/{lib.kmax})", flush=True)
            return False
        from .library import Evidence, RoutedSkill
        sk = RoutedSkill(id=nc["id"], content=nc["content"],
                         route_card=nc.get("route_card", ""),
                         signature_keywords=nc.get("signature_keywords", []),
                         support_task_ids=[], born_epoch=epoch,
                         family=str(fam or nc.get("family") or ""))
        sk.ab_verified = True
        ev = Evidence(epoch=epoch, source_task_ids=[], lesson_texts=[],
                      gate_delta=float(v.get("margin", 0.0) or 0.0),
                      operator="birth",
                      note=f"v5 ratchet: cand {v.get('cand_total'):g} > "
                           f"base {v.get('base_total'):g} on "
                           f"{v.get('n_tasks')} tasks ×K={v.get('K')}")
        sk.add_evidence(ev)
        sk.record_lineage("birth", epoch)
        sk.gate_accepts += 1
        lib.add_routed(sk)
        self._v11_router_cache_invalidate(f"birth commit {nc['id']}")
        self._v5_apprentices()[nc["id"]] = {
            "family": fam, "epoch": epoch,
            "ref_total": float(v.get("cand_total", 0.0)),
            "ref_anchor": float(v.get("cand_anchor", 0.0)),
            "below_count": 0, "last_anchor": None,
            "measured_this_epoch": False,
        }
        self._birth_queue().pop(fam, None)
        self._v5_cooldowns().pop(fam, None)
        self.memory.clear_wip_base(f"new:{fam}")
        led = self._v5_family_ledger().setdefault(fam, {})
        led.update({"wins": float(v.get("cand_total", 0.0)),
                    "n_trials": int(v.get("n_tasks", 0)) * int(v.get("K", 1)),
                    "anchor": float(v.get("cand_anchor", 0.0)),
                    "epoch": epoch})
        rec.setdefault("v5_apprentices_committed", []).append(
            {"id": nc["id"], "family": fam, "margin": v.get("margin")})
        print(f"  [epoch {epoch}][v5] APPRENTICE COMMITTED: {nc['id']} "
              f"({fam}) cand={v.get('cand_total'):g} > "
              f"base={v.get('base_total'):g} "
              f"(stable_reg={v.get('stable_reg')})", flush=True)
        return True

    def _v5_polish_replace(self, expert, cand: dict, v: dict,
                           epoch: int, rec: dict) -> None:
        """Polish wins: replace the incumbent (old version → rollback
        ledger), update the apprentice reference to the new version's
        admission score."""
        lib = self.library
        from .library import Evidence
        ledger = self._rollback_ledger()
        ledger[f"routed:{expert.id}"] = {
            "content": expert.content, "route_card": expert.route_card,
            "signature_keywords": list(expert.signature_keywords or []),
            "version": expert.version, "epoch": epoch,
            "family": self._dominant_family(expert.id),
            "ref_score": float(v.get("cand_total", 0.0)), "below_count": 0}
        ev = Evidence(epoch=epoch, source_task_ids=[], lesson_texts=[],
                      gate_delta=float(v.get("margin", 0.0) or 0.0),
                      operator="rewrite",
                      note=f"v5 polish ratchet: +{v.get('margin'):g} "
                           f"({v.get('cand_total'):g} > "
                           f"{v.get('base_total'):g})")
        lib.replace_routed_content(expert.id, cand["content"],
                                   cand.get("route_card", expert.route_card),
                                   cand.get("signature_keywords",
                                            expert.signature_keywords), ev)
        self._v11_router_cache_invalidate(f"polish replace {expert.id}")
        apps = self._v5_apprentices()
        if expert.id in apps:
            apps[expert.id].update(
                {"ref_total": float(v.get("cand_total", 0.0)),
                 "ref_anchor": float(v.get("cand_anchor", 0.0)),
                 "below_count": 0,




                 "last_anchor": None, "measured_this_epoch": False})
        led = self._v5_family_ledger().setdefault(
            self._dominant_family(expert.id), {})
        led.update({"wins": float(v.get("cand_total", 0.0)),
                    "n_trials": int(v.get("n_tasks", 0)) * int(v.get("K", 1)),
                    "anchor": float(v.get("cand_anchor", 0.0)),
                    "epoch": epoch})
        rec.setdefault("v5_polish_replaced", []).append(
            {"id": expert.id, "margin": v.get("margin"),
             "stable_fix": v.get("stable_fix")})
        print(f"  [epoch {epoch}][v5] POLISH REPLACED {expert.id}: "
              f"+{v.get('margin'):g} "
              f"({v.get('cand_total'):g} > {v.get('base_total'):g})",
              flush=True)

    def _v5_teacher_demo(self, measure: dict, epoch_dir: str,
                         fam: str) -> str:
        """The teacher demonstrates up to 2 ROTATING tasks of the
        family (in-distribution train tasks — never OOD); the first
        SUCCESSFUL trajectory becomes writing material."""
        rot = list(measure.get("rotating", []))[:2]
        if not rot:
            return ""
        out_dir = os.path.join(epoch_dir, f"v5_teacher_demo_{fam}")
        try:
            from .rollout import fmt_trajectory, teacher_rollout
            res = teacher_rollout(rot, cfg=self.cfg, out_dir=out_dir)
        except Exception as e:  # noqa: BLE001
            print(f"    [v5 path B] teacher demo failed: {e}", flush=True)
            return ""
        for r in res or []:
            if not r.get("hard"):
                continue
            cp = os.path.join(out_dir, "predictions", str(r.get("id")),
                              "conversation.json")
            try:
                with open(cp, encoding="utf-8") as f:
                    conv = json.load(f) or []
                txt = fmt_trajectory(conv)
                if txt:
                    return (f"task: {r.get('task_description', '')}\n"
                            f"{txt[:3000]}")
            except Exception:  # noqa: BLE001
                continue
        return ""

    def _v5_family_op(self, fam: str, epoch: int, epoch_dir: str,
                      rec: dict) -> bool:
        """One family operation. Returns True if the warehouse
        grew (apprentice committed or polish replaced)."""
        cfg = self.cfg
        lib = self.library
        from .baseline_store import BaselineStore
        from .gate import _family_ratchet_verdict, _v5_save_trials, _v12_tau_floor
        expert = self._v5_expert_for(fam)
        mode = "polish" if expert is not None else "birth"
        if mode == "polish":



            a = self._v5_apprentices().get(expert.id)
            if a is not None:
                a["polished"] = True
        m = self._v5_measure_set(fam, epoch)
        anchor_ids = {str(it["id"]) for it in m["anchor"]}
        K = max(1, int(getattr(cfg, "ratchet_trials_k", 3) or 3))
        ledger = {"baseline": 0, "candidate": 0}
        store = BaselineStore(cfg.out_root)











        _v11_force = bool(getattr(cfg, "v11_coverage_first", False)
                          and getattr(cfg, "v11_force_birth_retry", True))
        from .sampler import alias_in as _alias_in
        _cd_until = int(self._v5_cooldowns().get(fam, 0) or 0)
        _two_cap = int(getattr(cfg, "two_obj_birth_cap", 3) or 0)
        _over_two_cap = bool(_two_cap and _alias_in(fam, "pick_two_obj")
                             and int(self._v5_birth_attempts().get(fam, 0))
                             >= _two_cap)
        _force_birth = bool(mode == "birth" and _v11_force
                            and epoch >= _cd_until and not _over_two_cap)
        if mode == "birth" and getattr(cfg, "v10_teacher_signal", False) \
                and getattr(cfg, "birth_idle_skip", True) \
                and not _force_birth:
            _sig = self._v10_lib_signature()
            _idle = getattr(self, "_birth_idle", None) or {}
            _ent = _idle.get(fam)
            if _ent and _ent.get("sig") == _sig:
                _ttl = int(getattr(cfg, "capability_ledger_ttl", 2) or 2)
                _due = any(
                    str(e2.get("family")) == fam
                    and epoch - int(e2.get("since_epoch", epoch)) >= _ttl
                    for e2 in (self.memory.capability_ledger or {}).values())
                if not _due:
                    rec.setdefault("v5_no_candidate", []).append(fam)
                    rec.setdefault("v10_birth_idle_skips", []).append(fam)
                    print(f"  [epoch {epoch}][v10] {fam}: birth lane idle-skip "
                          f"(last epoch no-actionable, library unchanged) — "
                          f"baseline arm skipped", flush=True)
                    return False

        env = None
        try:
            from .rollout import build_env_for_items
            env = build_env_for_items(m["all"], len(m["all"]), cfg.seed,
                                      history_length=int(getattr(
                                          cfg, "history_length", 2)))
        except Exception:  # noqa: BLE001
            env = None
        grew = False
        try:


            base_clone = lib.eval_clone()
            old_trials = self._v5_measure_arm(
                base_clone, m["all"], K, epoch_dir, f"v5fam_{fam}_base",
                env, store=store, ledger=ledger, epoch=epoch)
            base_anchor = self._v5_anchor_total(old_trials, anchor_ids)
            led = self._v5_family_ledger().setdefault(fam, {})
            led.update({"anchor": float(base_anchor), "epoch": epoch,
                        "n_trials": int(len(m["all"])) * K,
                        "wins": float(sum(sum(1 for r in tr
                                              if r.get("hard"))
                                          for tr in old_trials))})

            if expert is not None:
                a = self._v5_apprentices().get(expert.id)
                if a is not None:
                    a["last_anchor"] = float(base_anchor)
                    a["measured_this_epoch"] = True

            stable_fail = self._v5_stable_failures(old_trials)


            fam_trajs: dict[str, list[dict]] = {}
            if getattr(cfg, "teacher_trajectory_mining", False) and stable_fail:



                fam_trajs = self._mine_teacher_trajs(
                    stable_fail, cfg.max_teacher_rollouts_per_family)
                rec["teacher_trajectories"] = len(fam_trajs)
            pred_dir = os.path.join(epoch_dir, f"v5fam_{fam}_base_k0",
                                    "predictions")
            diags: list = []
            if stable_fail and getattr(cfg, "attribution", True):
                from .attribution import attribute_failures, save_diagnostics
                cap_ledger = (self.memory.capability_ledger
                              if getattr(cfg, "capability_ledger", True)
                              else {})
                diags = attribute_failures(stable_fail, lib, cfg,
                                           pred_dir=pred_dir,
                                           source="discovery", epoch=epoch,
                                           ledger=cap_ledger)
                if diags:
                    save_diagnostics(diags, epoch_dir,
                                     name=f"attribution_{fam}.json")









            if stable_fail and getattr(cfg, "v11_coverage_first", False) \
                    and getattr(cfg, "v11_capability_fuse", True):
                _fuse = self.memory.capability_fuse
                _ent = _fuse.setdefault(fam, {"streak": 0, "last_epoch": -1,
                                              "n_fail": 0})
                _min_fail = max(1, int(getattr(
                    cfg, "v11_capability_fuse_min_failures", 3) or 3))
                _need = max(1, int(getattr(cfg, "v11_capability_fuse_epochs",
                                           2) or 2))
                _all_cap = bool(diags) and len(diags) >= _min_fail and all(
                    d.get("class") == "CAPABILITY" for d in diags)
                if _all_cap:
                    _ent["streak"] = (int(_ent.get("streak", 0)) + 1
                                      if int(_ent.get("last_epoch", -1))
                                      == epoch - 1 else 1)
                    _ent["last_epoch"] = epoch
                    _ent["n_fail"] = len(diags)
                else:
                    _ent["streak"] = 0
                if _all_cap and int(_ent["streak"]) >= _need:
                    rec.setdefault("v11_capability_fuse_fired", []).append(
                        {"family": fam, "epoch": epoch, "mode": mode,
                         "n_fail": len(diags)})
                    print(f"  [epoch {epoch}][v11] {fam}: CAPABILITY FUSE "
                          f"fired ({_ent['streak']} consecutive all-"
                          f"CAPABILITY epochs, {len(diags)} failures) — "
                          f"forced re-diagnosis", flush=True)
                    if mode == "polish":
                        try:
                            from .attribution import attribute_failures as _af2
                            from .attribution import save_diagnostics as _sd2
                            _cap2 = (self.memory.capability_ledger
                                     if getattr(cfg, "capability_ledger",
                                                True) else {})
                            _diags2 = _af2(stable_fail, lib, cfg,
                                           pred_dir=pred_dir,
                                           source="discovery", epoch=epoch,
                                           ledger=_cap2, unbiased_llm=True)
                            if _diags2:
                                _sd2(_diags2, epoch_dir,
                                     name=f"attribution_{fam}_fuse.json")
                                diags = _diags2
                        except Exception as _fe:  # noqa: BLE001 — a fuse

                            print(f"  [epoch {epoch}][v11] {fam}: fuse "
                                  f"re-diagnosis failed ({type(_fe).__name__})"
                                  f" — keeping original diagnoses",
                                  flush=True)
                    _ent["streak"] = 0

            act_diags = [d for d in diags if d.get("class") in
                         ("COVERAGE", "MISGUIDE", "MISSING", "ROUTING",
                          "BOUNDARY")]
            rec.setdefault("actionable_diagnoses", []).extend(
                [{"task_id": d["task_id"], "family": d["family"],
                  "class": d["class"]} for d in act_diags])



            if not act_diags:









                if _force_birth:
                    _att = int(self._v5_birth_attempts().get(fam, 0))
                    _fix = (f"coverage floor: family '{fam}' has no expert "
                            f"— mandatory birth attempt (attempt "
                            f"{_att + 1}); write the family expert")
                    if _att >= 2:




                        _fix += (f". ESCALATION: {_att} previous attempts "
                                 f"were rejected — do NOT redraw the same "
                                 f"draft; attack a DIFFERENT mechanism angle "
                                 f"(search order vs transform mechanics vs "
                                 f"placement discipline) and address the "
                                 f"rejection pattern counts in memory")
                    _pool = self._family_pool_items(fam)
                    _goal = str((_pool[0] if _pool else {}).get(
                        "task_description") or "")
                    _synth = {"task_id": f"force_{fam}_e{epoch}",
                              "goal": _goal, "family": fam,
                              "class": "COVERAGE", "source": "v11_force",
                              "epoch": epoch,
                              "adjudicated_by": "deterministic",
                              "culprit_rule": "", "culprit_channel": "",
                              "missing_rule": "", "evidence_steps": [],
                              "fix_direction": _fix, "mechanical": {}}
                    diags = diags + [_synth]
                    act_diags = [_synth]
                    rec.setdefault("v11_forced_birth", []).append(fam)
                    print(f"  [epoch {epoch}][v11] {fam}: FORCED birth "
                          f"attempt (no actionable diagnosis; attempt "
                          f"{_att + 1}) — gate judges as usual", flush=True)
                else:
                    rec.setdefault("v5_no_candidate", []).append(fam)
                    print(f"  [epoch {epoch}][v5] {fam}: no actionable failures "
                          f"on the measure set — nothing to write from this "
                          f"round (baseline memo warmed)", flush=True)



                    if mode == "birth" and getattr(cfg, "v10_teacher_signal",
                                                   False) and getattr(
                            cfg, "birth_idle_skip", True):
                        if not hasattr(self, "_birth_idle"):
                            self._birth_idle = {}
                        self._birth_idle[fam] = {"epoch": epoch,
                                                 "sig": self._v10_lib_signature()}
                    return False

            from .aggregator import v5_family_brief
            from .sampler import alias_in
            demo = ""
            if alias_in(fam, "pick_two_obj") \
                    and getattr(cfg, "two_obj_teacher_path_b", False):
                demo = self._v5_teacher_demo(m, epoch_dir, fam)
            brief = v5_family_brief(
                family=fam, mode=mode,
                rid=(expert.id if expert is not None else None),
                diags=diags, measure=m, base_results_k=old_trials,
                library=lib, cfg=cfg, memory=self.memory,
                birth_attempts=int(self._v5_birth_attempts().get(fam, 0)),
                teacher_demo=demo)




            if mode == "birth" and getattr(cfg, "birth_scoring",
                                           "family_pool") == "routed_attributed":
                sur: dict = {}
                for tr in old_trials:
                    for r in tr or []:
                        rid = r.get("routed_id") or "shared_only"
                        s = sur.setdefault(rid, [0, 0])
                        s[1] += 1
                        s[0] += int(bool(r.get("hard")))
                if sur:
                    top_rid, (tw, tn) = max(
                        sur.items(), key=lambda kv: kv[1][0] / max(1, kv[1][1]))
                    brief["commonality_summary"] = str(
                        brief.get("commonality_summary") or "") + (
                        f"\n\nROUTING REALITY (measured this epoch): this "
                        f"family's tasks are currently served by "
                        f"'{top_rid}' at {tw}/{tn} "
                        f"({round(100.0 * tw / max(1, tn))}%) wins — that "
                        f"surrogate IS the bar you must beat. The verdict "
                        f"scores your draft ONLY on the tasks your route "
                        f"card actually captures, so make the card's scope "
                        f"crisp and the body visibly better than a generic "
                        f"manual on exactly those tasks.")

            self._v9_update_vacuum_fallback(fam, old_trials)


            if getattr(cfg, "v10_teacher_signal", False) and \
                    getattr(cfg, "v10_anchor_digest", True):
                _aids = {str(it["id"]) for it in m["anchor"]}
                _dig = self._v10_anchor_digest(diags, _aids)
                if _dig:
                    brief["anchor_digest"] = _dig
                brief["_anchor_combos"] = self._v10_anchor_combos(
                    m["anchor"], list(m.get("rotating") or []),
                    v11=bool(getattr(cfg, "v11_coverage_first", False)))

            if getattr(cfg, "v11_coverage_first", False) and getattr(
                    cfg, "v11_scene_lint", True):
                brief["_scene_blacklist"] = self._v11_scene_blacklist(fam)



            fam_trajs = self._topup_teacher_trajs(
                brief, fam_trajs, stable_fail, cfg)
            if fam_trajs:
                brief["_teacher_trajs"] = fam_trajs


            if getattr(cfg, "v10_teacher_signal", False):
                brief["_teacher_traj_meta"] = dict(self._teacher_traj_meta)
            brief_pkg = ({"shared": None, "routed": {expert.id: brief},
                          "new": []} if expert is not None else
                         {"shared": None, "routed": {}, "new": [brief]})




            from .bench import is_qa as _is_qa_fop
            _qa_sect_birth = bool(_is_qa_fop()
                                  and getattr(cfg, "qa_section_inject", False)
                                  and mode == "birth")
            if _qa_sect_birth:
                import re as _re_fs

                from .aggregator import qa_family_section_summary
                brief["family_section"] = fam
                brief["commonality_summary"] = qa_family_section_summary(
                    fam, has_base=bool(_re_fs.search(
                        r"(?i)(answer|extract|span)",
                        lib.shared.content or ""))) + "\n\n" + str(
                            brief.get("commonality_summary") or "")
                brief_pkg = {"shared": brief, "routed": {}, "new": []}


            if not self._teach_preflight(epoch, rec):
                rec.setdefault("v5_no_candidate", []).append(fam)
                print(f"  [epoch {epoch}][v5] {fam}: teach SKIPPED "
                      f"(endpoint preflight failed — external epoch)",
                      flush=True)
                return False
            pkg = self._teach_with_lane_recovery(
                brief_pkg, pred_dir=pred_dir,
                teacher_trajectories=getattr(self, '_teacher_trajectories', {}))
            rec.setdefault("teach_stats", {})[fam] = pkg.get("_stats")
            self._record_detox(pkg, epoch_dir)
            cand = (pkg["routed"].get(expert.id) if expert is not None
                    else (pkg.get("shared") if _qa_sect_birth else
                          (pkg["new"][0] if pkg["new"] else None)))



            if getattr(cfg, "v10_teacher_signal", False) \
                    and isinstance(cand, dict):
                rec.setdefault("traj_pair_rate", {})[fam] = {
                    "pairs": int(cand.get("traj_pairs", 0) or 0),
                    "lessons": int(cand.get("traj_pairs_base", 0) or 0),
                    "cache": len(fam_trajs)}
            if cand is None or not str(cand.get("content") or "").strip():
                rec.setdefault("v5_no_candidate", []).append(fam)
                print(f"  [epoch {epoch}][v5] {fam}: teach produced no "
                      f"candidate ({_no_cand_reason(pkg)}) — family passes "
                      f"this round", flush=True)
                return False
            self._archive_candidates(pkg, epoch_dir, epoch)



            if _qa_sect_birth:
                return self._qa_family_section_gate(
                    fam, cand, m, old_trials, anchor_ids, epoch, epoch_dir,
                    rec, env, store, ledger, K, pkg)

            captured_ids: set | None = None
            if mode == "birth":
                cand = dict(cand)
                cand["id"] = lib.next_id()
                cand["family"] = fam
                cand_clone = lib.eval_clone(add_routed=[cand])
                hits, n_f, rmin, hyg, cand, captured = \
                    self._v5_birth_routability(cand, cand_clone, m["all"])
                if hits < rmin or not hyg.get("ok"):
                    why = (f"routability {hits}/{n_f} < {rmin}"
                           if hits < rmin
                           else f"hygiene probe: steals {hyg.get('stolen')}")
                    self._v5_birth_reject(fam, cand, why, epoch, rec)
                    return False



                if getattr(cfg, "birth_scoring", "family_pool") \
                        == "routed_attributed":
                    floor = math.ceil(float(getattr(
                        cfg, "birth_capture_floor", 0.6)) * n_f)
                    if len(captured) < floor:
                        why = (f"routability insufficient: captured "
                               f"{len(captured)}/{n_f} < {floor} — the route "
                               f"card, not the content, lost (card lane)")
                        rec.setdefault("v5_rejected", []).append(
                            {"family": fam, "mode": "birth", "why": why})
                        print(f"  [epoch {epoch}][v5] {fam} birth: {why}",
                              flush=True)
                        self._v5_birth_reject(fam, cand, why, epoch, rec)
                        return False
                    captured_ids = captured
                cand_clone = lib.eval_clone(add_routed=[cand])
            else:



                card_changed = self._strip_card_stats(
                    cand.get("route_card", expert.route_card)) \
                    != self._strip_card_stats(expert.route_card)
                cand_clone = lib.eval_clone(routed_overrides={expert.id: {
                    "content": cand["content"],
                    "route_card": cand.get("route_card", expert.route_card),
                    "signature_keywords": cand.get(
                        "signature_keywords", expert.signature_keywords)}})
                if card_changed:
                    from .gate import _routing_hygiene_probe
                    hyg = _routing_hygiene_probe(
                        cand_clone, expert.id, fam,
                        self._fixed_gate or self.train_items, self.router,
                        cfg, n=int(getattr(cfg, "ratchet_hygiene_n", 8)),
                        adjudicate_base=lib)
                    if not hyg.get("ok"):
                        rec.setdefault("v5_rejected", []).append(
                            {"family": fam, "mode": mode,
                             "why": f"card change steals {hyg.get('stolen')}"})
                        return False



            new_trials = self._v5_measure_arm(
                cand_clone, m["all"], K, epoch_dir, f"v5fam_{fam}_cand",
                env, store=None, ledger=ledger, epoch=epoch,
                use_store=False, lkey="candidate")
            _v5_save_trials(epoch_dir, f"v5fam_{fam}", old_trials,
                            new_trials)



            v_old, v_new = old_trials, new_trials
            v_anchor_ids = anchor_ids
            if mode == "birth" and captured_ids is not None:
                from .gate import _restrict_trials
                v_old = _restrict_trials(old_trials, captured_ids)
                v_new = _restrict_trials(new_trials, captured_ids)
                v_anchor_ids = anchor_ids & captured_ids
            v = _family_ratchet_verdict(
                v_old, v_new, m["all"],
                float(getattr(cfg, "rho_family", 1.0)),
                anchor_ids=v_anchor_ids,
                tau_floor=_v12_tau_floor(cfg),
                **_ratchet_msf_kwargs(cfg))
            v["ledger"] = dict(ledger)
            if captured_ids is not None:
                v["captured"] = len(captured_ids)
                v["capture_pool"] = n_f



            v, v_old, v_new = self._v9_gate_stats(
                v=v, old_trials=v_old, new_trials=v_new, items=m["all"],
                rho=float(getattr(cfg, "rho_family", 1.0)),
                anchor_ids=v_anchor_ids, base_clone=base_clone,
                cand_clone=cand_clone, epoch_dir=epoch_dir,
                tag=f"v5fam_{fam}", env=env, ledger=ledger, store=store,
                epoch=epoch)



            self._v14_evaltemp_rescue(
                fam, v, base_clone, cand_clone,
                list(m.get("anchor") or m["all"])[:8], epoch_dir, env,
                epoch, f"v14resc_v5fam_{fam}", lane=f"v5fam_{mode}")



            self._v15_compliance_rescue(
                fam, v, base_clone, cand_clone,
                list(m.get("anchor") or m["all"])[:8], epoch_dir, env,
                epoch, f"v15resc_v5fam_{fam}", lane=f"v5fam_{mode}")

            self._v9_flip_details(v, epoch_dir, f"v5fam_{fam}_cand",
                                  base_diags=diags)



            if v.get("accept") and getattr(cfg, "v11_coverage_first", False) \
                    and getattr(cfg, "v11_fresh_confirm", True):
                _tau = float(getattr(cfg, "v6_ratchet_tau", 2.0) or 2.0)
                _mg = float(v.get("margin_anchored",
                                  v.get("margin", 0.0)) or 0.0)
                if _tau <= _mg < 2 * _tau:
                    if not self._v11_fresh_confirm(
                            fam, v, base_clone, cand_clone, m, epoch_dir,
                            None, ledger, epoch, K, rec):
                        v["accept"] = False
                        v["why"] = (f"fresh-task confirmation failed "
                                    f"(noise-band margin {_mg:g})")

            if v.get("accept") and getattr(cfg, "v13_evaltemp_confirm",
                                           False):
                _ok07, _d07 = self._v13_evaltemp_confirm(
                    fam, base_clone, cand_clone,
                    list(m.get("anchor") or m["all"])[:8],
                    epoch_dir, env, epoch, f"v13conf_v5fam_{fam}")
                v["evaltemp_confirm"] = _d07
                if not _ok07:
                    v["accept"] = False
                    v["why"] = (f"eval-temp confirm failed: cand "
                                f"{_d07.get('cand_total')} < base "
                                f"{_d07.get('base_total')} @"
                                f"{float(getattr(cfg, 'v13_evaltemp', 0.7)):g}")


            if v.get("accept") and getattr(cfg, "v11_coverage_first", False) \
                    and getattr(cfg, "v11_ood_veto", True) \
                    and getattr(cfg, "ood_probe", False) \
                    and getattr(self, "_ood_probe_pool", None):
                from .gate import _ood_probe_check
                try:
                    ood_res = _ood_probe_check(
                        base_clone, cand_clone, self._ood_probe_pool,
                        cfg, self.router, epoch_dir, epoch, family=fam)
                except Exception as e:  # noqa: BLE001 — v11: fail-CLOSED
                    try:
                        ood_res = _ood_probe_check(
                            base_clone, cand_clone, self._ood_probe_pool,
                            cfg, self.router, epoch_dir, epoch, family=fam)
                    except Exception as e2:  # noqa: BLE001
                        ood_res = {"ood_ok": False,
                                   "error": f"{e} / retry: {e2}"}
                rec.setdefault("v11_ood_probe", {})[fam] = ood_res




                ood_res = self._v15_ood_recheck(
                    fam, ood_res, base_clone, cand_clone, epoch_dir, epoch,
                    rec)
                rec["v11_ood_probe"][fam] = ood_res
                if not ood_res.get("ood_ok", True):
                    v["accept"] = False
                    v["why"] = (f"OOD probe regression: "
                                f"{ood_res.get('regressed')} tasks regressed "
                                f"(≥{cfg.ood_regression_threshold})")
                    print(f"  [epoch {epoch}][v5] {fam} {mode} OOD REJECT: "
                          f"{ood_res.get('regressed')} tasks regressed on "
                          f"probe", flush=True)




            rec.setdefault("v5_family_verdicts", {})[fam] = {
                k: v.get(k) for k in
                ("accept", "base_total", "cand_total", "margin",
                 "margin_anchored", "per_k_margins", "sign_positive",
                 "sequential_triggered", "captured",
                 "stable_fix", "stable_reg", "why", "v14_rescue",
                 "v15_rescue", "base_violations", "cand_violations",
                 "fixed_detail", "regressed_detail")}
            if v.get("accept"):
                if mode == "birth":
                    grew = self._v5_commit_apprentice(cand, fam, v, epoch, rec)
                else:
                    self._v5_polish_replace(expert, cand, v, epoch, rec)
                    grew = True
                if grew:
                    store.record_trials(cand_clone, v_new, epoch, tasks=m["all"])
                    self._v5_warm_router_cache(v_new)
                    self.memory.clear_wip_base(
                        f"new:{fam}" if mode == "birth"
                        else f"routed:{expert.id}")
                    self.memory.record_decision(
                        accepted=True, pkg=pkg,
                        gate_report={"whole": {"v5_ratchet": v}},
                        epoch=epoch,
                        channel_paths=getattr(self, "_candidate_paths", {}))
            else:
                why = v.get("why", "")
                if mode == "birth":
                    self._v5_birth_reject(fam, cand, why, epoch, rec,
                                          verdict=v)
                else:
                    rec.setdefault("v5_rejected", []).append(
                        {"family": fam, "mode": mode, "why": why})
                    self.memory.record_decision(
                        accepted=False, pkg=pkg,
                        gate_report={"whole": {"v5_ratchet": v}},
                        epoch=epoch,
                        channel_paths=getattr(self, "_candidate_paths", {}))
                print(f"  [epoch {epoch}][v5] {fam} {mode} REJECTED: {why} "
                      f"(cand={v.get('cand_total')} base="
                      f"{v.get('base_total')})", flush=True)
            return grew
        finally:
            if env is not None:
                from .rollout import close_env
                close_env(env)

    def _qa_family_section_gate(self, fam: str, cand: dict, m: dict,
                                old_trials: list, anchor_ids: set,
                                epoch: int, epoch_dir: str, rec: dict,
                                env, store, ledger: dict, K: int,
                                pkg: dict) -> bool:
        """Implementation of qa family section gate."""
        cfg = self.cfg
        lib = self.library
        from .gate import _family_ratchet_verdict, _v5_save_trials, _v12_tau_floor
        cand = dict(cand)
        cand["content"] = self._qa_preserve_sections(cand["content"])
        cand_clone = lib.eval_clone(shared_override=cand["content"])
        new_trials = self._v5_measure_arm(
            cand_clone, m["all"], K, epoch_dir, f"v5famsec_{fam}_cand",
            env, store=None, ledger=ledger, epoch=epoch,
            use_store=False, lkey="candidate")
        _v5_save_trials(epoch_dir, f"v5famsec_{fam}", old_trials, new_trials)
        v = _family_ratchet_verdict(
            old_trials, new_trials, m["all"],
            float(getattr(cfg, "rho_family", 1.0)),
            anchor_ids=anchor_ids,
            tau_floor=_v12_tau_floor(cfg),
            **_ratchet_msf_kwargs(cfg))
        v["lane"] = "qa_family_section"
        v, v_old, v_new = self._v9_gate_stats(
            v=v, old_trials=old_trials, new_trials=new_trials, items=m["all"],
            rho=float(getattr(cfg, "rho_family", 1.0)),
            anchor_ids=anchor_ids, base_clone=lib.eval_clone(),
            cand_clone=cand_clone, epoch_dir=epoch_dir,
            tag=f"v5famsec_{fam}", env=env, ledger=ledger, store=store,
            epoch=epoch)
        rec.setdefault("v5_family_verdicts", {})[fam] = {
            k: v.get(k) for k in
            ("accept", "base_total", "cand_total", "margin",
             "margin_anchored", "per_k_margins", "sign_positive",
             "stable_fix", "stable_reg", "qa_sign", "why")}
        if v.get("accept"):
            from .library import Evidence
            ev = Evidence(epoch=epoch, source_task_ids=[],
                          lesson_texts=[],
                          gate_delta=float(v.get("margin", 0.0) or 0.0),
                          operator="family_section",
                          note=f"SQ family section {fam} +{v.get('margin'):g}")
            lib.set_shared(cand["content"], ev)
            self._v11_router_cache_invalidate("qa family-section accept")
            store.record_trials(cand_clone, v_new, epoch, tasks=m["all"])
            self._v5_warm_router_cache(v_new)
            self.memory.clear_wip_base(f"new:{fam}")
            self.memory.record_decision(
                accepted=True, pkg=pkg,
                gate_report={"whole": {"v5_ratchet": v}},
                epoch=epoch,
                channel_paths=getattr(self, "_candidate_paths", {}))
            print(f"  [epoch {epoch}][v5] {fam} family-section ACCEPT: "
                  f"+{v.get('margin'):g} (cand={v.get('cand_total'):g} "
                  f"base={v.get('base_total'):g})", flush=True)
            return True
        why = v.get("why", "")
        rec.setdefault("v5_rejected", []).append(
            {"family": fam, "mode": "family_section", "why": why})
        self.memory.record_decision(
            accepted=False, pkg=pkg,
            gate_report={"whole": {"v5_ratchet": v}},
            epoch=epoch,
            channel_paths=getattr(self, "_candidate_paths", {}))
        print(f"  [epoch {epoch}][v5] {fam} family-section REJECTED: {why} "
              f"(cand={v.get('cand_total')} base={v.get('base_total')})",
              flush=True)
        return False

    def _v5_birth_reject(self, fam: str, cand: dict | None, why: str,
                         epoch: int, rec: dict, verdict: dict | None = None,
                         ) -> None:
        """Implementation of v5 birth reject."""
        cfg = self.cfg
        measured = verdict is not None
        attempts = self._v5_birth_attempts()
        if measured:
            attempts[fam] = int(attempts.get(fam, 0)) + 1
        rec.setdefault("v5_rejected", []).append(
            {"family": fam, "mode": "birth", "why": why,
             "attempt": attempts.get(fam, 0)})
        if cand is not None and str(cand.get("content") or "").strip():
            v = verdict or {}
            entry = {
                "content": cand.get("content", ""),
                "route_card": cand.get("route_card", ""),
                "signature_keywords": cand.get("signature_keywords", []),
                "family": fam, "epoch": epoch,
                "cand_total": v.get("cand_total"),
                "base_total": v.get("base_total"),
                "stable_fix": v.get("stable_fix", 0),
                "stable_reg": v.get("stable_reg", 0),


                "fixed_detail": list(v.get("fixed_detail") or [])[:8],
                "regressed_detail": list(v.get("regressed_detail") or [])[:8],
                "stall": (int((self.memory.get_wip_base(f"new:{fam}") or {})
                              .get("stall", 0)) + 1) if measured else
                         int((self.memory.get_wip_base(f"new:{fam}") or {})
                             .get("stall", 0)),
            }
            entry["full_rewrite_next"] = entry["stall"] >= int(
                getattr(cfg, "wip_stall_rewrite", 3) or 3)
            self.memory.set_wip_base(f"new:{fam}", entry)




            if getattr(cfg, "v10_teacher_signal", False):
                self.memory.record_decision(
                    accepted=False,
                    pkg={"shared": None, "routed": {},
                         "new": [dict(cand, family=fam)]},
                    gate_report=({"whole": {"v5_ratchet": v}}
                                 if verdict else None),
                    epoch=epoch,
                    channel_paths=(getattr(self, "_candidate_paths", None)
                                   or {}),
                    reason_override=f"birth: {str(why)[:80]}")
        max_rounds = int(getattr(cfg, "birth_max_rounds", 3) or 3)
        if attempts.get(fam, 0) >= max_rounds + 1:
            cd = int(getattr(cfg, "birth_cooldown_epochs", 3) or 3)
            self._v5_cooldowns()[fam] = epoch + cd
            print(f"  [epoch {epoch}][v5] {fam}: birth failed "
                  f"{attempts[fam]}× incl. escalation — cooldown until "
                  f"e{epoch + cd}", flush=True)

    def _qa_canonicalize_sections(self, content: str) -> str:
        """Qa canonicalize sections."""
        import re as _re

        from .teacher import extract_family_section, remove_family_section, replace_family_section
        _MARK = _re.compile(r"<!--\s*(?:END_)?FAMILY_SECTION[^>]*-->")
        _START = _re.compile(r"<!--\s*FAMILY_SECTION\s+(\S+?)\s*-->")
        live = self.library.shared.content or ""
        cand = content or ""
        fams: list[str] = []
        for m in _START.finditer(live + "\n" + cand):
            if m.group(1) not in fams:
                fams.append(m.group(1))
        if not fams:
            return content

        def _base(text: str) -> str:
            for f in fams:
                text = remove_family_section(text, f)
            text = _MARK.sub("", text)
            while "\n\n\n" in text:
                text = text.replace("\n\n\n", "\n\n")
            return text.strip()

        out = _base(cand)
        for f in fams:
            sec = extract_family_section(cand, f) or extract_family_section(
                live, f)
            sec = _MARK.sub("", sec or "").strip()
            if sec:
                out = replace_family_section(out, f, sec)
        if out != (content or ""):
            print(f"    [qa-canonicalize] shared candidate rebuilt: "
                  f"{len(content or '')} → {len(out)} chars, sections={fams}",
                  flush=True)
        return out

    def _qa_preserve_sections(self, content: str) -> str:
        """Implementation of qa preserve sections."""
        return self._qa_canonicalize_sections(content)

    def _v5_shared_op(self, epoch: int, epoch_dir: str, rec: dict,
                      env_override=None) -> bool:
        """Implementation of v5 shared op."""
        cfg = self.cfg
        lib = self.library
        from .baseline_store import BaselineStore
        from .gate import _shared_ratchet_verdict
        from .sampler import global_rotating_set
        K = max(1, int(getattr(cfg, "ratchet_shared_k", 2) or 2))





        _pool_src = self.train_items
        if getattr(cfg, "qa_shared_pool_from_val", False) and self.val_items:
            _pool_src = list(self.val_items)
        glob = global_rotating_set(_pool_src, epoch, cfg,
                                   exclude_ids=self._v5_exclude_ids())
        if not glob:
            return False
        store = BaselineStore(cfg.out_root)
        ledger = {"baseline": 0, "candidate": 0}
        env = env_override
        owns_env = env_override is None
        if owns_env:
            try:
                from .rollout import build_env_for_items
                env = build_env_for_items(glob, len(glob), cfg.seed,
                                          history_length=int(getattr(
                                              cfg, "history_length", 2)))
            except Exception:  # noqa: BLE001
                env = None
        try:
            base_clone = lib.eval_clone()
            old_trials = self._v5_measure_arm(
                base_clone, glob, K, epoch_dir, "v5shared_base", env,
                store=store, ledger=ledger, epoch=epoch)
            stable_fail = self._v5_stable_failures(old_trials)
            pred_dir = os.path.join(epoch_dir, "v5shared_base_k0",
                                    "predictions")
            diags: list = []
            if stable_fail and getattr(cfg, "attribution", True):
                from .attribution import attribute_failures, save_diagnostics
                diags = attribute_failures(stable_fail, lib, cfg,
                                           pred_dir=pred_dir,
                                           source="discovery", epoch=epoch,
                                           ledger={})
                if diags:
                    save_diagnostics(diags, epoch_dir,
                                     name="attribution_shared.json")
            rec.setdefault("actionable_diagnoses", []).extend(
                [{"task_id": d["task_id"], "family": d["family"],
                  "class": d["class"]}
                 for d in diags if d.get("class") in
                 ("COVERAGE", "MISGUIDE", "MISSING", "ROUTING")])
            from .aggregator import v5_shared_brief
            brief = v5_shared_brief(diags=diags, measure_items=glob,
                                    base_results_k=old_trials, library=lib,
                                    cfg=cfg, memory=self.memory)
            if brief is None:




                from .aggregator import v5_shared_fallback_brief
                brief = v5_shared_fallback_brief(
                    memory=self.memory, stable_fail=stable_fail,
                    measure_items=glob, cfg=cfg)
                if brief is None:
                    rec["v5_shared"] = "skip_no_actionable_diagnoses"
                    return False
                rec["v5_shared"] = "fallback_evidence"





            if getattr(cfg, "v15_shared_section_lane", False):
                brief["shared_section"] = "ERROR_SIGNAL_HANDBOOK"
                brief["commonality_summary"] = str(
                    brief.get("commonality_summary") or "") + (
                    "\n\nWRITE-SCOPE: draft ONLY the ERROR_SIGNAL_HANDBOOK "
                    "chapter body (signal → `action` bullets, ≤1500 chars). "
                    "Do NOT rewrite any other part of the shared manual; "
                    "your output replaces exactly that one section.")


            if getattr(cfg, "v10_teacher_signal", False) and \
                    getattr(cfg, "v10_anchor_digest", True):
                _aa, _ar = [], []
                for _f in self._v5_families():
                    try:
                        _mm = self._v5_measure_set(_f, epoch)
                        _aa += list(_mm.get("anchor") or [])
                        _ar += list(_mm.get("rotating") or [])
                    except Exception:  # noqa: BLE001
                        pass
                brief["_anchor_combos"] = self._v10_anchor_combos(
                    _aa, _ar,
                    v11=bool(getattr(cfg, "v11_coverage_first", False)))


            if getattr(cfg, "v11_coverage_first", False) and getattr(
                    cfg, "v11_scene_lint", True):
                brief["_scene_blacklist"] = self._v11_scene_blacklist(None)



            if getattr(cfg, "teacher_trajectory_mining", False):
                sf_ids = {str(r.get("id")) for r in stable_fail}
                fam_trajs = {t: c for t, c in
                             getattr(self, "_teacher_trajectories", {}).items()
                             if t in sf_ids}
                fam_trajs = self._topup_teacher_trajs(
                    brief, fam_trajs, stable_fail, cfg)
                if fam_trajs:
                    brief["_teacher_trajs"] = fam_trajs



                if getattr(cfg, "v10_teacher_signal", False):
                    brief["_teacher_traj_meta"] = dict(
                        self._teacher_traj_meta)

            if not self._teach_preflight(epoch, rec):
                rec["v5_shared"] = "teach_external (preflight failed)"
                return False
            pkg = self._teach_with_lane_recovery(
                {"shared": brief, "routed": {}, "new": []},
                pred_dir=pred_dir,
                teacher_trajectories=getattr(self, '_teacher_trajectories', {}))
            rec.setdefault("teach_stats", {})["shared"] = pkg.get("_stats")
            self._record_detox(pkg, epoch_dir)
            cand = pkg.get("shared")

            if getattr(cfg, "v10_teacher_signal", False) \
                    and isinstance(cand, dict):
                rec.setdefault("traj_pair_rate", {})["shared"] = {
                    "pairs": int(cand.get("traj_pairs", 0) or 0),
                    "lessons": int(cand.get("traj_pairs_base", 0) or 0),
                    "cache": len(fam_trajs)}
            if cand is None or not str(cand.get("content") or "").strip():
                rec["v5_shared"] = f"teach_empty ({_no_cand_reason(pkg)})"
                print(f"  [epoch {epoch}][v5] SHARED: teach produced no "
                      f"candidate ({_no_cand_reason(pkg)}) — shared passes "
                      f"this round", flush=True)
                return False


            from .bench import is_qa as _is_qa_sop
            if _is_qa_sop() and getattr(cfg, "qa_section_inject", False):
                cand = dict(cand)
                cand["content"] = self._qa_preserve_sections(cand["content"])




            if getattr(cfg, "v10_teacher_signal", False):
                self._archive_candidates(pkg, epoch_dir, epoch)
            cand_clone = lib.eval_clone(shared_override=cand["content"])
            new_trials = self._v5_measure_arm(
                cand_clone, glob, K, epoch_dir, "v5shared_cand", env,
                store=None, ledger=ledger, epoch=epoch, use_store=False,
                lkey="candidate")
            from .gate import _v5_save_trials
            _v5_save_trials(epoch_dir, "v5shared", old_trials, new_trials)
            v = _shared_ratchet_verdict(old_trials, new_trials, glob,
                                        float(getattr(cfg, "rho_global", 2.0)))

            v, old_trials, new_trials = self._v9_gate_stats(
                v=v, old_trials=old_trials, new_trials=new_trials,
                items=glob, rho=float(getattr(cfg, "rho_global", 2.0)),
                anchor_ids=set(), base_clone=base_clone,
                cand_clone=cand_clone, epoch_dir=epoch_dir,
                tag="v5shared", env=env, ledger=ledger, store=store,
                epoch=epoch)






            from .gate import _v13_shared_tie_accept
            v = _v13_shared_tie_accept(
                v, cfg=cfg,
                incumbent_text=str(getattr(lib.shared, "content", "") or ""),
                candidate_text=str(cand.get("content") or ""))
            if v.get("v13_tie_accept"):
                print(f"  [epoch {epoch}][v13] shared tie-accept "
                      f"(totals {v.get('cand_total'):g}=="
                      f"{v.get('base_total'):g}, stable_reg="
                      f"{v.get('stable_reg')}) — no stable regression, "
                      f"no bloat", flush=True)

            self._v9_flip_details(v, epoch_dir, "v5shared_cand",
                                  base_diags=diags)
            rec["v5_shared_verdict"] = {
                k: v.get(k) for k in
                ("accept", "base_total", "cand_total", "margin",
                 "margin_anchored", "per_k_margins", "sign_positive",
                 "sequential_triggered",
                 "stable_reg", "why", "fixed_detail", "regressed_detail")}
            if v.get("accept"):


                if getattr(cfg, "ood_probe", False) and getattr(
                        self, "_ood_probe_pool", None):
                    from .gate import _ood_probe_check
                    try:
                        ood_res = _ood_probe_check(
                            base_clone, cand_clone, self._ood_probe_pool,
                            cfg, self.router, epoch_dir, epoch)
                    except Exception as e:  # noqa: BLE001 — a probe failure


                        if getattr(cfg, "v11_coverage_first", False) \
                                and getattr(cfg, "v11_ood_veto", True):
                            try:
                                ood_res = _ood_probe_check(
                                    base_clone, cand_clone,
                                    self._ood_probe_pool,
                                    cfg, self.router, epoch_dir, epoch)
                            except Exception as e2:  # noqa: BLE001
                                ood_res = {"ood_ok": False,
                                           "error": f"{e} / retry: {e2}"}
                                print(f"  [epoch {epoch}][v5] SHARED OOD "
                                      f"probe failed twice — fail-CLOSED "
                                      f"reject", flush=True)
                        else:
                            print(f"  [epoch {epoch}][v5] SHARED OOD probe failed "
                                  f"({type(e).__name__}: {e}) — skipping guard",
                                  flush=True)
                            ood_res = {"ood_ok": True, "error": str(e)}
                    rec["v5_shared_ood"] = ood_res
                    if not ood_res.get("ood_ok", True):
                        v["accept"] = False
                        v["why"] = (f"OOD probe regression: {ood_res['regressed']} "
                                    f"tasks regressed (≥{cfg.ood_regression_threshold})")
                        print(f"  [epoch {epoch}][v5] SHARED OOD REJECT: "
                              f"{ood_res['regressed']} tasks regressed on probe",
                              flush=True)
            if v.get("accept"):
                from .library import Evidence
                ev = Evidence(epoch=epoch, source_task_ids=[],
                              lesson_texts=[],
                              gate_delta=float(v.get("margin", 0.0) or 0.0),
                              operator="rewrite",
                              note=f"v5 shared ratchet +{v.get('margin'):g}")
                lib.set_shared(cand["content"], ev)
                self._v11_router_cache_invalidate("shared accept")
                store.record_trials(cand_clone, new_trials, epoch, tasks=glob)
                self._v5_warm_router_cache(new_trials)
                rec["v5_shared"] = "accept"
                self.memory.record_decision(
                    accepted=True, pkg=pkg,
                    gate_report={"whole": {"v5_shared_ratchet": v}},
                    epoch=epoch,
                    channel_paths=getattr(self, "_candidate_paths", {}))
                print(f"  [epoch {epoch}][v5] SHARED ratchet ACCEPT: "
                      f"+{v.get('margin'):g} "
                      f"({v.get('cand_total'):g} > {v.get('base_total'):g})",
                      flush=True)
                return True
            rec["v5_shared"] = f"reject ({v.get('why')})"





            if getattr(cfg, "qa_family_scoped_gate", False) \
                    and getattr(cfg, "qa_paired_flip_gate", False):
                try:
                    from .gate import _qa_flips, _ratchet_rows
                    from .sampler import _norm_family
                    rows = _ratchet_rows(old_trials, new_trials)
                    fam_flips: dict[str, dict] = {}
                    for tid, r in rows.items():
                        k_ = max(1, len(r["old"]))
                        fl = _qa_flips(sum(r["old"]) / k_, sum(r["new"]) / k_)
                        if not fl:
                            continue
                        fam_l = ""
                        for it in glob:
                            if str(it.get("id")) == tid:
                                fam_l = _norm_family(str(
                                    it.get("task_type") or ""))
                                break
                        ent = fam_flips.setdefault(fam_l,
                                                   {"cured": 0, "harmed": 0})
                        ent["cured" if fl > 0 else "harmed"] += 1
                    winners = [f2 for f2, d2 in fam_flips.items()
                               if d2["cured"] - d2["harmed"] >= int(
                                   getattr(cfg, "qa_flip_min_net", 1) or 1)
                               and d2["harmed"] == 0]
                    total_harmed = sum(d2["harmed"] for d2 in fam_flips.values())
                    if len(winners) == 1 and total_harmed == 0:
                        hint = {
                            "epoch": epoch, "channel": "shared",
                            "family_scope": winners[0],
                            "flips": fam_flips,
                            "note": (f"the rejected shared edit was cleanly "
                                     f"positive ONLY for {winners[0]} "
                                     f"(paired flips: {fam_flips}); resubmit "
                                     f"the family-specific part as a "
                                     f"<!-- FAMILY_SECTION {winners[0]} --> "
                                     f"block instead of a global rule"),
                        }
                        rec["qa_family_rescue_hint"] = hint
                        self.memory.rejected_candidates.append({
                            "epoch": epoch,
                            "channels": [{
                                "channel": "shared",
                                "summary": [hint["note"]]}],
                            "qa_family_rescue": winners[0]})
                        print(f"  [epoch {epoch}][v5-H] shared reject had a "
                              f"clean family scope: {winners[0]} "
                              f"(flips {fam_flips}) — resubmission hint "
                              f"recorded", flush=True)
                except Exception as _e:  # noqa: BLE001 — hint is best-effort
                    print(f"  [epoch {epoch}][v5-H] family-rescue scan "
                          f"failed (non-fatal): {_e}", flush=True)
            self.memory.record_decision(
                accepted=False, pkg=pkg,
                gate_report={"whole": {"v5_shared_ratchet": v}},
                epoch=epoch,
                channel_paths=getattr(self, "_candidate_paths", {}))
            print(f"  [epoch {epoch}][v5] SHARED ratchet REJECT: "
                  f"{v.get('why')}", flush=True)
            return False
        finally:
            if owns_env and env is not None:
                from .rollout import close_env
                close_env(env)

    def _v5_demote_check(self, epoch: int, rec: dict) -> None:
        """Demote an apprentice after its family score stays below its entry
        reference by more than ρ·K trials for the configured number of
        consecutive measurement windows. Only families measured THIS epoch
        have a window (windows are per-family operations)."""
        cfg = self.cfg
        lib = self.library
        apps = self._v5_apprentices()
        if not apps:
            return
        rho_k = float(getattr(cfg, "rho_family", 1.0)) * \
            max(1, int(getattr(cfg, "ratchet_trials_k", 3) or 3))
        patience = int(getattr(cfg, "apprentice_demote_patience", 2) or 2)
        demoted = []
        for rid, a in list(apps.items()):
            if not a.get("measured_this_epoch"):
                continue
            a["measured_this_epoch"] = False
            cur = a.get("last_anchor")
            ref = a.get("ref_anchor")
            if cur is None or ref is None:
                continue
            if float(cur) < float(ref) - rho_k:
                a["below_count"] = int(a.get("below_count", 0)) + 1
            else:
                a["below_count"] = 0
            if a["below_count"] < patience:
                continue
            r = lib.by_id(rid)
            if r is not None:
                self.memory.set_wip_base(f"new:{a.get('family')}", {
                    "content": r.content, "route_card": r.route_card,
                    "signature_keywords": list(r.signature_keywords or []),
                    "family": a.get("family", ""), "epoch": epoch,
                    "stall": 0, "full_rewrite_next": False,
                    "demoted": True})
                lib.retire(rid, epoch,
                           reason="v5 apprentice demotion: below entry-time "
                                  "reference on consecutive windows")
            apps.pop(rid, None)
            demoted.append({"id": rid, "family": a.get("family"),
                            "cur": cur, "ref": ref})
        if demoted:
            rec["v5_demoted"] = demoted
            lib.save()
            print(f"  [epoch {epoch}][v5] DEMOTED apprentices (seat freed, "
                  f"body → WIP): {demoted}", flush=True)

    def _v5_circuit_ok(self) -> bool:
        """Check minimum coverage: active experts ≥ min AND ≥ min_families
        scoring above their cold-start baseline (anchor totals)."""
        cfg = self.cfg
        lib = self.library
        if lib.K < int(getattr(cfg, "v5_circuit_min_experts", 3)):
            return False
        cold = lib.meta.get("v5_cold_baseline") or {}
        above = 0
        for fam, base in cold.items():
            cur = (self._v5_family_ledger().get(fam) or {}).get("anchor")
            if cur is not None and float(cur) > float(base):
                above += 1
        return above >= int(getattr(cfg, "v5_circuit_min_families", 2))

    def _run_epoch_v5_steady(self, epoch: int, epoch_dir: str,
                             rec: dict) -> None:
        cfg = self.cfg


        if getattr(cfg, "v6_sweep", False):
            self._v6_sweep_epoch(epoch, epoch_dir, rec)
            return
        fam = self._v5_pick_family(epoch)
        rec["v5_family_op"] = fam
        grew = False
        if fam:
            grew = self._v5_family_op(fam, epoch, epoch_dir, rec)
        shared_grew = False


        shared_grew = self._v5_shared_op(epoch, epoch_dir, rec)
        self._v5_demote_check(epoch, rec)
        rec["accepted"] = bool(grew or shared_grew)
        rec["action"] = ("accept" if rec["accepted"] else "reject")
        self.memory.save()
        self.library.save()
        print(f"  [epoch {epoch}][v5] warehouse: K={self.library.K} "
              f"apprentices={len(self._v5_apprentices())} "
              f"grew={'YES' if rec['accepted'] else 'no'}", flush=True)














    def _v6_perspectives(self) -> list:
        """The Best-of-N viewpoints (family-agnostic failure classes)."""
        return [
            ("SEARCH/LOCATE",
             "Specialize in SEARCH & LOCATE failures: wrong search order, "
             "missing obvious surfaces, not opening containers before "
             "inspecting, giving up too early. Every patch you propose must "
             "fix a concrete search/navigation step — the exact 'go to' "
             "order, opening a container, or checking the surfaces that "
             "support the target."),
            ("APPLIANCE/STATE",
             "Specialize in APPLIANCE & STATE-TRANSITION failures: wrong "
             "clean/heat/cool command, wrong ordering of a transformation, "
             "forgetting to take the object out of the appliance, confusing "
             "which appliance performs which transformation. Every patch you "
             "propose must fix a concrete appliance command or a "
             "state-transition step."),
            ("PLACEMENT/DISCIPLINE",
             "Specialize in DEADLOCK & PLACEMENT-DISCIPLINE failures: hand "
             "full, carrying/sequencing a second object incorrectly, placing "
             "into the wrong destination, undoing an already-completed "
             "transformation. Every patch you propose must add or fix a "
             "concrete do-this-then-that rule that prevents a deadlock."),
        ]

    def _v6_variant_directives(self, fam: str, diags: list | None = None) -> list:
        """Implementation of v6 variant directives."""
        cfg = self.cfg
        P = max(1, int(getattr(cfg, "v6_perspectives", 3) or 1))
        S = max(1, int(getattr(cfg, "v6_seeds_per_perspective", 2) or 1))
        persp = list(self._v6_perspectives())
        if getattr(cfg, "v10_teacher_signal", False) and getattr(
                cfg, "v10_diagnosis_driven_perspectives", True) and diags:
            from collections import Counter
            cls = Counter(str(d.get("class") or "") for d in diags)
            strat: list = []
            if cls.get("MISGUIDE"):
                strat.append((
                    "REWRITE-WRONG-MECHANICS",
                    "The dominant diagnosis is MISGUIDE — the incumbent "
                    "contains rules that actively lead the student astray. "
                    "Specialize in REWRITING those culprit rules: quote the "
                    "bad rule, replace its mechanism with the correct "
                    "causal command from the evidence. Do NOT just add more "
                    "rules around a wrong one."))
            if cls.get("MISSING") or cls.get("COVERAGE"):
                strat.append((
                    "ADD-MISSING-RULES",
                    "The dominant diagnosis is MISSING/COVERAGE — the "
                    "decisive step never appears in the library. Specialize "
                    "in ADDING the missing step-level rules the diagnosis "
                    "table names (exact commands, exact ordering), placed "
                    "where the student will read them."))
            strat.append((
                "DELETE-AND-COMPRESS",
                "Specialize in DELETION & COMPRESSION: find rules that are "
                "redundant, contradictory, or wordy enough to dilute the "
                "critical ones, and remove/tighten them. A shorter manual "
                "with sharper rules beats a longer one — every deletion "
                "must be justified by a diagnosis or a duplicate."))

            if cls.get("MISGUIDE") and (cls.get("MISSING")
                                        or cls.get("COVERAGE")):
                if cls["MISGUIDE"] < cls.get("MISSING", 0) + cls.get(
                        "COVERAGE", 0):
                    strat[0], strat[1] = strat[1], strat[0]
            seen_names = {n for n, _ in strat}
            persp = strat + [p for p in persp if p[0] not in seen_names]
        out = []
        for name, text in persp[:P]:
            for s in range(S):
                out.append(
                    f"Write from the {name} perspective (draft seed "
                    f"{s + 1}/{S}). {text}\n"
                    f"Seed instruction: sibling drafts for this same family "
                    f"are being written from the same perspective with other "
                    f"seeds — lead with a DIFFERENT subset of the failing "
                    f"tasks and phrase the action rules differently, so the "
                    f"pool of candidates is genuinely diverse.")
        return out

    def _v6_get_env(self, build_env_for_items):
        """Implementation of v6 get env."""
        if getattr(self, "_v6_env", None) is not None:
            return self._v6_env
        seen: set = set()
        items: list = []
        for it in list(self.train_items) + list(getattr(self, "val_items",
                                                        []) or []):
            tid = str(it.get("id"))
            if tid not in seen:
                seen.add(tid)
                items.append(it)
        try:
            self._v6_env = build_env_for_items(
                items, len(items), self.cfg.seed,
                history_length=int(getattr(self.cfg, "history_length", 2)))
        except Exception:  # noqa: BLE001
            self._v6_env = None
        return self._v6_env

    def _v6_close_env(self) -> None:
        env = getattr(self, "_v6_env", None)
        if env is not None:
            from .rollout import close_env
            try:
                close_env(env)
            except Exception:  # noqa: BLE001
                pass
            self._v6_env = None

    @staticmethod
    def _v6_screen_pick(base_anchor: float, cand_scores: list,
                        margin: float = 0.0, anchor_n: int | None = None,
                        grid_align: bool = True):
        """Implementation of v6 screen pick."""
        if not cand_scores:
            return None
        best_i = max(range(len(cand_scores)),
                     key=lambda i: (cand_scores[i], -i))
        bar = base_anchor + margin
        if margin > 0 and grid_align:
            import math
            bar = float(math.floor(base_anchor + 1e-9)) + margin
        if anchor_n is not None and bar > float(anchor_n):
            bar = float(anchor_n)
        if margin > 0:
            return best_i if cand_scores[best_i] >= bar - 1e-9 else None
        return best_i if cand_scores[best_i] > bar else None

    def _v6_screen_playoff(self, fam: str, fam_cands: list,
                           fam_clones: list, screen_scores: list,
                           screen_pool: list, measure_set: dict,
                           base_trials_fam: list, margin: float,
                           epoch_dir: str, env, ledger: dict, rec: dict,
                           epoch: int, K: int):
        """Implementation of v6 screen playoff."""
        from .gate import _gate_score_key as _gsk
        from .rollout import rollout_on_env
        cfg = self.cfg
        band = float(getattr(cfg, "qa_screen_playoff_band", 1.0) or 1.0)
        cap = int(getattr(cfg, "qa_screen_playoff_extra_cap", 96) or 96)
        best_s = max(screen_scores) if screen_scores else 0.0
        playoff_idx = [i for i, s in enumerate(screen_scores)
                       if s >= best_s - band]
        screen_ids = {str(it["id"]) for it in screen_pool}
        extra = [it for it in (measure_set.get("all") or [])
                 if str(it["id"]) not in screen_ids][:cap]
        if not playoff_idx or not extra:
            return None
        temp = getattr(cfg, "gate_temperature", None)
        _mk = _gsk()
        po_scores = [float("-inf")] * len(fam_cands)
        for ci in playoff_idx:
            d = os.path.join(epoch_dir, f"v6playoff_{fam}_c{ci}")
            os.makedirs(d, exist_ok=True)
            res = rollout_on_env(
                env, extra, library=self.library, router=self.router,
                cfg=cfg, out_dir=d,
                subset_gamefiles=[str(it["gamefile"]) for it in extra],
                temperature=temp,
                library_overrides={str(it["id"]): fam_clones[ci]
                                   for it in extra})
            ledger["candidate"] += len(res)
            by_id = {str(r.get("id")): r for r in res}
            po_scores[ci] = screen_scores[ci] + sum(
                float(by_id.get(str(it["id"]), {}).get(_mk) or 0.0)
                for it in extra)
        pool_full = list(screen_pool) + extra
        base_tot = self._v5_anchor_total(
            base_trials_fam,
            {str(it["id"]) for it in pool_full}) / max(1, K)
        wi = self._v6_screen_pick(
            base_tot, po_scores, margin, anchor_n=len(pool_full),
            grid_align=bool(getattr(cfg, "screen_grid_align", True)))
        rec.setdefault("v6_playoff", {})[fam] = {
            "pool": len(pool_full), "extra": len(extra),
            "base": base_tot, "scores": po_scores,
            "in_band": playoff_idx, "winner": wi}
        print(f"  [epoch {epoch}][v6-L2] {fam}: playoff on "
              f"{len(pool_full)} tasks (base {base_tot:g}, scores "
              f"{po_scores}) → winner={wi}", flush=True)
        return wi

    def _v6_group_nets(self, base_trials: list, cand_trials: list,
                       m: dict) -> dict:
        """Implementation of v6 group nets."""
        from .gate import _ratchet_rows
        rows = _ratchet_rows(base_trials, cand_trials)
        nets: dict[str, float] = {}
        for g in ("anchor", "rotating", "rotating_b"):
            ids = {str(it["id"]) for it in m.get(g, []) or []}
            nets[g] = float(sum(sum(r["new"]) - sum(r["old"])
                                for tid, r in rows.items() if tid in ids))
        if getattr(self.cfg, "v12_measure_upgrade", False) and getattr(
                self.cfg, "v12_full_pool_measure", False):




            a_ids = {str(it["id"]) for it in m.get("anchor", []) or []}
            rest = {str(it["id"]) for it in m.get("all", []) or []} - a_ids
            nets["rotating"] = float(sum(
                sum(r["new"]) - sum(r["old"])
                for tid, r in rows.items() if tid in rest))
        return nets


    @staticmethod
    def _v10_anchor_digest(diags: list, anchor_ids: set) -> str:
        """Implementation of v10 anchor digest."""
        from collections import Counter
        counts: Counter = Counter()
        n = 0
        for d in diags or []:
            if str(d.get("task_id")) not in anchor_ids:
                continue
            n += 1
            mech = d.get("mechanical") or {}
            if mech.get("causal_wrong_obj"):
                counts["causal action on the WRONG object "
                       "(target-prime disease)"] += 1
            elif not mech.get("causal_emitted"):
                counts["family causal action NEVER executed"] += 1
            else:
                counts["causal action executed but task still failed "
                       "(post-causal placement/exit)"] += 1
            if int(mech.get("n_steps") or 0) >= 35:
                counts["long wandering trajectory (≥35 steps — likely "
                       "revisit loop)"] += 1
        if not n:
            return ""
        lines = [f"anchor tasks currently failing: {n}"]
        lines += [f"- {cnt}× {k}" for k, cnt in counts.most_common()]
        return "\n".join(lines)

    @staticmethod
    def _v10_anchor_combos(anchor_items: list, rotating_items: list,
                           v11: bool = False) -> list:
        """Implementation of v10 anchor combos."""
        def combos_of(items):
            out = set()
            for it in items or []:
                core = _short_tid(str(it.get("id") or "")).lower()
                toks = [t for t in core.split("-") if t and not t.isdigit()]
                if v11:
                    toks = [t for t in toks if t != "none"]
                if len(toks) >= 2:
                    out.add((toks[0], toks[1]))
            return out
        return sorted(combos_of(anchor_items) - combos_of(rotating_items))

    def _v11_scene_blacklist(self, fam: str | None) -> list:
        """Implementation of v11 scene blacklist."""
        from .sampler import _norm_family, _task_type_of, family_alias
        allow = {"fridge", "microwave", "sinkbasin", "desklamp", "floorlamp"}
        als = family_alias(fam) if fam else None
        out: set = set()
        for it in self.train_items:
            if als is not None and _norm_family(_task_type_of(it)) not in als:
                continue
            core = _short_tid(str(it.get("id") or "")).lower()
            toks = [t for t in core.split("-")
                    if t and not t.isdigit() and t != "none"]
            if toks:
                obj = toks[0]
                if len(obj) >= 3 and obj not in allow:
                    out.add(obj)
        return sorted(out)

    def _v10_lib_signature(self) -> str:
        """Implementation of v10 lib signature."""
        import hashlib as _hl
        lib = self.library
        parts = [lib.shared.content or ""]
        for r in lib.active:
            parts.append(f"{r.id}:{r.content or ''}:{r.route_card or ''}")
        return _hl.sha1("|".join(parts).encode()).hexdigest()[:12]

    def _v10_snapshot_for_eval(self, epoch: int) -> None:
        """Implementation of v10 snapshot for eval."""
        import shutil
        if not getattr(self.cfg, "auto_eval_on_stop", True):
            return
        try:
            snap = os.path.join(self.cfg.out_root, "eval_final_snapshot")
            os.makedirs(snap, exist_ok=True)
            for fn in ("library.json", "assignments.jsonl",
                       "router_cache.json"):
                src = os.path.join(self.cfg.out_root, fn)
                if os.path.exists(src):
                    shutil.copy2(src, os.path.join(snap, fn))
            with open(os.path.join(self.cfg.out_root,
                                   "eval_requested.json"), "w") as f:
                json.dump({"epoch": epoch, "reason": "zero_growth",
                           "snapshot": snap}, f)
            print(f"  [v10] zero-growth stop: library snapshot → {snap} "
                  f"(eval_requested.json written)", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  [v10] snapshot failed: {e}", flush=True)

    def _mine_teacher_trajs(self, tasks: list, max_per_family: int) -> dict:
        """Implementation of mine teacher trajs."""
        from .rollout import run_teacher_rollouts
        got = run_teacher_rollouts(
            tasks, self.cfg,
            os.path.join(self.cfg.out_root, "teacher_trajectories"),
            max_per_family=max_per_family,
            meta_out=self._teacher_traj_meta)
        if getattr(self.cfg, "teacher_traj_merge", True):
            self._teacher_traj_cache.update(got or {})
            self._teacher_trajectories = dict(self._teacher_traj_cache)
        else:
            self._teacher_trajectories = got or {}
        return self._teacher_trajectories

    def _topup_teacher_trajs(self, brief: dict, fam_trajs: dict,
                             stable_fail: list, cfg) -> dict:
        """Implementation of topup teacher trajs."""
        out = dict(fam_trajs or {})
        if not getattr(cfg, "teacher_trajectory_mining", False):
            return out
        lessons = (brief or {}).get("source_lessons") or []
        missing = sorted({str(l.get("source_task_id")) for l in lessons
                          if l.get("source_task_id")} - set(out))
        if not missing:
            return out
        by_id = {str(r.get("id")): r for r in (stable_fail or [])}
        todo = [by_id[t] for t in missing if t in by_id]
        if getattr(cfg, "v11_coverage_first", False) \
                and getattr(cfg, "v11_fix_traj_wiring", True):
            _skip = len(missing) - len(todo)
            if _skip:
                print(f"    [v11] traj top-up: {_skip} source_lessons "
                      f"task(s) outside stable_fail — served cache-only",
                      flush=True)
        if not todo:
            return out
        from .rollout import run_teacher_rollouts
        got = run_teacher_rollouts(
            todo, cfg, os.path.join(cfg.out_root, "teacher_trajectories"),
            max_per_family=len(todo),
            meta_out=self._teacher_traj_meta)
        out.update(got or {})
        if got and getattr(cfg, "teacher_traj_merge", True):
            self._teacher_traj_cache.update(got)
            self._teacher_trajectories = dict(self._teacher_traj_cache)
        if got:
            print(f"    [teach] trajectory top-up: +{len(got)} "
                  f"for source_lessons tasks", flush=True)
        return out

    def _teach_preflight(self, epoch: int, rec: dict) -> bool:
        """Implementation of teach preflight."""
        cfg = self.cfg
        if not getattr(cfg, "endpoint_preflight", True):
            return True
        if self._preflight_epoch == epoch:
            return self._preflight_ok
        from .teacher import endpoint_preflight
        ok, why = endpoint_preflight(cfg)
        self._preflight_epoch = epoch
        self._preflight_ok = bool(ok)
        self._preflight_why = why
        if not ok:
            rec["teach_external"] = why
            print(f"  [epoch {epoch}][teach] ENDPOINT PREFLIGHT FAILED: {why} "
                  f"— teach lanes run in external-skip mode this epoch "
                  f"(no birth/polish budget is burned)", flush=True)
        else:
            print(f"  [epoch {epoch}][teach] endpoint preflight OK", flush=True)
        return self._preflight_ok

    def _teach_with_lane_recovery(self, brief_pkg: dict, pred_dir: str,
                                  **kwargs) -> dict:
        """Implementation of teach with lane recovery."""
        pkg = teach(brief_pkg, self.library, self.cfg, pred_dir=pred_dir,
                    memory=self.memory, **kwargs)
        st = pkg.get("_stats") or {}
        if (getattr(self.cfg, "teach_empty_retry", True)
                and int(st.get("jobs", 0) or 0) > 0
                and int(st.get("candidates", 0) or 0) == 0
                and int(st.get("external_empty", 0) or 0) > 0):
            print(f"    [teach] lane produced 0 candidates with "
                  f"{st.get('external_empty')} external empties — one "
                  f"in-epoch re-run", flush=True)
            pkg = teach(brief_pkg, self.library, self.cfg, pred_dir=pred_dir,
                        memory=self.memory, **kwargs)
        return pkg

    def _v9_flip_details(self, v: dict, epoch_dir: str, cand_k0_tag: str,
                         base_diags: "list | None" = None) -> None:
        """Implementation of v9 flip details."""
        if not getattr(self.cfg, "feedback_per_task_detail", True):
            return
        fixed_ids = list(v.get("fixed_task_ids") or [])
        reg_ids = list(v.get("regressed_task_ids") or [])
        if not fixed_ids and not reg_ids:
            return
        diag_by_tid = {str(d.get("task_id")): d for d in (base_diags or [])}
        fixed_out, reg_out = [], []
        for tid in fixed_ids[:8]:
            cls = str((diag_by_tid.get(tid) or {}).get("class") or "?")
            fixed_out.append(f"{_short_tid(tid)} (was: {cls})"[:80])
        for tid in reg_ids[:8]:
            sig = _traj_cause_signature(os.path.join(
                epoch_dir, f"{cand_k0_tag}_k0", "predictions",
                str(tid), "conversation.json"))
            reg_out.append(f"{_short_tid(tid)} ({sig})"[:80])
        if fixed_out:
            v["fixed_detail"] = fixed_out
        if reg_out:
            v["regressed_detail"] = reg_out


    @staticmethod
    def _v9_per_k_margins(old_trials: list, new_trials: list) -> list:
        """Implementation of v9 per k margins."""
        from .gate import _ratchet_rows
        rows = _ratchet_rows(old_trials, new_trials)
        if not rows:
            return []
        k = len(next(iter(rows.values()))["old"])
        return [float(sum(r["new"][i] - r["old"][i] for r in rows.values()))
                for i in range(k)]

    def _v9_apply_anchor(self, v: dict, old_trials: list, items: list,
                         store, epoch: int) -> None:
        """Implementation of v9 apply anchor."""
        mode = str(getattr(self.cfg, "baseline_anchor", "fresh"))
        if mode == "pooled" and not getattr(self.cfg, "v10_teacher_signal",
                                            False):
            mode = "max"
        if not (mode in ("max", "pooled")
                and store is not None and old_trials):
            return
        fresh: dict[str, list] = {}
        from .gate import _gate_score_key as _gsk
        _mk = _gsk()
        for tr in old_trials:
            for r in tr or []:
                fresh.setdefault(str(r.get("id")), []).append(
                    float(r.get(_mk) or 0.0))
        K = max(1, len(old_trials))
        if mode == "pooled":
            rd = store.anchored_readings(self.library, items,
                                         exclude_epoch=epoch)
            if not rd:
                return
            delta = float(getattr(self.cfg, "v10_anchor_suspect_delta", 1.5)
                          or 1.5)
            anchored_tot = 0.0
            suspect: list = []
            for tid, arr in fresh.items():
                fw, fn = sum(arr), len(arr)
                hist = rd.get(tid) or []
                hw = sum(rate * n for rate, n in hist)
                hn = sum(n for _, n in hist)
                anchored_tot += (fw + hw) / max(1, fn + hn) * K
                if hn > 0 and abs(fw / fn - hw / hn) * K > delta:
                    suspect.append(tid)
            v["base_total_anchored"] = anchored_tot
            v["margin_anchored"] = float(v.get("cand_total", 0.0)
                                         ) - anchored_tot
            v["anchor_coverage"] = len(rd)
            if suspect:
                v["anchor_suspect"] = suspect
            if v.get("accept") and v["margin_anchored"] <= 0:
                v["accept"] = False
                v["why"] = (f"anchored baseline (pooled): margin "
                            f"{v['margin_anchored']:g} ≤ 0 with the "
                            f"incumbent's pooled same-content history "
                            f"(n={len(rd)} tasks) as the reference")
            return
        med = store.anchored_medians(self.library, items,
                                     exclude_epoch=epoch)
        if not med:
            return
        fresh: dict[str, list] = {}
        from .gate import _gate_score_key as _gsk
        _mk = _gsk()
        for tr in old_trials:
            for r in tr or []:
                fresh.setdefault(str(r.get("id")), []).append(
                    float(r.get(_mk) or 0.0))
        K = max(1, len(old_trials))
        anchored_tot = 0.0
        for tid, arr in fresh.items():
            fm = sum(arr) / len(arr)
            anchored_tot += max(fm, med.get(tid, 0.0)) * K
        v["base_total_anchored"] = anchored_tot
        v["margin_anchored"] = float(v.get("cand_total", 0.0)
                                     ) - anchored_tot
        v["anchor_coverage"] = len(med)
        if v.get("accept") and v["margin_anchored"] <= 0:
            v["accept"] = False
            v["why"] = (f"anchored baseline: margin "
                        f"{v['margin_anchored']:g} ≤ 0 once the incumbent's "
                        f"same-content history (n={len(med)} tasks) anchors "
                        f"the reference (raw margin {v.get('margin'):g} was "
                        f"a bad-day phantom)")

    def _v9_gate_stats(self, *, v: dict, old_trials: list, new_trials: list,
                       items: list, rho: float, anchor_ids: set,
                       base_clone, cand_clone, epoch_dir: str, tag: str,
                       env, ledger: dict, store, epoch: int) -> tuple:
        """Implementation of v9 gate stats."""
        from .gate import _family_ratchet_verdict, _v12_tau_floor
        from .rollout import rollout_on_env
        cfg = self.cfg
        self._v9_apply_anchor(v, old_trials, items, store, epoch)






        _v10 = bool(getattr(cfg, "v10_teacher_signal", False))
        _suspect = _v10 and bool(v.get("anchor_suspect"))
        if (getattr(cfg, "finals_sequential", True) or _suspect) \
                and env is not None:
            band = float(getattr(cfg, "finals_seq_band", 3.0) or 0.0)
            extra = int(getattr(cfg, "finals_seq_extra_k", 2) or 0)
            eff_m = float(v.get("margin_anchored", v.get("margin", 0.0))
                          or 0.0)
            if extra > 0 and (abs(eff_m) < band or _suspect):
                if _suspect:
                    print(f"  [epoch {epoch}][v10] anchor suspect "
                          f"(|fresh−pooled|>{float(getattr(cfg, 'v10_anchor_suspect_delta', 1.5)):g} "
                          f"wins on {len(v.get('anchor_suspect') or [])} "
                          f"task(s)) → baseline re-measure", flush=True)
                temp = getattr(cfg, "gate_temperature", None)
                subset = [str(it.get("gamefile")) for it in items]
                old_extra, new_extra = [], []
                for k_i in range(extra):
                    d_b = os.path.join(epoch_dir,
                                       f"{tag}_seq_base_k{k_i}")
                    d_c = os.path.join(epoch_dir,
                                       f"{tag}_seq_cand_k{k_i}")
                    os.makedirs(d_b, exist_ok=True)
                    os.makedirs(d_c, exist_ok=True)
                    rb = rollout_on_env(env, items, library=base_clone,
                                        router=self.router, cfg=cfg,
                                        out_dir=d_b, temperature=temp,
                                        subset_gamefiles=subset)
                    ledger["baseline"] += len(rb)
                    old_extra.append(rb)
                    rc = rollout_on_env(env, items, library=cand_clone,
                                        router=self.router, cfg=cfg,
                                        out_dir=d_c, temperature=temp,
                                        subset_gamefiles=subset)
                    ledger["candidate"] += len(rc)
                    new_extra.append(rc)
                old_trials = list(old_trials) + old_extra
                new_trials = list(new_trials) + new_extra
                if store is not None:



                    store.record_trials(base_clone, old_extra, epoch, tasks=items)
                keep = {k: v.get(k) for k in
                        ("screen_score", "fixed_detail", "regressed_detail",
                         "ledger", "captured", "capture_pool")}
                v = _family_ratchet_verdict(old_trials, new_trials, items,
                                            rho, anchor_ids=anchor_ids,
                                            tau_floor=_v12_tau_floor(cfg),
                                            **_ratchet_msf_kwargs(cfg))
                v.update(keep)
                v["sequential_triggered"] = True
                v["final_margin_k5"] = v.get("margin")
                self._v9_apply_anchor(v, old_trials, items, store, epoch)
                print(f"  [epoch {epoch}][v9] sequential top-up fired "
                      f"(|margin| < {band:g}) → K={len(old_trials)} "
                      f"margin={v.get('margin'):g}", flush=True)





        thr = float(getattr(cfg, "finals_sign_consistency", 1.0) or 1.0)
        if getattr(cfg, "qa_paired_flip_gate", False):
            thr = 1.0
        if thr < 1.0:
            pk = self._v9_per_k_margins(old_trials, new_trials)
            v["per_k_margins"] = pk
            if pk:
                need = max(1, int(thr * len(pk) + 1e-9))
                pos = sum(1 for x in pk if x > 0)
                v["sign_positive"] = f"{pos}/{len(pk)}"
                if v.get("accept") and pos < need:
                    v["accept"] = False
                    v["why"] = (f"sign gate: only {pos}/{len(pk)} per-k "
                                f"margins positive (need ≥{need}) — the "
                                f"[0,3,0] phantom shape")




        _tau12 = _v12_tau_floor(cfg)



        if _tau12 is not None and v.get("accept") \
                and not getattr(cfg, "qa_paired_flip_gate", False):
            _eff = float(v.get("margin_anchored", v.get("margin", 0.0))
                         or 0.0)
            if _eff < _tau12:
                v["accept"] = False
                v["why"] = (f"τ floor (v12, post-anchor): effective margin "
                            f"{_eff:g} < τ={_tau12:g}")
        return v, old_trials, new_trials

    def _v13_evaltemp_confirm(self, fam: str, base_clone, cand_clone,
                              anchor_items: list, epoch_dir: str, env,
                              epoch: int, tag: str) -> tuple[bool, dict]:
        """Implementation of v13 evaltemp confirm."""
        from .rollout import rollout_on_env
        cfg = self.cfg
        temp = float(getattr(cfg, "v13_evaltemp", 0.7) or 0.7)
        K = 2
        items = list(anchor_items or [])[:8]
        if not items or env is None:
            return True, {"skipped": "no anchor items or no env"}
        import dataclasses as _dc
        cfg_nc = _dc.replace(cfg, router_cache=False)
        subset = [str(it.get("gamefile")) for it in items]

        def _run():
            from .gate import _gate_score_key
            mkey = _gate_score_key()
            b_tot = c_tot = 0.0
            for k_i in range(K):
                rb = rollout_on_env(
                    env, items, library=base_clone, router=self.router,
                    cfg=cfg_nc,
                    out_dir=os.path.join(epoch_dir, f"{tag}_base_k{k_i}"),
                    temperature=temp, subset_gamefiles=subset)
                b_tot += sum(float(r.get(mkey) or 0.0) for r in rb)
                rc = rollout_on_env(
                    env, items, library=cand_clone, router=self.router,
                    cfg=cfg_nc,
                    out_dir=os.path.join(epoch_dir, f"{tag}_cand_k{k_i}"),
                    temperature=temp, subset_gamefiles=subset)
                c_tot += sum(float(r.get(mkey) or 0.0) for r in rc)
            return b_tot, c_tot

        try:
            base_tot, cand_tot = _run()
        except Exception as e:  # noqa: BLE001 — fail-CLOSED with one retry
            try:
                base_tot, cand_tot = _run()
                print(f"  [epoch {epoch}][v13] {fam} evaltemp confirm retry "
                      f"after {type(e).__name__} succeeded", flush=True)
            except Exception as e2:  # noqa: BLE001
                return False, {"error": f"{e} / retry: {e2}"}






        from .bench import is_scienceworld as _is_sw_bench
        tol = 0.5 if _is_sw_bench() else 0.0
        ok = cand_tot >= base_tot - tol
        print(f"  [epoch {epoch}][v13] {fam} eval-temp confirm @{temp:g}: "
              f"base {base_tot} vs cand {cand_tot} on {len(items)} anchor "
              f"tasks ×K{K} → {'PASS' if ok else 'BLOCK'}", flush=True)
        return ok, {"base_total": base_tot, "cand_total": cand_tot,
                    "K": K, "temp": temp, "n_tasks": len(items)}

    def _v14_evaltemp_rescue(self, fam: str, v: dict, base_clone, cand_clone,
                             anchor_items: list, epoch_dir: str, env,
                             epoch: int, tag: str, lane: str) -> None:
        """Implementation of v14 evaltemp rescue."""
        cfg = self.cfg
        if not getattr(cfg, "v14_evaltemp_rescue", False):
            return
        if v.get("accept") or env is None:
            return
        from .gate import _v12_tau_floor
        tau = float(_v12_tau_floor(cfg)
                    or getattr(cfg, "v6_ratchet_tau", 2.0) or 2.0)
        margin = float(v.get("margin_anchored", v.get("margin", 0.0)) or 0.0)
        why = str(v.get("why", "") or "")
        if int(v.get("stable_reg", 0) or 0) != 0 \
                or not (-tau <= margin <= 0.0) or "lint" in why.lower():
            return
        spent = getattr(self, "_v14_rescue_log", None)
        if spent is None:
            spent = self._v14_rescue_log = {}
        book = spent.setdefault(epoch, {})
        budget = int(getattr(cfg, "v14_rescue_budget", 2) or 2)
        if int(book.get("_total", 0)) >= budget or int(book.get(lane, 0)) >= 1:
            print(f"  [epoch {epoch}][v14] {fam} rescue ELIGIBLE but budget "
                  f"spent (epoch {book.get('_total', 0)}/{budget}, lane "
                  f"{lane} used) — verdict stands", flush=True)
            return
        items = list(anchor_items or [])[:8]
        if not items:
            return
        book["_total"] = int(book.get("_total", 0)) + 1
        book[lane] = int(book.get(lane, 0)) + 1
        from .rollout import rollout_on_env
        temp = float(getattr(cfg, "v13_evaltemp", 0.7) or 0.7)
        K = 2
        import dataclasses as _dc
        cfg_nc = _dc.replace(cfg, router_cache=False)
        subset = [str(it.get("gamefile")) for it in items]

        def _run():
            from .gate import _gate_score_key
            mkey = _gate_score_key()
            b_tot = c_tot = 0.0




            b_hard: dict[str, list[float]] = {}
            c_hard: dict[str, list[float]] = {}
            for k_i in range(K):
                rb = rollout_on_env(
                    env, items, library=base_clone, router=self.router,
                    cfg=cfg_nc,
                    out_dir=os.path.join(epoch_dir, f"{tag}_base_k{k_i}"),
                    temperature=temp, subset_gamefiles=subset)
                b_tot += sum(float(r.get(mkey) or 0.0) for r in rb)
                for r in rb:
                    b_hard.setdefault(str(r.get("id")), []).append(
                        float(r.get("hard", 0) or 0.0))
                rc = rollout_on_env(
                    env, items, library=cand_clone, router=self.router,
                    cfg=cfg_nc,
                    out_dir=os.path.join(epoch_dir, f"{tag}_cand_k{k_i}"),
                    temperature=temp, subset_gamefiles=subset)
                c_tot += sum(float(r.get(mkey) or 0.0) for r in rc)
                for r in rc:
                    c_hard.setdefault(str(r.get("id")), []).append(
                        float(r.get("hard", 0) or 0.0))
            sfix = sum(1 for tid in b_hard
                       if tid in c_hard
                       and all(v == 0 for v in b_hard[tid])
                       and all(v == 1 for v in c_hard[tid]))
            return b_tot, c_tot, sfix

        try:
            base_tot, cand_tot, rescue_sfix = _run()
        except Exception as e:  # noqa: BLE001 — fail-CLOSED with one retry
            try:
                base_tot, cand_tot, rescue_sfix = _run()
                print(f"  [epoch {epoch}][v14] {fam} rescue retry after "
                      f"{type(e).__name__} succeeded", flush=True)
            except Exception as e2:  # noqa: BLE001
                v["v14_rescue"] = {"error": f"{e} / retry: {e2}",
                                   "flipped": False}
                return
        from .bench import is_scienceworld as _is_sw_bench


        flipped = cand_tot > base_tot + (0.5 if _is_sw_bench() else 0.0)
        sfix_floor = int(getattr(cfg, "rescue_min_stable_fix", 0) or 0)
        if flipped and rescue_sfix < sfix_floor:
            flipped = False
            print(f"  [epoch {epoch}][v14] {fam} rescue WON on total but "
                  f"stable_fix {rescue_sfix} < floor {sfix_floor} — "
                  f"verdict stands (S5)", flush=True)
        v["v14_rescue"] = {"base_total": base_tot, "cand_total": cand_tot,
                           "K": K, "temp": temp, "n_tasks": len(items),
                           "margin_at_gate": margin, "flipped": flipped,
                           "stable_fix": rescue_sfix,
                           "stable_fix_floor": sfix_floor}
        print(f"  [epoch {epoch}][v14] {fam} eval-temp RESCUE @{temp:g}: "
              f"base {base_tot} vs cand {cand_tot} on {len(items)} anchor "
              f"tasks ×K{K} (0.1 margin {margin:g}) → "
              f"{'FLIPPED TO ACCEPT' if flipped else 'verdict stands'}",
              flush=True)
        if flipped:
            v["accept"] = True
            v["why"] = (f"v14 eval-temp rescue: cand {cand_tot} > base "
                        f"{base_tot} @{temp:g} (gate-0.1 margin {margin:g} "
                        f"was noise-band; strict win required)")

    def _v15_compliance_rescue(self, fam: str, v: dict, base_clone, cand_clone,
                               anchor_items: list, epoch_dir: str, env,
                               epoch: int, tag: str, lane: str) -> None:
        """Implementation of v15 compliance rescue."""
        cfg = self.cfg
        if not getattr(cfg, "v15_compliance_scale", False):
            return
        if v.get("accept") or env is None:
            return
        from .gate import _v12_tau_floor
        tau = float(_v12_tau_floor(cfg)
                    or getattr(cfg, "v6_ratchet_tau", 2.0) or 2.0)
        margin = float(v.get("margin_anchored", v.get("margin", 0.0)) or 0.0)
        why = str(v.get("why", "") or "")
        if int(v.get("stable_reg", 0) or 0) != 0 \
                or not (-tau <= margin <= 0.0) or "lint" in why.lower():
            return
        bv, cv = v.get("base_violations"), v.get("cand_violations")
        if bv is None or cv is None:
            return
        drop_min = float(getattr(cfg, "v15_compliance_drop_min", 0.3) or 0.3)
        rel_drop = (bv - cv) / max(1, int(bv))
        if int(bv) <= 0 or rel_drop < drop_min:
            return
        spent = getattr(self, "_v14_rescue_log", None)
        if spent is None:
            spent = self._v14_rescue_log = {}
        book = spent.setdefault(epoch, {})
        budget = int(getattr(cfg, "v14_rescue_budget", 2) or 2)
        if int(book.get("_total", 0)) >= budget or int(book.get(lane, 0)) >= 1:
            print(f"  [epoch {epoch}][v15] {fam} compliance rescue ELIGIBLE "
                  f"(viol {bv}→{cv}, -{rel_drop:.0%}) but budget spent "
                  f"(epoch {book.get('_total', 0)}/{budget}, lane {lane} "
                  f"used) — verdict stands", flush=True)
            return
        items = list(anchor_items or [])[:8]
        if not items:
            return
        book["_total"] = int(book.get("_total", 0)) + 1
        book[lane] = int(book.get(lane, 0)) + 1
        from .rollout import rollout_on_env
        temp = float(getattr(cfg, "v13_evaltemp", 0.7) or 0.7)
        K = 2
        import dataclasses as _dc
        cfg_nc = _dc.replace(cfg, router_cache=False)
        subset = [str(it.get("gamefile")) for it in items]

        def _run():
            from .gate import _gate_score_key
            mkey = _gate_score_key()
            b_tot = c_tot = 0.0
            for k_i in range(K):
                rb = rollout_on_env(
                    env, items, library=base_clone, router=self.router,
                    cfg=cfg_nc,
                    out_dir=os.path.join(epoch_dir, f"{tag}_base_k{k_i}"),
                    temperature=temp, subset_gamefiles=subset)
                b_tot += sum(float(r.get(mkey) or 0.0) for r in rb)
                rc = rollout_on_env(
                    env, items, library=cand_clone, router=self.router,
                    cfg=cfg_nc,
                    out_dir=os.path.join(epoch_dir, f"{tag}_cand_k{k_i}"),
                    temperature=temp, subset_gamefiles=subset)
                c_tot += sum(float(r.get(mkey) or 0.0) for r in rc)
            return b_tot, c_tot

        try:
            base_tot, cand_tot = _run()
        except Exception as e:  # noqa: BLE001 — fail-CLOSED with one retry
            try:
                base_tot, cand_tot = _run()
                print(f"  [epoch {epoch}][v15] {fam} compliance rescue retry "
                      f"after {type(e).__name__} succeeded", flush=True)
            except Exception as e2:  # noqa: BLE001
                v["v15_rescue"] = {"error": f"{e} / retry: {e2}",
                                   "flipped": False}
                return
        from .bench import is_scienceworld as _is_sw_bench


        flipped = cand_tot > base_tot + (0.5 if _is_sw_bench() else 0.0)
        v["v15_rescue"] = {"base_total": base_tot, "cand_total": cand_tot,
                           "K": K, "temp": temp, "n_tasks": len(items),
                           "margin_at_gate": margin,
                           "base_violations": int(bv),
                           "cand_violations": int(cv),
                           "violation_drop": round(rel_drop, 3),
                           "flipped": flipped}
        print(f"  [epoch {epoch}][v15] {fam} compliance RESCUE @{temp:g}: "
              f"violations {bv}→{cv} (-{rel_drop:.0%}), 0.7 appeal base "
              f"{base_tot} vs cand {cand_tot} on {len(items)} anchors ×K{K} "
              f"→ {'FLIPPED TO ACCEPT' if flipped else 'verdict stands'}",
              flush=True)
        if flipped:
            v["accept"] = True
            v["why"] = (f"v15 compliance rescue: violations {bv}→{cv} "
                        f"(-{rel_drop:.0%}) AND cand {cand_tot} > base "
                        f"{base_tot} @{temp:g} (gate margin {margin:g} was "
                        f"noise-band; strict win still required)")



    def _v15_retired_path(self) -> str:
        return os.path.join(self.cfg.out_root, "ood_probe_retired.json")

    def _v15_load_retired_probes(self) -> set:
        try:
            with open(self._v15_retired_path(), encoding="utf-8") as f:
                return set(json.load(f).keys())
        except Exception:  # noqa: BLE001
            return set()

    def _v15_retire_probe(self, tid: str, fam: str, epoch: int,
                          evidence: dict) -> None:
        """Permanently retire a noise-certified probe task (incumbent
        self-control flipped on it). Persists to ood_probe_retired.json and
        filters the live pool."""
        data: dict = {}
        try:
            if os.path.exists(self._v15_retired_path()):
                with open(self._v15_retired_path(), encoding="utf-8") as f:
                    data = json.load(f) or {}
        except Exception:  # noqa: BLE001
            data = {}
        data[str(tid)] = {"family": fam, "retired_epoch": epoch,
                          **(evidence or {})}
        try:
            with open(self._v15_retired_path(), "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:  # noqa: BLE001
            pass
        self._ood_probe_pool = [it for it in self._ood_probe_pool
                                if str(it.get("id")) != str(tid)]
        print(f"  [epoch {epoch}][v15] OOD probe task {tid} RETIRED as "
              f"certified noise (self-control flipped) — pool now "
              f"{len(self._ood_probe_pool)}", flush=True)

    def _v15_ood_veto_history(self, fam: str) -> dict:
        """{probe_task_id: veto-count} across all epochs' probe files (only
        files where the veto actually fired, only the tasks named in
        stable_reg). Zero-cost: reads already-logged probe JSONs."""
        import glob as _glob
        counts: dict[str, int] = {}
        pat = os.path.join(self.cfg.out_root, "epochs", "e*",
                           f"ood_probe_{fam or 'cross'}.json")
        for p in sorted(_glob.glob(pat)):
            try:
                with open(p, encoding="utf-8") as f:
                    rec = json.load(f)
            except Exception:  # noqa: BLE001
                continue
            if rec.get("ood_ok", True):
                continue
            for tid in rec.get("stable_reg") or []:
                counts[str(tid)] = counts.get(str(tid), 0) + 1
        return counts

    def _v15_ood_recheck(self, fam: str, ood_res: dict, base_clone,
                         cand_clone, epoch_dir: str, epoch: int,
                         rec: dict) -> dict:
        """Implementation of v15 ood recheck."""
        cfg = self.cfg
        if not getattr(cfg, "v15_ood_recheck", False):
            return ood_res
        if ood_res.get("ood_ok", True):
            return ood_res
        sreg = [str(t) for t in (ood_res.get("stable_reg_tasks")
                                 or ood_res.get("stable_reg") or [])]
        if not sreg:
            return ood_res
        done = getattr(self, "_v15_ood_recheck_done", None)
        if done is None:
            done = self._v15_ood_recheck_done = set()
        key = (epoch, fam or "cross")
        if key in done:
            return ood_res
        hist = self._v15_ood_veto_history(fam or "cross")
        repeat = [t for t in sreg if hist.get(t, 0) >= 3]
        if not repeat:
            ood_res = dict(ood_res)
            ood_res["v15_recheck"] = {
                "skipped": "no probe task at ≥3 vetoes yet",
                "hist": {t: int(hist.get(t, 0)) for t in sreg}}
            return ood_res
        done.add(key)
        tid = repeat[0]
        item = next((it for it in self._ood_probe_pool
                     if str(it.get("id")) == tid), None)
        if item is None:
            return ood_res
        import dataclasses as _dc

        from .gate import _v5_k_trials
        cfg_nc = _dc.replace(cfg, router_cache=False)
        temp = getattr(cfg, "gate_temperature", None)
        tag = f"ood_recheck_{fam or 'cross'}_{tid}"

        def _wins(lib, K, name):
            trs = _v5_k_trials(lib, [item], K, temp,
                               os.path.join(epoch_dir, name), None,
                               cfg_nc, self.router, None, "baseline")
            return [1 if any(bool(r.get("hard")) for r in t) else 0
                    for t in trs]

        try:
            bw = _wins(base_clone, 6, f"{tag}_base")
            cw = _wins(cand_clone, 6, f"{tag}_cand")
            sa = _wins(base_clone, 3, f"{tag}_selfA")
            sb = _wins(base_clone, 3, f"{tag}_selfB")
        except Exception as e:  # noqa: BLE001 — fail-CLOSED
            ood_res = dict(ood_res)
            ood_res["v15_recheck"] = {"error": f"{type(e).__name__}: {e}",
                                      "outcome": "veto_stands (recheck "
                                                 "failed)"}
            return ood_res
        confirmed = all(x == 1 for x in bw) and all(x == 0 for x in cw)
        self_flip = (all(x == 1 for x in sa) and all(x == 0 for x in sb)) \
            or (all(x == 0 for x in sa) and all(x == 1 for x in sb))
        sreg_min = int(getattr(cfg, "v12_ood_stable_reg_min", 2))
        margin_vetoed = float(ood_res.get("net_margin", 0.0) or 0.0) <= \
            float(getattr(cfg, "v12_ood_margin_veto", -2.0))
        remaining = [t for t in sreg if t != tid]
        ood_res = dict(ood_res)
        ood_res["v15_recheck"] = {
            "task": tid, "hist_vetoes": hist.get(tid, 0),
            "base_k6": bw, "cand_k6": cw, "self_a": sa, "self_b": sb,
            "confirmed": confirmed, "self_flip": self_flip,
            "margin_vetoed": margin_vetoed, "remaining_sreg": remaining}
        if self_flip:
            self._v15_retire_probe(tid, fam or "cross", epoch,
                                   {"self_a": sa, "self_b": sb,
                                    "base_k6": bw, "cand_k6": cw})
        if confirmed and not self_flip:
            ood_res["v15_recheck"]["outcome"] = "veto_confirmed"
            print(f"  [epoch {epoch}][v15] {fam} OOD recheck {tid}: "
                  f"regression REPRODUCED at K=6 — veto stands", flush=True)
            return ood_res


        if margin_vetoed or len(remaining) >= sreg_min:
            ood_res["v15_recheck"]["outcome"] = (
                "task_lifted_but_veto_stands (margin or other tasks)")
            return ood_res
        ood_res["v15_recheck"]["outcome"] = (
            "noise_retired_veto_lifted" if self_flip
            else "veto_lifted_not_reproduced")
        ood_res["ood_ok"] = True
        ood_res["stable_reg_tasks"] = remaining
        ood_res["stable_reg"] = remaining
        ood_res["regressed"] = len(remaining)
        print(f"  [epoch {epoch}][v15] {fam} OOD recheck {tid}: "
              f"{ood_res['v15_recheck']['outcome']} (base_k6={bw} "
              f"cand_k6={cw} self={sa}/{sb}) — candidate returns to the "
              f"ratchet verdict", flush=True)
        return ood_res



    @staticmethod
    def _strip_card_stats(card: str) -> str:
        return re.sub(r"\s*\[served:[^\]]*\]\s*$", "", str(card or "")).strip()

    def _v9_update_route_card_stats(self, epoch: int,
                                    base_trials_by_fam: dict) -> None:
        """Implementation of v9 update route card stats."""
        if not getattr(self.cfg, "route_card_stats", True):
            return
        lib = self.library
        stats = lib.meta.setdefault("expert_serve_stats", {})
        for fam, trials in (base_trials_by_fam or {}).items():
            for tr in trials or []:
                for r in tr or []:
                    rid = r.get("routed_id")
                    if not rid:
                        continue
                    s = stats.setdefault(rid, {"wins": 0, "trials": 0})
                    s["wins"] += int(bool(r.get("hard")))
                    s["trials"] += 1
        changed = False
        for r in lib.active:
            s = stats.get(r.id)
            if not s or not s.get("trials"):
                continue
            pct = round(100.0 * s["wins"] / s["trials"])
            fam = str(getattr(r, "family", "") or "")
            card = self._strip_card_stats(r.route_card)
            new_card = (f"{card} [served: {fam or 'family'} tasks, "
                        f"{s['wins']}/{s['trials']} = {pct}% wins in "
                        f"training]")
            if new_card != r.route_card:
                r.route_card = new_card
                changed = True
        if changed:
            lib.router_cache.clear()
            lib.save()
            print(f"  [epoch {epoch}][v9] route cards refreshed with "
                  f"training-side serve stats", flush=True)

    def _v9_update_vacuum_fallback(self, fam: str, old_trials: list) -> None:
        """Implementation of v9 update vacuum fallback."""
        if not getattr(self.cfg, "vacuum_fallback", True):
            return
        sur: dict[str, list] = {}
        for tr in old_trials or []:
            for r in tr or []:
                rid = r.get("routed_id")
                if not rid:
                    continue
                s = sur.setdefault(rid, [0, 0])
                s[1] += 1
                s[0] += int(bool(r.get("hard")))
        if not sur:
            return
        best = max(sur.items(), key=lambda kv: kv[1][0] / max(1, kv[1][1]))
        vf = self.library.meta.setdefault("vacuum_fallback", {})
        if vf.get(fam) != best[0]:
            vf[fam] = best[0]
            self.library.router_cache.clear()
            self.library.save()
            print(f"  [v9] vacuum fallback: {fam} → {best[0]} "
                  f"({best[1][0]}/{best[1][1]} surrogate wins)", flush=True)

    def _v6_sweep_epoch(self, epoch: int, epoch_dir: str, rec: dict) -> None:
        """One full-family sweep epoch (see block comment above)."""
        cfg = self.cfg
        lib = self.library
        from .baseline_store import BaselineStore
        from .gate import _family_ratchet_verdict, _v5_save_trials, _v12_tau_floor
        from .rollout import build_env_for_items, rollout_on_env

        store = BaselineStore(cfg.out_root)
        K = max(1, int(getattr(cfg, "ratchet_trials_k", 3) or 3))
        margin = float(getattr(cfg, "v6_screen_margin", 0.0) or 0.0)




        tau = float(getattr(cfg, "v6_ratchet_tau", 2.0) or 0.0)
        final_top = int(getattr(cfg, "v6_final_top", 1) or 0)
        temp = getattr(cfg, "gate_temperature", None)
        ledger = {"baseline": 0, "candidate": 0}

        fams = self._v5_families()
        polish_fams = [f for f in fams if self._v5_expert_for(f) is not None]
        birth_fams = [f for f in fams if self._v5_expert_for(f) is None]
        rec["v5_family_op"] = "v6_sweep"
        rec["v6_polish_fams"] = list(polish_fams)
        rec["v6_birth_fams"] = list(birth_fams)
        print(f"  [epoch {epoch}][v6] SWEEP: polish={polish_fams} "
              f"birth={birth_fams}", flush=True)

        measures = {f: self._v5_measure_set(f, epoch) for f in polish_fams}





        env = self._v6_get_env(build_env_for_items)

        grew_any = False
        cands: dict = {}
        clones: dict = {}
        base_trials: dict = {}
        try:






            base_clone = lib.eval_clone()
            valids: dict = {}
            missings: dict = {}
            for fam in polish_fams:
                valid, missing = store.valid_for_trials(
                    base_clone, measures[fam]["all"], K)
                valids[fam] = valid
                missings[fam] = missing
            fresh = {fam: [[] for _ in range(K)] for fam in polish_fams}
            for k_i in range(K):
                wave = [it for fam in polish_fams for it in missings[fam]]
                if not wave:
                    break
                d = os.path.join(epoch_dir, f"v6base_pool_k{k_i}")
                os.makedirs(d, exist_ok=True)
                res = rollout_on_env(
                    env, wave, library=base_clone, router=self.router,
                    cfg=cfg, out_dir=d,
                    subset_gamefiles=[str(it["gamefile"]) for it in wave],
                    temperature=temp)



                from .gate import _v15_tag_violations
                _v15_tag_violations(res, d, cfg)
                ledger["baseline"] += len(res)
                by_id = {str(r.get("id")): r for r in res}
                for fam in polish_fams:
                    fresh[fam][k_i] = [by_id[str(it["id"])]
                                       for it in missings[fam]]
            for fam in polish_fams:
                m = measures[fam]
                fresh_ids = {str(it["id"]) for it in missings[fam]}
                fresh_by_k = [{str(r.get("id")): r for r in fresh[fam][k_i]}
                              for k_i in range(K)]
                merged = [[fresh_by_k[k_i][str(it["id"])]
                           if str(it["id"]) in fresh_ids
                           else valids[fam][str(it["id"])][k_i]
                           for it in m["all"]] for k_i in range(K)]
                base_trials[fam] = merged
                store.record_trials(base_clone, fresh[fam], epoch,
                                    tasks=missings[fam])
                anchor_ids = {str(it["id"]) for it in m["anchor"]}
                base_anchor = self._v5_anchor_total(base_trials[fam],
                                                    anchor_ids)
                led = self._v5_family_ledger().setdefault(fam, {})
                led.update({"anchor": float(base_anchor), "epoch": epoch,
                            "n_trials": int(len(m["all"])) * K,
                            "wins": float(sum(
                                sum(1 for r in tr if r.get("hard"))
                                for tr in base_trials[fam]))})
                expert = self._v5_expert_for(fam)
                a = self._v5_apprentices().get(expert.id)
                if a is not None:
                    a["last_anchor"] = float(base_anchor)
                    a["measured_this_epoch"] = True



            self._v9_update_route_card_stats(epoch, base_trials)




            stagnant: set = set()
            if getattr(cfg, "stagnation_boost", True):
                stag_n = int(getattr(cfg, "stagnation_epochs", 4) or 4)
                for fam in polish_fams:
                    ex = self._v5_expert_for(fam)
                    eps = [int(e.get("epoch", 0))
                           for e in (getattr(ex, "evidence", []) or [])
                           if isinstance(e, dict)]
                    last = max(eps) if eps else 0
                    if epoch - last >= stag_n:
                        stagnant.add(fam)
                if stagnant:
                    rec["v9_stagnant_families"] = sorted(stagnant)
                    print(f"  [epoch {epoch}][v9] stagnation boost: "
                          f"{sorted(stagnant)} (no accepted edit ≥ "
                          f"{stag_n} epochs)", flush=True)



            teach_ok = self._teach_preflight(epoch, rec)



            sweep_trajs: dict[str, list[dict]] = {}
            if getattr(cfg, "teacher_trajectory_mining", False):
                all_stable_fail: list[dict] = []
                for _fam in polish_fams:
                    all_stable_fail.extend(
                        self._v5_stable_failures(base_trials[_fam]))
                if all_stable_fail:


                    sweep_trajs = self._mine_teacher_trajs(
                        all_stable_fail, cfg.max_teacher_rollouts_per_family)
                self._teacher_trajectories = sweep_trajs if not getattr(
                    cfg, "teacher_traj_merge", True) else dict(
                    self._teacher_traj_cache)
                rec["teacher_trajectories"] = len(sweep_trajs)
            diags_by_fam: dict = {}
            for fam in polish_fams:
                expert = self._v5_expert_for(fam)
                m = measures[fam]
                old_trials = base_trials[fam]
                stable_fail = self._v5_stable_failures(old_trials)
                stable_ok = self._v5_stable_successes(old_trials)
                pred_dir = os.path.join(epoch_dir, "v6base_pool_k0",
                                        "predictions")
                diags: list = []
                if stable_fail and getattr(cfg, "attribution", True):
                    from .attribution import attribute_failures, save_diagnostics
                    cap_ledger = (self.memory.capability_ledger
                                  if getattr(cfg, "capability_ledger", True)
                                  else {})
                    diags = attribute_failures(stable_fail, lib, cfg,
                                               pred_dir=pred_dir,
                                               source="discovery",
                                               epoch=epoch,
                                               ledger=cap_ledger)
                    if diags:
                        save_diagnostics(diags, epoch_dir,
                                         name=f"attribution_{fam}.json")
                act_diags = [d for d in diags if d.get("class") in
                             ("COVERAGE", "MISGUIDE", "MISSING", "ROUTING")]
                diags_by_fam[fam] = diags
                rec.setdefault("actionable_diagnoses", []).extend(
                    [{"task_id": d["task_id"], "family": d["family"],
                      "class": d["class"]} for d in act_diags])





                if not stable_fail:







                    _guarantee = bool(
                        getattr(cfg, "v12_measure_upgrade", False)
                        and getattr(cfg, "v12_polish_guarantee", False))
                    _soft: list = []
                    if _guarantee and old_trials:
                        _k = len(old_trials)
                        _seen: dict = {}
                        _lost: dict = {}
                        for _tr in old_trials:
                            for _r in _tr or []:
                                _tid = str(_r.get("id"))
                                _seen[_tid] = _seen.get(_tid, 0) + 1
                                if not _r.get("hard"):
                                    _lost.setdefault(_tid, []).append(_r)
                        _soft = [_rs[0] for _tid, _rs in _lost.items()
                                 if _seen.get(_tid, 0) == _k]
                    if _guarantee and _soft:
                        stable_fail = _soft
                        if not diags and getattr(cfg, "attribution", True):



                            from .attribution import attribute_failures, save_diagnostics
                            _cap = (self.memory.capability_ledger
                                    if getattr(cfg, "capability_ledger",
                                               True) else {})
                            diags = attribute_failures(
                                _soft, lib, cfg, pred_dir=pred_dir,
                                source="discovery", epoch=epoch,
                                ledger=_cap)
                            if diags:
                                save_diagnostics(
                                    diags, epoch_dir,
                                    name=f"attribution_{fam}.json")
                                diags_by_fam[fam] = diags
                        rec.setdefault("v12_polish_guarantee", []).append(
                            {"family": fam, "soft_failures": len(_soft)})
                        print(f"  [epoch {epoch}][v12] {fam}: polish "
                              f"guarantee — no all-K failures, but "
                              f"{len(_soft)} wobbling task(s) on the full "
                              f"pool → consistency-polish brief",
                              flush=True)
                    else:
                        rec.setdefault("v6_no_candidate", []).append(fam)
                        print(f"  [epoch {epoch}][v6] {fam}: no stable failures "
                              f"on the measure set — nothing to write from this "
                              f"round", flush=True)
                        continue
                from .aggregator import v5_family_brief
                from .sampler import alias_in as _alias_in
                demo = ""
                if _alias_in(fam, "pick_two_obj") \
                        and getattr(cfg, "two_obj_teacher_path_b", False):
                    demo = self._v5_teacher_demo(m, epoch_dir, fam)
                brief = v5_family_brief(
                    family=fam, mode="polish", rid=expert.id, diags=diags,
                    measure=m, base_results_k=old_trials, library=lib,
                    cfg=cfg, memory=self.memory, teacher_demo=demo,
                    stable_successes=stable_ok, include_capability=True,
                    stagnant=(fam in stagnant))



                if getattr(cfg, "v10_teacher_signal", False) and \
                        getattr(cfg, "v10_anchor_digest", True):
                    _aids = {str(it["id"]) for it in m["anchor"]}
                    _dig = self._v10_anchor_digest(diags, _aids)
                    if _dig:
                        brief["anchor_digest"] = _dig
                    import math as _math
                    _bam = self._v5_anchor_total(old_trials, _aids) / max(1, K)
                    _bar = (float(_math.floor(_bam + 1e-9)) + margin
                            if margin > 0 else _bam)
                    brief["screen_bar"] = (
                        f"current screen bar: a candidate must score ≥ "
                        f"{_bar:g} wins on the {len(m['anchor'])}-task "
                        f"held-out anchor pool (the incumbent baseline "
                        f"scores {_bam:.2f}); ties keep the incumbent")
                    brief["_anchor_combos"] = self._v10_anchor_combos(
                        m["anchor"], list(m.get("rotating") or []),
                        v11=bool(getattr(cfg, "v11_coverage_first", False)))

                if getattr(cfg, "v11_coverage_first", False) and getattr(
                        cfg, "v11_scene_lint", True):
                    brief["_scene_blacklist"] = self._v11_scene_blacklist(fam)




                fam_fail_ids = {str(r.get("id")) for r in stable_fail}
                fam_trajs = {tid: conv for tid, conv in sweep_trajs.items()
                             if tid in fam_fail_ids}








                if getattr(cfg, "v11_coverage_first", False) and getattr(
                        cfg, "v11_fix_traj_wiring", True):
                    from .sampler import _norm_family as _nf
                    from .sampler import family_alias as _fa
                    _want = _fa(fam)
                    _added = 0
                    for tid, conv in getattr(self, "_teacher_trajectories",
                                             {}).items():
                        if tid in fam_trajs:
                            continue
                        _parts = str(tid).split("__")
                        _core = _parts[2] if len(_parts) >= 3 else str(tid)
                        if _nf(_core.split("-")[0]) in _want:
                            fam_trajs[tid] = conv
                            _added += 1
                    if _added:
                        print(f"    [v11] {fam}: traj wiring fix — "
                              f"+{_added} same-family cache entries beyond "
                              f"the stable-fail subset", flush=True)
                fam_trajs = self._topup_teacher_trajs(
                    brief, fam_trajs, stable_fail, cfg)
                if fam_trajs:
                    brief["_teacher_trajs"] = fam_trajs



                if getattr(cfg, "v10_teacher_signal", False):
                    brief["_teacher_traj_meta"] = dict(
                        self._teacher_traj_meta)
                directives = self._v6_variant_directives(
                    fam, diags=diags_by_fam.get(fam))
                if fam in stagnant:




                    S = max(1, int(getattr(cfg, "v6_seeds_per_perspective", 2)
                                   or 1))
                    directives = directives[::S][:2]
                    if directives:
                        directives = [d + "\nSTAGNATION BOOST: this family "
                                      "has been stuck — treat the rotB "
                                      "evidence in the brief as first-class."
                                      for d in directives]
                if not teach_ok:

                    rec.setdefault("v6_no_candidate", []).append(fam)
                    print(f"  [epoch {epoch}][v6] {fam}: teach SKIPPED "
                          f"(endpoint preflight failed — external epoch)",
                          flush=True)
                    continue
                pkg = self._teach_with_lane_recovery(
                    {"shared": None,
                     "routed": {expert.id: brief}, "new": []},
                    pred_dir=pred_dir,
                    variants={expert.id: directives},
                    teacher_trajectories=getattr(self, '_teacher_trajectories', {}))
                rec.setdefault("teach_stats", {})[fam] = pkg.get("_stats")
                self._record_detox(pkg, epoch_dir)
                variants = ((pkg.get("routed_variants") or {})
                            .get(expert.id) or [])
                if not variants:
                    one = pkg["routed"].get(expert.id)
                    variants = [one] if one is not None else []
                variants = [v for v in variants
                            if v and str(v.get("content") or "").strip()]





                variants = [v for v in variants
                            if not (v.get("content") == expert.content
                                    and v.get("route_card",
                                              expert.route_card)
                                    == expert.route_card)]






                seen_bodies: set = set()
                deduped: list = []
                for v in variants:
                    key = (v.get("content"),
                           v.get("route_card", expert.route_card))
                    if key in seen_bodies:
                        continue
                    seen_bodies.add(key)
                    deduped.append(v)
                if len(deduped) < len(variants):
                    print(f"  [epoch {epoch}][v6] {fam}: deduped "
                          f"{len(variants) - len(deduped)} identical "
                          f"variant(s) — Best-of-{len(deduped)} effective",
                          flush=True)
                variants = deduped





                if getattr(cfg, "v10_teacher_signal", False) and \
                        getattr(cfg, "v10_behavioral_dedup", True):
                    from .teacher import _behaviorally_equivalent
                    kept: list = []
                    n_dropped = 0
                    for v in variants:
                        vb = str(v.get("content") or "")
                        if any(_behaviorally_equivalent(vb, str(
                                k2.get("content") or "")) for k2 in kept):
                            n_dropped += 1
                            continue
                        kept.append(v)
                    if n_dropped:
                        rec.setdefault("v10_dedup", {})[fam] = n_dropped
                        print(f"  [epoch {epoch}][v10] {fam}: {n_dropped} "
                              f"behaviorally-equivalent sibling(s) dropped "
                              f"before the screen (rule-set dedup)",
                              flush=True)
                    variants = kept
                if not variants:
                    rec.setdefault("v6_no_candidate", []).append(fam)
                    print(f"  [epoch {epoch}][v6] {fam}: teach produced no "
                          f"candidates ({_no_cand_reason(pkg)}) — family "
                          f"passes this round",
                          flush=True)
                    continue

                cdir = os.path.join(epoch_dir, "candidates")
                os.makedirs(cdir, exist_ok=True)
                for vi, v in enumerate(variants):
                    try:
                        with open(os.path.join(
                                cdir, f"v6_{fam}_c{vi}.md"), "w",
                                encoding="utf-8") as f:
                            f.write(str(v.get("content") or ""))
                    except Exception:  # noqa: BLE001
                        pass

                fam_clones, fam_cands = [], []
                for v in variants:
                    card_changed = self._strip_card_stats(
                        v.get("route_card", expert.route_card)) \
                        != self._strip_card_stats(expert.route_card)
                    clone = lib.eval_clone(routed_overrides={expert.id: {
                        "content": v["content"],
                        "route_card": v.get("route_card", expert.route_card),
                        "signature_keywords": v.get(
                            "signature_keywords", expert.signature_keywords)}})
                    if card_changed:
                        from .gate import _routing_hygiene_probe
                        hyg = _routing_hygiene_probe(
                            clone, expert.id, fam,
                            self._fixed_gate or self.train_items, self.router,
                            cfg, n=int(getattr(cfg, "ratchet_hygiene_n", 8)),
                            adjudicate_base=lib)
                        if not hyg.get("ok"):
                            rec.setdefault("v6_rejected", []).append(
                                {"family": fam,
                                 "variant": v.get("variant_idx"),
                                 "why": "card change steals "
                                        f"{hyg.get('stolen')}"})
                            continue
                    fam_clones.append(clone)
                    fam_cands.append(v)
                if fam_cands:
                    cands[fam] = fam_cands
                    clones[fam] = fam_clones


                if getattr(cfg, "v10_teacher_signal", False) and variants:
                    v0 = variants[0]
                    rec.setdefault("traj_pair_rate", {})[fam] = {
                        "pairs": int(v0.get("traj_pairs", 0) or 0),
                        "lessons": int(v0.get("traj_pairs_base", 0) or 0),
                        "cache": len(fam_trajs)}
                print(f"  [epoch {epoch}][v6] {fam}: {len(fam_cands)} "
                      f"candidates ready (Best-of-{len(directives)})",
                      flush=True)







            screen_pools: dict = {}
            screen_bases: dict = {}
            for fam in cands:
                anchor_ids_f = {str(it["id"]) for it in measures[fam]["anchor"]}
                base_mean = self._v5_anchor_total(
                    base_trials[fam], anchor_ids_f) / max(1, K)
                pool = list(measures[fam]["anchor"])








                _val_n = int(getattr(cfg, "qa_screen_val_n", 24) or 0)
                _val_src = [it for it in (measures[fam].get("val") or [])
                            if str(it["id"]) not in anchor_ids_f]
                if _val_n > 0 and _val_src:
                    _bwins: dict = {}
                    for _tr in (base_trials.get(fam) or []):
                        for _r in _tr or []:
                            _bwins[str(_r.get("id"))] = _bwins.get(
                                str(_r.get("id")), 0.0) + (
                                    1.0 if _r.get("hard") else 0.0)
                    _val_src.sort(key=lambda it: (
                        _bwins.get(str(it["id"]), 0.0), str(it["id"])))
                    _add = _val_src[:_val_n]
                    if _add:
                        pool = pool + _add
                        anchor_ids_f = {str(it["id"]) for it in pool}
                        base_mean = self._v5_anchor_total(
                            base_trials[fam], anchor_ids_f) / max(1, K)
                        print(f"  [epoch {epoch}][v6-L1] {fam}: screen pool "
                              f"+= {len(_add)} val items (pool={len(pool)}, "
                              f"base={base_mean:g})", flush=True)







                _mix = float(getattr(cfg, "screen_mix_failures", 0.0) or 0.0)
                if _mix > 0:
                    _fail_ids = {str(r.get("id")) for r in
                                 self._v5_stable_failures(base_trials[fam])}
                    _extra = [it for it in (measures[fam].get("all") or [])
                              if str(it["id"]) in _fail_ids
                              and str(it["id"]) not in anchor_ids_f]
                    _n_extra = min(len(_extra), int(round(
                        len(measures[fam]["anchor"]) * _mix)))
                    if _n_extra > 0:
                        pool = pool + _extra[:_n_extra]
                        anchor_ids_f = {str(it["id"]) for it in pool}
                        base_mean = self._v5_anchor_total(
                            base_trials[fam], anchor_ids_f) / max(1, K)
                        print(f"  [epoch {epoch}][v6] {fam}: screen pool "
                              f"+= {_n_extra} stable failures "
                              f"(mix={_mix:g}, pool={len(pool)}, "
                              f"base={base_mean:g})", flush=True)
                if getattr(cfg, "screen_joint_when_saturated", True) and \
                        base_mean >= len(measures[fam]["anchor"]) - 0.5:
                    rot_a = [it for it in (measures[fam].get("rotating") or [])]
                    joint_ids = anchor_ids_f | {str(it["id"]) for it in rot_a}
                    base_anchor_only = base_mean
                    pool = pool + rot_a
                    base_mean = self._v5_anchor_total(
                        base_trials[fam], joint_ids) / max(1, K)
                    print(f"  [epoch {epoch}][v6] {fam}: anchors saturated "
                          f"({base_anchor_only:g}/{len(measures[fam]['anchor'])})"
                          f" — joint screen on anchor∪rotA ({len(pool)} tasks, "
                          f"joint base {base_mean:g})", flush=True)
                screen_pools[fam] = pool
                screen_bases[fam] = base_mean
            screen_scores: dict = {f: [] for f in cands}



            screen_detail: dict = {f: [] for f in cands}
            max_n = max((len(v) for v in cands.values()), default=0)
            for j in range(max_n):
                wave_items, overrides = [], {}
                for fam, fam_cands in cands.items():
                    if j >= len(fam_cands):
                        continue
                    for it in screen_pools[fam]:
                        wave_items.append(it)
                        overrides[str(it["id"])] = clones[fam][j]
                if not wave_items:
                    continue
                d = os.path.join(epoch_dir, f"v6screen_j{j}")
                os.makedirs(d, exist_ok=True)
                res = rollout_on_env(
                    env, wave_items, library=lib, router=self.router,
                    cfg=cfg, out_dir=d,
                    subset_gamefiles=[str(it["gamefile"])
                                      for it in wave_items],
                    temperature=temp, library_overrides=overrides)
                ledger["candidate"] += len(res)
                by_id = {str(r.get("id")): r for r in res}
                from .gate import _gate_score_key as _gsk
                _mk = _gsk()
                for fam in cands:
                    if j >= len(cands[fam]):
                        continue
                    tot = sum(float(by_id.get(str(it["id"]), {}).get(_mk) or 0.0)
                              for it in screen_pools[fam])
                    screen_scores[fam].append(tot)
                    if getattr(cfg, "v10_teacher_signal", False) and \
                            getattr(cfg, "v10_screen_feedback", True):
                        screen_detail[fam].append(
                            {str(it["id"]): bool(
                                by_id.get(str(it["id"]), {}).get("hard"))
                             for it in screen_pools[fam]})


            winners: dict = {}
            admit_ties = max(1, int(getattr(cfg, "screen_admit_ties", 1) or 1))
            for fam, fam_cands in cands.items():
                base_anchor_mean = screen_bases[fam]
                pool_n = len(screen_pools[fam])
                scores = screen_scores[fam]
                wi = self._v6_screen_pick(
                    base_anchor_mean, scores, margin, anchor_n=pool_n,
                    grid_align=bool(getattr(cfg, "screen_grid_align", True)))



                top = max(scores) if scores else None
                ties = ([i for i, s in enumerate(scores) if s == top]
                        if top is not None else [])
                rec.setdefault("v6_screen", {})[fam] = {
                    "base_anchor_mean": base_anchor_mean,
                    "scores": scores, "winner": wi,
                    "pool": ("anchor+rotA"
                             if pool_n > len(measures[fam]["anchor"])
                             else "anchor"),
                    "ties": ties,
                }
                if len(ties) > 1:
                    print(f"  [epoch {epoch}][v6] {fam}: screen tie at "
                          f"{top:g} among candidates {ties}", flush=True)



                if (wi is None or wi >= len(fam_cands)) \
                        and getattr(cfg, "qa_screen_playoff", False) \
                        and getattr(cfg, "bench", "alfworld") == "searchqa":
                    try:
                        wi = self._v6_screen_playoff(
                            fam, fam_cands, clones[fam], scores,
                            screen_pools[fam], measures[fam],
                            base_trials[fam], margin, epoch_dir, env,
                            ledger, rec, epoch, K)
                    except Exception as e:  # noqa: BLE001 — a playoff flap
                        import traceback
                        traceback.print_exc()
                        print(f"  [epoch {epoch}][v6-L2] {fam}: playoff "
                              f"failed ({type(e).__name__}: {e})", flush=True)
                        wi = None
                if wi is None or wi >= len(fam_cands):
                    best = max(scores) if scores else 0.0
                    rec.setdefault("v6_rejected", []).append(
                        {"family": fam,
                         "why": f"screen: best {best:g} does not clear "
                                f"base {base_anchor_mean:g} + {margin:g}"})
                    print(f"  [epoch {epoch}][v6] {fam}: no candidate "
                          f"cleared the screen (scores={scores}, base="
                          f"{base_anchor_mean:g})", flush=True)





                    if getattr(cfg, "v10_teacher_signal", False) and \
                            getattr(cfg, "v10_screen_feedback", True):
                        try:
                            bi = scores.index(best) if scores else 0
                            bcand = fam_cands[bi] if bi < len(fam_cands) else {}
                            bp = ""
                            bbody = str((bcand or {}).get("content") or "")
                            if bbody.strip():
                                cdir = os.path.join(epoch_dir, "candidates")
                                os.makedirs(cdir, exist_ok=True)
                                bp = os.path.join(
                                    cdir, f"v6_{fam}_screenbest.md")
                                with open(bp, "w", encoding="utf-8") as fh:
                                    fh.write(bbody)


                            base_wins: dict = {}
                            for tr in (base_trials.get(fam) or []):
                                for r in tr or []:
                                    t = str(r.get("id"))
                                    base_wins[t] = base_wins.get(t, 0.0) + (
                                        1.0 if r.get("hard") else 0.0)
                            cdet = (screen_detail.get(fam) or [])
                            cdet = cdet[bi] if bi < len(cdet) else {}
                            per_task = [
                                {"task_id": _short_tid(str(it["id"])),
                                 "base": base_wins.get(str(it["id"]), 0.0),
                                 "cand": 1.0 if cdet.get(str(it["id"]))
                                        else 0.0}
                                for it in screen_pools[fam]]
                            expert = self._v5_expert_for(fam)
                            lane = (f"routed:{expert.id}" if expert is not None
                                    else f"new:{fam}")
                            self.memory.record_screen_rejection(
                                family=fam, epoch=epoch, lane_channel=lane,
                                best=float(best),
                                bar=float(base_anchor_mean) + float(margin),
                                per_task=per_task, body_path=bp,
                                summary=(bcand or {}).get("change_summary"))
                        except Exception as e:  # noqa: BLE001 — feedback must
                            print(f"  [epoch {epoch}][v10] screen feedback "
                                  f"for {fam} failed ({type(e).__name__}: {e})",
                                  flush=True)
                    continue
                admitted = [wi]
                if admit_ties > 1 and len(ties) > 1:
                    admitted += [i for i in ties if i != wi][:admit_ties - 1]
                    if len(admitted) > 1:
                        print(f"  [epoch {epoch}][v6] {fam}: admitting tied "
                              f"candidates {admitted} to the finals "
                              f"(screen_admit_ties={admit_ties})", flush=True)
                winners[fam] = [(fam_cands[i], clones[fam][i], scores[i])
                                for i in admitted]


            if len(winners) > 4:
                print(f"  [epoch {epoch}][v6] WARNING: {len(winners)} "
                      f"families cleared the screen in one epoch — check "
                      f"for screen noise", flush=True)







            max_admit = max((len(v) for v in winners.values()), default=0)
            final_trials: dict = {f: [[] for _ in winners[f]] for f in winners}
            for ei in range(max_admit):
                for k_i in range(K):
                    wave_items, overrides = [], {}
                    for fam, entries in winners.items():
                        if ei >= len(entries):
                            continue
                        _c, clone, _s = entries[ei]
                        for it in measures[fam]["all"]:
                            wave_items.append(it)
                            overrides[str(it["id"])] = clone
                    if not wave_items:
                        continue
                    dname = (f"v6final_k{k_i}" if max_admit == 1
                             else f"v6final_e{ei}_k{k_i}")
                    d = os.path.join(epoch_dir, dname)
                    os.makedirs(d, exist_ok=True)
                    res = rollout_on_env(
                        env, wave_items, library=lib, router=self.router,
                        cfg=cfg, out_dir=d,
                        subset_gamefiles=[str(it["gamefile"])
                                          for it in wave_items],
                        temperature=temp, library_overrides=overrides)


                    from .gate import _v15_tag_violations
                    _v15_tag_violations(res, d, cfg)
                    ledger["candidate"] += len(res)
                    by_id = {str(r.get("id")): r for r in res}
                    for fam, entries in winners.items():
                        if ei >= len(entries):
                            continue
                        final_trials[fam][ei].append(
                            [by_id[str(it["id"])] for it in measures[fam]["all"]])


            for fam, entries in winners.items():
                expert = self._v5_expert_for(fam)
                m = measures[fam]
                anchor_ids = {str(it["id"]) for it in m["anchor"]}



                best = None
                for ei, (cand_e, clone_e, s_score_e) in enumerate(entries):
                    v_e = _family_ratchet_verdict(
                        base_trials[fam], final_trials[fam][ei], m["all"],
                        float(getattr(cfg, "rho_family", 1.0)),
                        anchor_ids=anchor_ids,
                        tau_floor=_v12_tau_floor(cfg),
                        **_ratchet_msf_kwargs(cfg))
                    v_e["screen_score"] = s_score_e
                    if best is None or float(v_e.get("margin", 0.0) or 0.0) > best[0]:
                        best = (float(v_e.get("margin", 0.0) or 0.0), ei,
                                v_e, cand_e, clone_e)
                _bm, _ei, v, cand, clone = best
                if len(entries) > 1:
                    print(f"  [epoch {epoch}][v6] {fam}: best of "
                          f"{len(entries)} admitted = entry {_ei} "
                          f"(margin {_bm:g})", flush=True)
                _v5_save_trials(epoch_dir, f"v6fam_{fam}",
                                base_trials[fam], final_trials[fam][_ei])
                v["screen_score"] = entries[_ei][2]




                v, old_m, new_m = self._v9_gate_stats(
                    v=v, old_trials=base_trials[fam],
                    new_trials=final_trials[fam][_ei], items=m["all"],
                    rho=float(getattr(cfg, "rho_family", 1.0)),
                    anchor_ids=anchor_ids, base_clone=base_clone,
                    cand_clone=clone, epoch_dir=epoch_dir,
                    tag=f"v6final_{fam}", env=env, ledger=ledger,
                    store=store, epoch=epoch)



                eff_margin = float(v.get("margin_anchored",
                                         v.get("margin", 0.0)) or 0.0)
                if v.get("accept") and eff_margin < tau:
                    v["accept"] = False
                    v["why"] = (f"margin {eff_margin:g} < "
                                f"tau {tau:g} (noise floor)")




                self._v14_evaltemp_rescue(
                    fam, v, base_clone, clone,
                    list(m.get("anchor") or m["all"])[:8], epoch_dir, env,
                    epoch, f"v14resc_v6final_{fam}", lane="v6_sweep")


                self._v15_compliance_rescue(
                    fam, v, base_clone, clone,
                    list(m.get("anchor") or m["all"])[:8], epoch_dir, env,
                    epoch, f"v15resc_v6final_{fam}", lane="v6_sweep")


                if v.get("accept") \
                        and getattr(cfg, "v11_coverage_first", False) \
                        and getattr(cfg, "v11_fresh_confirm", True) \
                        and tau <= eff_margin < 2 * tau:
                    if not self._v11_fresh_confirm(
                            fam, v, base_clone, clone, m, epoch_dir,
                            env, ledger, epoch, K, rec):
                        v["accept"] = False
                        v["why"] = (f"fresh-task confirmation failed "
                                    f"(noise-band margin {eff_margin:g})")



                if v.get("accept") and getattr(cfg, "finals_three_groups", True):
                    nets = self._v6_group_nets(old_m, new_m, m)
                    v["group_nets"] = nets
                    bad = {g: n for g, n in nets.items() if n < -1.0}
                    if bad:
                        v["accept"] = False
                        v["why"] = (f"group gate: {bad} net below −1 "
                                    f"(all groups {nets})")
                        print(f"  [epoch {epoch}][v6] {fam}: group gate "
                              f"BLOCKED candidate — nets {nets}", flush=True)


                self._v9_flip_details(
                    v, epoch_dir,
                    ("v6final" if max_admit == 1 else f"v6final_e{_ei}"),
                    base_diags=diags_by_fam.get(fam))

                if v.get("accept") and getattr(cfg, "v13_evaltemp_confirm",
                                               False):
                    _ok07, _d07 = self._v13_evaltemp_confirm(
                        fam, base_clone, clone,
                        list(m.get("anchor") or m["all"])[:8],
                        epoch_dir, env, epoch, f"v13conf_{fam}")
                    v["evaltemp_confirm"] = _d07
                    if not _ok07:
                        v["accept"] = False
                        v["why"] = (f"eval-temp confirm failed: cand "
                                    f"{_d07.get('cand_total')} < base "
                                    f"{_d07.get('base_total')} @"
                                    f"{float(getattr(cfg, 'v13_evaltemp', 0.7)):g}")
                pkg = {"shared": None, "routed": {expert.id: cand},
                       "new": []}





                if getattr(cfg, "v10_teacher_signal", False):
                    self._candidate_paths = getattr(self, "_candidate_paths", {}) or {}
                    try:
                        cdir = os.path.join(epoch_dir, "candidates")
                        os.makedirs(cdir, exist_ok=True)
                        jp = os.path.join(cdir, f"v6_{fam}_judged.md")
                        with open(jp, "w", encoding="utf-8") as fh:
                            fh.write(str(cand.get("content") or ""))
                        self._candidate_paths[f"routed:{expert.id}"] = jp
                    except Exception:  # noqa: BLE001
                        pass
                if v.get("accept") and final_top > 0:




                    if getattr(cfg, "ood_probe", False) and getattr(
                            self, "_ood_probe_pool", None):
                        from .gate import _ood_probe_check
                        base_clone = lib.eval_clone()
                        try:



                            ood_res = _ood_probe_check(
                                base_clone, clone, self._ood_probe_pool,
                                cfg, self.router, epoch_dir, epoch,
                                family=fam)
                        except Exception as e:  # noqa: BLE001 — a probe



                            if getattr(cfg, "v11_coverage_first", False) \
                                    and getattr(cfg, "v11_ood_veto", True):
                                try:
                                    ood_res = _ood_probe_check(
                                        base_clone, clone,
                                        self._ood_probe_pool,
                                        cfg, self.router, epoch_dir, epoch,
                                        family=fam)
                                    print(f"  [epoch {epoch}][v6] {fam} OOD "
                                          f"probe retry after "
                                          f"{type(e).__name__} succeeded",
                                          flush=True)
                                except Exception as e2:  # noqa: BLE001
                                    ood_res = {"ood_ok": False,
                                               "error": f"{e} / retry: {e2}"}
                                    print(f"  [epoch {epoch}][v6] {fam} OOD "
                                          f"probe failed twice "
                                          f"({type(e2).__name__}) — "
                                          f"fail-CLOSED reject", flush=True)
                            else:
                                print(f"  [epoch {epoch}][v6] {fam} OOD probe failed "
                                      f"({type(e).__name__}: {e}) — skipping guard",
                                      flush=True)
                                ood_res = {"ood_ok": True, "error": str(e)}
                        rec.setdefault("v6_ood_probe", {})[fam] = ood_res


                        ood_res = self._v15_ood_recheck(
                            fam, ood_res, base_clone, clone, epoch_dir,
                            epoch, rec)
                        rec["v6_ood_probe"][fam] = ood_res
                        if not ood_res.get("ood_ok", True):
                            v["accept"] = False
                            v["why"] = (f"OOD probe regression: {ood_res['regressed']} "
                                        f"tasks regressed (≥{cfg.ood_regression_threshold})")
                            print(f"  [epoch {epoch}][v6] {fam} OOD REJECT: "
                                  f"{ood_res['regressed']} tasks regressed on probe",
                                  flush=True)




                rec.setdefault("v5_family_verdicts", {})[fam] = {
                    k: v.get(k) for k in
                    ("accept", "base_total", "cand_total", "margin",
                     "margin_anchored", "per_k_margins", "sign_positive",
                     "sequential_triggered",
                     "stable_fix", "stable_reg", "why", "screen_score",
                     "group_nets", "v14_rescue", "v15_rescue",
                     "base_violations", "cand_violations",
                     "fixed_detail", "regressed_detail")}
                if v.get("accept") and final_top > 0:
                    self._v5_polish_replace(expert, cand, v, epoch, rec)
                    grew_any = True
                    store.record_trials(clone, new_m, epoch, tasks=m["all"])
                    self._v5_warm_router_cache(new_m)
                    self.memory.clear_wip_base(f"routed:{expert.id}")
                    self.memory.record_decision(
                        accepted=True, pkg=pkg,
                        gate_report={"whole": {"v5_ratchet": v}},
                        epoch=epoch,
                        channel_paths=getattr(self, "_candidate_paths", {}))
                else:
                    why = (v.get("why", "") if not v.get("accept")
                           else "final_top=0 (screen-only debug mode)")
                    rec.setdefault("v5_rejected", []).append(
                        {"family": fam, "mode": "polish", "why": why})
                    self.memory.record_decision(
                        accepted=False, pkg=pkg,
                        gate_report={"whole": {"v5_ratchet": v}},
                        epoch=epoch,
                        channel_paths=getattr(self, "_candidate_paths", {}))
                    print(f"  [epoch {epoch}][v6] {fam} polish REJECTED: "
                          f"{why} (cand={v.get('cand_total')} base="
                          f"{v.get('base_total')})", flush=True)
        finally:


            pass


        for fam in birth_fams:
            if self._v5_family_op(fam, epoch, epoch_dir, rec):
                grew_any = True


        shared_grew = self._v5_shared_op(epoch, epoch_dir, rec,
                                         env_override=env)
        self._v5_demote_check(epoch, rec)
        if getattr(cfg, "v12_measure_upgrade", False):
            rec["v12_effective_coverage"] = self._v12_effective_coverage()
        rec["ledger"] = dict(ledger)
        rec["accepted"] = bool(grew_any or shared_grew)
        rec["action"] = ("accept" if rec["accepted"] else "reject")
        self.memory.save()
        self.library.save()
        print(f"  [epoch {epoch}][v6] SWEEP done: K={self.library.K} "
              f"apprentices={len(self._v5_apprentices())} "
              f"grew={'YES' if rec['accepted'] else 'no'}", flush=True)

    def _run_epoch_v5_cold(self, epoch: int, epoch_dir: str,
                           rec: dict) -> None:
        """Cold start (empty library): coverage rollout → teach shared +
        one birth candidate per family → shared ratchet (empty vs shared)
        → per-family birth ratchets on top of the accepted shared →
        commit apprentices. ≈ (24×2 + 6×16×3×2) rollouts ≈ 2.5-3h."""
        cfg = self.cfg
        lib = self.library
        from .baseline_store import BaselineStore
        from .gate import _family_ratchet_verdict, _v5_save_trials, _v12_tau_floor, evaluate_shared_ratchet


        cold_n = min(cfg.batch_size, len(self.train_items))
        cold_items = coverage_cold_start(self.train_items, cold_n,
                                         cfg.seed + epoch)
        rollout_dir = os.path.join(epoch_dir, "student_rollout")
        results = student_rollout(cold_items, library=lib, router=self.router,
                                  cfg=cfg, out_dir=rollout_dir)
        hard, _soft = compute_score(results)
        rec["rollout_hard"] = round(hard, 4)
        rec["rollout_n"] = len(results)
        pred_dir = os.path.join(rollout_dir, "predictions")
        lesson_records = analyze_batch(results, lib, cfg, pred_dir=pred_dir,
                                       teacher_ref_dir="", memory=self.memory)
        all_lessons = [l for r in lesson_records for l in r["lessons"]]
        self.memory.observe_lessons(all_lessons, epoch)
        diags: list = []
        if getattr(cfg, "attribution", True):
            from .attribution import attribute_failures, save_diagnostics
            cap_ledger = (self.memory.capability_ledger
                          if getattr(cfg, "capability_ledger", True) else {})
            diags = attribute_failures(results, lib, cfg, pred_dir=pred_dir,
                                       source="discovery", epoch=epoch,
                                       ledger=cap_ledger)
            if diags:
                save_diagnostics(diags, epoch_dir)
        rec["actionable_diagnoses"] = [
            {"task_id": d["task_id"], "family": d["family"],
             "class": d["class"]}
            for d in diags if d.get("class") in
            ("COVERAGE", "MISGUIDE", "MISSING", "ROUTING", "BOUNDARY")]


        covered = {d.get("family") for d in diags}
        synth: list = []
        for fam in self._v5_families():
            if fam in covered:
                continue
            for i, it in enumerate(self._family_pool_items(fam)):
                synth.append({
                    "task_id": f"cold_{fam}_{i}",
                    "goal": str(it.get("task_description") or ""),
                    "family": fam, "class": "COVERAGE",
                    "source": "cold_start", "epoch": epoch,
                    "adjudicated_by": "deterministic",
                    "culprit_rule": "", "culprit_channel": "",
                    "missing_rule": "", "evidence_steps": [],
                    "fix_direction": f"cold start: family '{fam}' has no "
                                     f"expert — write the family expert",
                    "mechanical": {},
                })
        diags = diags + synth

        assignment = assign_lessons(all_lessons, lib, cfg)
        brief_pkg = aggregate_cold_start(assignment, lib, cfg)





        from .bench import is_qa as _is_qa_cold
        _qa_sections = bool(_is_qa_cold()
                            and getattr(cfg, "qa_section_inject", False))
        if _qa_sections and brief_pkg.get("shared"):







            from collections import Counter as _Counter
            _act = [d for d in diags if d.get("class") in
                    ("COVERAGE", "MISGUIDE", "MISSING", "ROUTING", "BOUNDARY")]
            _fc = _Counter(str(d.get("family") or "") for d in _act)
            _fc.pop("", None)
            first_fam = (_fc.most_common(1)[0][0] if _fc
                         else (self._v5_families() or [""])[0])
            sh = brief_pkg["shared"]
            fam_diags = [d for d in _act if d.get("family") == first_fam]
            if first_fam:
                from .attribution import diagnosis_table_lines as _dtl
                sh["family_section"] = first_fam
                if fam_diags:
                    sh["diagnoses"] = fam_diags
                    sh["diagnosis_table"] = _dtl(fam_diags, first_fam,
                                                 cfg=cfg)
            sh["commonality_summary"] = (
                "SCOPE RULE (SearchQA): the shared manual holds ONLY the "
                "general answer workflow — read the question → name the "
                "expected answer TYPE → locate the passage sentence where "
                "the question's keywords co-occur → copy the SHORTEST "
                "canonical span as the answer → wrap it in <answer> tags. "
                "Add the answer-FORM discipline: gold answers are short "
                "canonical spans (~2 words on average) — never pad with "
                "first names, modifiers, subtitles, units or parentheticals "
                "the question did not ask for; use the passage's own "
                "surface form ('&' vs 'and'). Do NOT write any specific "
                "answer, and do NOT write question-type-specific rules — "
                "those belong in the per-family sections that grow in later "
                "epochs.\n\n"
                + str(brief_pkg["shared"].get("commonality_summary") or ""))
            if first_fam:
                sh["commonality_summary"] += (
                    f"\n\nTHIS EPOCH ALSO WRITES THE FIRST FAMILY CHAPTER: "
                    f"'{first_fam}'. Return it as \"family_section_content\" "
                    f"(it is composed into the manual as the marked "
                    f"<!-- FAMILY_SECTION {first_fam} --> block "
                    f"automatically), and return the general workflow above "
                    f"as \"shared_base\". The chapter's content duties, in "
                    f"priority order: (1) CANONICAL ANSWER FORM for this "
                    f"question type — the BOUNDARY rows below show the "
                    f"student finding the right span but padding it; state "
                    f"the exact surface convention (how short, what to "
                    f"drop, punctuation, date granularity). (2) EVIDENCE "
                    f"LOCATION discipline for this type. (3) NEVER a "
                    f"specific answer — rules only.")
        elif getattr(cfg, "v5_shared_crossfamily_scope", True) \
                and brief_pkg.get("shared"):
            brief_pkg["shared"]["commonality_summary"] = (
                "SCOPE RULE (strict): the Shared manual holds ONLY cross-family "
                "discipline — systematic search, opening/inspecting containers, "
                "exact-destination binding, loop avoidance, and signal reading. "
                "Do NOT include family-specific transform mechanics (clean/heat/"
                "cool commands, look-at-lamp handling, two-object sequencing): "
                "those belong in the dedicated family experts being born this "
                "same epoch, and duplicating them here makes the experts "
                "redundant. Keep the manual lean.\n\n"
                + str(brief_pkg["shared"].get("commonality_summary") or ""))
        from .aggregator import v5_family_brief
        births = []
        measures = {}
        for fam in self._v5_families():
            measures[fam] = self._v5_measure_set(fam, epoch)



            if _qa_sections and fam in set(getattr(cfg, "no_card_families", None) or []):
                continue
            births.append(v5_family_brief(
                family=fam, mode="birth", rid=None, diags=diags,
                measure=measures[fam], base_results_k=[], library=lib,
                cfg=cfg, memory=self.memory))
        brief_pkg["new"] = births


        if not self._teach_preflight(epoch, rec):
            rec["accepted"] = False
            rec["action"] = "skip_teach_external"
            return









        if _qa_sections:
            grew = False
            for fam in self._v5_families():
                try:
                    if self._v5_family_op(fam, epoch, epoch_dir, rec):
                        grew = True
                except Exception as _e:  # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    rec.setdefault("qa_section_errors", []).append(
                        f"{fam}: {type(_e).__name__}: {_e}")
            rec["accepted"] = bool(grew)
            rec["action"] = "accept" if grew else "reject"
            self.memory.save()
            self.library.save()
            print(f"  [epoch {epoch}][v5 cold/qa] per-family section lanes "
                  f"done — grew={'YES' if grew else 'no'} "
                  f"K={self.library.K}", flush=True)
            return
        pkg = self._teach_with_lane_recovery(
            brief_pkg, pred_dir=pred_dir,
            teacher_trajectories=getattr(self, '_teacher_trajectories', {}))
        self._record_detox(pkg, epoch_dir)
        pkg = self._filter_overlapping_new(pkg, epoch, rec)
        self._archive_candidates(pkg, epoch_dir, epoch)






        if pkg.get("shared") and not _qa_sections:
            _tc_words = ("transform", "clean", "cool", "heat")
            sc = str(pkg["shared"].get("content") or "").lower()
            if not any(w in sc for w in _tc_words):
                print("  [cold][check] shared manual lacks the transform "
                      "concept — one re-teach with feedback", flush=True)
                retry_brief = dict(brief_pkg["shared"])
                retry_brief["commonality_summary"] = (
                    str(retry_brief.get("commonality_summary", ""))
                    + " REWRITE REASON: the previous draft never stated the "
                    "transform-before-place rule (clean with sinkbasin / "
                    "cool with fridge / heat with microwave). Writing "
                    "principle 1 REQUIRES the shared manual to cover it.")
                pkg2 = teach({"shared": retry_brief, "routed": {}, "new": []},
                             lib, cfg, pred_dir=pred_dir, memory=self.memory)
                self._record_detox(pkg2, epoch_dir)
                if pkg2.get("shared") and str(
                        pkg2["shared"].get("content") or ""):
                    sc2 = str(pkg2["shared"]["content"]).lower()
                    if any(w in sc2 for w in _tc_words):
                        pkg["shared"] = pkg2["shared"]
                        print("  [cold][check] rewrite closed the transform "
                              "gap", flush=True)
                    else:
                        print("  [cold][check] rewrite still lacks the "
                              "transform concept — keeping the original "
                              "draft (the ratchet decides)", flush=True)
        if not (pkg.get("shared") or pkg.get("new")):
            rec["accepted"] = False
            rec["action"] = "skip_no_candidate"
            return

        union: list = []
        seen_ids: set = set()
        glob = []
        if getattr(cfg, "ratchet_polish", True) or pkg.get("shared"):
            from .sampler import global_rotating_set
            glob = global_rotating_set(self.train_items, epoch, cfg,
                                       exclude_ids=self._v5_exclude_ids())
        for it in glob:
            if str(it["id"]) not in seen_ids:
                seen_ids.add(str(it["id"]))
                union.append(it)
        for fam, m in measures.items():
            for it in m["all"]:
                if str(it["id"]) not in seen_ids:
                    seen_ids.add(str(it["id"]))
                    union.append(it)
        env = None
        try:
            from .rollout import build_env_for_items
            env = build_env_for_items(union, len(union), cfg.seed,
                                      history_length=int(getattr(
                                          cfg, "history_length", 2)))
        except Exception:  # noqa: BLE001
            env = None
        store = BaselineStore(cfg.out_root)
        ledger = {"baseline": 0, "candidate": 0}
        grew = False
        try:

            shared_acc = False
            base_shared = ""
            if pkg.get("shared") and glob:
                clone_empty = lib.eval_clone(shared_override="")
                clone_shared = lib.eval_clone(
                    shared_override=pkg["shared"]["content"])
                out = evaluate_shared_ratchet(
                    base_lib=clone_empty, cand_lib=clone_shared, items=glob,
                    cfg=cfg, router=self.router, epoch_dir=epoch_dir,
                    tag="v5cs_shared", store=None, env=env, ledger=ledger,
                    epoch=epoch)
                v = out["verdict"]
                shared_acc = bool(v.get("accept"))
                rec["v5_shared_verdict"] = {
                    k: v.get(k) for k in
                    ("accept", "base_total", "cand_total", "margin",
                     "stable_reg", "why")}


                if getattr(cfg, "v10_teacher_signal", False):
                    self.memory.record_decision(
                        accepted=shared_acc,
                        pkg={"shared": pkg.get("shared"), "routed": {},
                             "new": []},
                        gate_report={"whole": {"v5_shared_ratchet": v}},
                        epoch=epoch,
                        channel_paths=(getattr(self, "_candidate_paths", None)
                                       or {}),
                        reason_override=None if shared_acc else
                        f"shared cold ratchet: margin {v.get('margin')}")
                if shared_acc:
                    base_shared = pkg["shared"]["content"]

            cold_baseline: dict = {}
            K = max(1, int(getattr(cfg, "ratchet_trials_k", 3) or 3))
            new_list = pkg.get("new") or []
            accepted_news = []
            for i, nc in enumerate(new_list):
                fam = str(nc.get("family") or "")
                if not fam or fam not in measures:
                    continue
                m = measures[fam]
                anchor_ids = {str(it["id"]) for it in m["anchor"]}
                nc = dict(nc)
                nc["id"] = lib.next_id()
                base_clone = lib.eval_clone(shared_override=base_shared)
                cand_clone = lib.eval_clone(
                    shared_override=base_shared, add_routed=[nc])
                hits, n_f, rmin, hyg, nc, captured = \
                    self._v5_birth_routability(nc, cand_clone, m["all"])
                if hits < rmin or not hyg.get("ok"):
                    why = (f"routability {hits}/{n_f} < {rmin}"
                           if hits < rmin
                           else f"hygiene probe steals {hyg.get('stolen')}")
                    self._v5_birth_reject(fam, nc, why, epoch, rec)
                    continue

                captured_ids = None
                if getattr(cfg, "birth_scoring", "family_pool") \
                        == "routed_attributed":
                    floor = math.ceil(float(getattr(
                        cfg, "birth_capture_floor", 0.6)) * n_f)
                    if len(captured) < floor:
                        why = (f"routability insufficient: captured "
                               f"{len(captured)}/{n_f} < {floor} — the route "
                               f"card, not the content, lost (card lane)")
                        rec.setdefault("v5_rejected", []).append(
                            {"family": fam, "mode": "birth", "why": why})
                        self._v5_birth_reject(fam, nc, why, epoch, rec)
                        continue
                    captured_ids = captured
                cand_clone = lib.eval_clone(shared_override=base_shared,
                                            add_routed=[nc])
                old_trials = self._v5_measure_arm(
                    base_clone, m["all"], K, epoch_dir,
                    f"v5cs_birth{i:02d}_{fam}_base", env, store=store,
                    ledger=ledger, epoch=epoch)
                new_trials = self._v5_measure_arm(
                    cand_clone, m["all"], K, epoch_dir,
                    f"v5cs_birth{i:02d}_{fam}_cand", env, store=None,
                    ledger=ledger, epoch=epoch, use_store=False,
                    lkey="candidate")
                _v5_save_trials(epoch_dir, f"v5cs_birth{i:02d}_{fam}",
                                old_trials, new_trials)

                v_old, v_new = old_trials, new_trials
                v_anchor_ids = anchor_ids
                if captured_ids is not None:
                    from .gate import _restrict_trials
                    v_old = _restrict_trials(old_trials, captured_ids)
                    v_new = _restrict_trials(new_trials, captured_ids)
                    v_anchor_ids = anchor_ids & captured_ids
                v = _family_ratchet_verdict(
                    v_old, v_new, m["all"],
                    float(getattr(cfg, "rho_family", 1.0)),
                    anchor_ids=v_anchor_ids,
                    tau_floor=_v12_tau_floor(cfg),
                    **_ratchet_msf_kwargs(cfg))
                if captured_ids is not None:
                    v["captured"] = len(captured_ids)
                    v["capture_pool"] = n_f

                v, v_old, v_new = self._v9_gate_stats(
                    v=v, old_trials=v_old, new_trials=v_new, items=m["all"],
                    rho=float(getattr(cfg, "rho_family", 1.0)),
                    anchor_ids=v_anchor_ids, base_clone=base_clone,
                    cand_clone=cand_clone, epoch_dir=epoch_dir,
                    tag=f"v5cs_birth{i:02d}_{fam}", env=env, ledger=ledger,
                    store=store, epoch=epoch)

                self._v9_flip_details(v, epoch_dir,
                                      f"v5cs_birth{i:02d}_{fam}_cand",
                                      base_diags=diags)
                cold_baseline[fam] = self._v5_anchor_total(old_trials,
                                                           anchor_ids)





                if v.get("accept") and getattr(cfg, "v11_coverage_first",
                                               False):
                    if getattr(cfg, "v11_fresh_confirm", True):
                        _tau = float(getattr(cfg, "v6_ratchet_tau", 2.0)
                                     or 2.0)
                        _mg = float(v.get("margin_anchored",
                                          v.get("margin", 0.0)) or 0.0)
                        if _tau <= _mg < 2 * _tau:
                            if not self._v11_fresh_confirm(
                                    fam, v, base_clone, cand_clone, m,
                                    epoch_dir, None, ledger, epoch, K, rec):
                                v["accept"] = False
                                v["why"] = (f"fresh-task confirmation failed "
                                            f"(noise-band margin {_mg:g})")

                    if v.get("accept") and getattr(
                            cfg, "v13_evaltemp_confirm", False):
                        _ok07, _d07 = self._v13_evaltemp_confirm(
                            fam, base_clone, cand_clone,
                            list(m.get("anchor") or m["all"])[:8],
                            epoch_dir, env, epoch,
                            f"v13conf_cs_{i:02d}_{fam}")
                        v["evaltemp_confirm"] = _d07
                        if not _ok07:
                            v["accept"] = False
                            v["why"] = (
                                f"eval-temp confirm failed: cand "
                                f"{_d07.get('cand_total')} < base "
                                f"{_d07.get('base_total')} @"
                                f"{float(getattr(cfg, 'v13_evaltemp', 0.7)):g}")
                    if v.get("accept") and getattr(cfg, "v11_ood_veto", True) \
                            and getattr(cfg, "ood_probe", False) \
                            and getattr(self, "_ood_probe_pool", None):
                        from .gate import _ood_probe_check
                        try:
                            ood_res = _ood_probe_check(
                                base_clone, cand_clone, self._ood_probe_pool,
                                cfg, self.router, epoch_dir, epoch,
                                family=fam)
                        except Exception as e:  # noqa: BLE001 — fail-CLOSED
                            try:
                                ood_res = _ood_probe_check(
                                    base_clone, cand_clone,
                                    self._ood_probe_pool,
                                    cfg, self.router, epoch_dir, epoch,
                                    family=fam)
                            except Exception as e2:  # noqa: BLE001
                                ood_res = {"ood_ok": False,
                                           "error": f"{e} / retry: {e2}"}
                        rec.setdefault("v11_ood_probe", {})[fam] = ood_res
                        if not ood_res.get("ood_ok", True):
                            v["accept"] = False
                            v["why"] = (f"OOD probe regression: "
                                        f"{ood_res.get('regressed')} tasks "
                                        f"regressed (≥{cfg.ood_regression_threshold})")
                            print(f"  [epoch {epoch}][v5] {fam} cold birth "
                                  f"OOD REJECT: {ood_res.get('regressed')} "
                                  f"tasks regressed on probe", flush=True)


                rec.setdefault("v5_family_verdicts", {})[fam] = {
                    k: v.get(k) for k in
                    ("accept", "base_total", "cand_total", "margin",
                     "margin_anchored", "per_k_margins", "sign_positive",
                     "sequential_triggered", "captured",
                     "stable_fix", "stable_reg", "why", "v14_rescue",
                     "v15_rescue", "base_violations", "cand_violations",
                     "fixed_detail", "regressed_detail")}
                if v.get("accept"):
                    accepted_news.append((fam, nc, v, cand_clone,
                                          v_new, m["all"]))
                else:
                    self._v5_birth_reject(fam, nc, v.get("why", ""), epoch,
                                          rec, verdict=v)

            if shared_acc:
                from .library import Evidence
                ev = Evidence(epoch=epoch, source_task_ids=[],
                              lesson_texts=[],
                              gate_delta=float(
                                  (rec.get("v5_shared_verdict") or {}).get(
                                      "margin", 0.0) or 0.0),
                              operator="rewrite",
                              note="v5 cold-start shared ratchet")
                lib.set_shared(pkg["shared"]["content"], ev)
                grew = True
            for fam, nc, v, cand_clone, new_trials, measure_items in accepted_news:
                if self._v5_commit_apprentice(nc, fam, v, epoch, rec):
                    grew = True
                    store.record_trials(cand_clone, new_trials, epoch,
                                        tasks=measure_items)
                    self._v5_warm_router_cache(new_trials)


                    if getattr(cfg, "v10_teacher_signal", False):
                        self.memory.record_decision(
                            accepted=True,
                            pkg={"shared": None, "routed": {},
                                 "new": [dict(nc, family=fam)]},
                            gate_report={"whole": {"v5_ratchet": v}},
                            epoch=epoch,
                            channel_paths=(getattr(self, "_candidate_paths",
                                                   None) or {}))
            lib.meta["v5_cold_baseline"] = cold_baseline
            rec["accepted"] = grew
            rec["action"] = "accept" if grew else "reject"
            if getattr(cfg, "v12_measure_upgrade", False):
                rec["v12_effective_coverage"] = \
                    self._v12_effective_coverage()
            self.memory.save()
            lib.save()
            print(f"  [epoch {epoch}][v5 cold start] shared="
                  f"{'ACCEPT' if shared_acc else 'REJECT'} births="
                  f"{len(accepted_news)}/{len(new_list)} K={lib.K} "
                  f"rollouts={ledger}", flush=True)
        finally:
            if env is not None:
                from .rollout import close_env
                close_env(env)
