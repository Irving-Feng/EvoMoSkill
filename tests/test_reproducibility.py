"""Offline regressions for reproducible training and frozen evaluation."""
from __future__ import annotations

import concurrent.futures
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest

from evomoskill.baseline_store import BaselineStore, goal_key, runtime_signature
from evomoskill.config import EvoMoSkillConfig
from evomoskill.library import RoutedSkill, SkillLibrary
from evomoskill.router import Router
from evomoskill.trainer import (
    EvoMoSkillTrainer,
    _same_result_pool,
    _training_compatibility_signature,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"repro_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config(tmp_path: Path, **overrides) -> EvoMoSkillConfig:
    values = dict(skillopt_dir=str(ROOT), out_root=str(tmp_path / "run"),
                  num_epochs=1, p34_gate=False, apprentice_ratchet=True)
    values.update(overrides)
    return EvoMoSkillConfig(**values)


def _one_expert_library(path: Path) -> SkillLibrary:
    library = SkillLibrary(str(path), kmax=4)
    library.shared.content = "SHARED GUIDANCE"
    library.routed.append(RoutedSkill(
        id="r001", content="ZERO-HIT EXPERT", route_card="general",
        support_task_ids=[], routing_hits=0, ab_verified=False))
    library.save()
    return library


def _tree_hashes(path: Path) -> dict[str, str]:
    return {
        str(file.relative_to(path)): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in sorted(path.rglob("*")) if file.is_file()
    }


@pytest.mark.parametrize("invalid_id", ["missing", "r002"])
def test_llm_router_rejects_unknown_and_dormant_experts(
        tmp_path, monkeypatch, invalid_id):
    library = _one_expert_library(tmp_path / "lib")
    library.dormant.append(RoutedSkill(
        id="r002", content="RETIRED", route_card="retired", status="retired"))
    cfg = _config(tmp_path, router_mode="llm", router_cache=True,
                  transform_adjective_guard=False, vacuum_fallback=False)
    monkeypatch.setattr(
        "evomoskill.router.chat_optimizer",
        lambda **kwargs: (f'{{"routed_id": "{invalid_id}"}}', {}))
    entries = []
    routed_id = Router(cfg).route_top1(
        "unrelated goal", library, log_entry=entries)
    assert routed_id is None
    assert entries == [{
        "task_id": "", "goal": "unrelated goal", "gt_task_type": "",
        "routed_id": None, "source": "llm_error_fallback"}]
    assert library.router_cache == {}


def test_router_never_resurrects_dormant_expert_from_stale_cache(tmp_path):
    library = _one_expert_library(tmp_path / "lib")
    library.dormant.append(RoutedSkill(
        id="r002", content="RETIRED", route_card="retired", status="retired"))
    library.router_cache["unrelated goal"] = "r002"
    cfg = _config(tmp_path, router_cache=True, transform_adjective_guard=False,
                  vacuum_fallback=False)
    entries = []
    routed_id = Router(cfg).route_top1(
        "unrelated goal", library, log_entry=entries)
    assert routed_id is None
    assert entries[0]["source"] == "invalid_route"
    assert library.router_cache == {}


def test_failed_epoch_rolls_back_and_retries(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    trainer = EvoMoSkillTrainer(cfg, [], [])
    trainer.library.shared.content = "ORIGINAL"
    trainer.library.save()
    trainer.memory.rejected_candidates.append({"candidate": "ORIGINAL"})
    trainer.memory.save()
    original_store = BaselineStore(cfg.out_root)
    original_store.entries = {"original": {"epoch": 0}}
    original_store.save()

    def fail_epoch(epoch, epoch_dir, rec):
        trainer.library.shared.content = "PARTIAL"
        trainer.library.meta["partial"] = True
        trainer.library.save()
        trainer.memory.rejected_candidates.append({"candidate": "PARTIAL"})
        trainer.memory.save()
        partial_store = BaselineStore(cfg.out_root)
        partial_store.entries = {"partial": {"epoch": epoch}}
        partial_store.save()
        raise ValueError("injected failure")

    monkeypatch.setattr(trainer, "_run_epoch_v5", fail_epoch)
    with pytest.raises(RuntimeError, match="epoch 1 failed"):
        trainer.train()
    assert trainer.library.meta["epochs_completed"] == 0
    assert trainer.history[-1]["error"] == "injected failure"
    restored = SkillLibrary.load_or_init(cfg.out_root, 4)
    assert restored.shared.content == "ORIGINAL"
    assert "partial" not in restored.meta
    assert [item["candidate"] for item in trainer.memory.rejected_candidates] == [
        "ORIGINAL"]
    assert list(BaselineStore(cfg.out_root).entries) == ["original"]

    resumed = EvoMoSkillTrainer(cfg, [], [])
    seen = []

    def succeed(epoch, epoch_dir, rec):
        seen.append(epoch)
        rec["accepted"] = True

    monkeypatch.setattr(resumed, "_run_epoch_v5", succeed)
    summary = resumed.train()
    assert seen == [1]
    assert summary["epochs"] == 1
    assert resumed.library.meta["epochs_completed"] == 1


def test_resume_preserves_early_stop_streak(tmp_path):
    continuous_cfg = _config(tmp_path / "continuous", num_epochs=3,
                             early_stop_patience=2)
    continuous = EvoMoSkillTrainer(continuous_cfg, [], [])
    continuous_calls = []

    def no_accept(epoch, epoch_dir, rec):
        continuous_calls.append(epoch)
        rec["accepted"] = False

    continuous._run_epoch_v5 = no_accept
    continuous.train()
    assert continuous_calls == [1, 2]

    cfg1 = _config(tmp_path / "resumed", num_epochs=1, early_stop_patience=2)
    first = EvoMoSkillTrainer(cfg1, [], [])
    first_calls = []

    def first_no_accept(epoch, epoch_dir, rec):
        first_calls.append(epoch)
        rec["accepted"] = False

    first._run_epoch_v5 = first_no_accept
    first.train()

    cfg2 = _config(tmp_path / "resumed", num_epochs=3, early_stop_patience=2)
    resumed = EvoMoSkillTrainer(cfg2, [], [])
    resumed_calls = []

    def resumed_no_accept(epoch, epoch_dir, rec):
        resumed_calls.append(epoch)
        rec["accepted"] = False

    resumed._run_epoch_v5 = resumed_no_accept
    resumed.train()
    assert first_calls == [1]
    assert resumed_calls == [2]
    assert resumed._no_progress == 2


def test_resume_rejects_incompatible_library_capacity(tmp_path):
    empty_cfg = _config(tmp_path, num_epochs=0)
    EvoMoSkillTrainer(empty_cfg, [], []).train()
    real_items = [{"id": f"task-{i}"} for i in range(16)]
    with pytest.raises(ValueError, match="incompatible resume"):
        EvoMoSkillTrainer(empty_cfg, real_items, [])

    original = _config(tmp_path / "original", num_epochs=0)
    EvoMoSkillTrainer(original, real_items, []).train()
    changed_birth = _config(tmp_path / "original", num_epochs=0, m_birth=5)
    with pytest.raises(ValueError, match="incompatible resume"):
        EvoMoSkillTrainer(changed_birth, real_items, [])
    unchanged = EvoMoSkillTrainer(original, real_items, [])
    assert unchanged.library.kmax == 2


def test_resume_restores_calibration_and_effective_decoding(tmp_path, monkeypatch):
    cfg = _config(tmp_path, num_epochs=0, p34_gate=True, gate_calibrate=True,
                  calib_adaptive_ratchet_tau=True)
    Path(cfg.out_root).mkdir(parents=True)
    monkeypatch.setenv("QWEN_CHAT_OMIT_TEMPERATURE_FOR", "model-without-temperature")
    report = {"gate_trials_k": 4, "gate_temperature": 0.05,
              "tau_family": 0.11, "rho_family": 0.12,
              "tau_global": 0.21, "rho_global": 0.22,
              "training_signature": _training_compatibility_signature(cfg, [], [])}
    (Path(cfg.out_root) / "calibration.json").write_text(json.dumps(report))
    trainer = EvoMoSkillTrainer(cfg, [], [])
    trainer.train()
    assert cfg.gate_trials_k == 4
    assert cfg.gate_temperature == 0.05
    assert cfg.tau_global == 0.21
    assert cfg.ratchet_tau_override == 2.0
    effective = json.loads((Path(cfg.out_root) / "config.json").read_text())
    assert effective["gate_trials_k"] == 4
    assert effective["decoding"]["omit_temperature_for"] == "model-without-temperature"
    assert effective["target_api_key"] in (None, "", "***REDACTED***")


def test_atomic_library_commit_and_empty_precedents(tmp_path, monkeypatch):
    library = _one_expert_library(tmp_path / "lib")
    library.precedents = {"family": [{"text": "old"}]}
    library.assignments = [{"task_id": "old", "epoch": 0}]
    library.save()
    library.shared.content = "NEW"
    library.precedents = {}
    library.assignments = [{"task_id": "new", "epoch": 1}]
    real_replace = os.replace

    def fail_index(src, dst):
        if str(dst).endswith("library.json"):
            raise OSError("injected commit failure")
        return real_replace(src, dst)

    monkeypatch.setattr("evomoskill.library.os.replace", fail_index)
    with pytest.raises(OSError, match="injected commit failure"):
        library.save()
    monkeypatch.undo()
    restored = SkillLibrary.load_or_init(str(tmp_path / "lib"), 4)
    assert restored.shared.content == "SHARED GUIDANCE"
    assert restored.assignments[0]["task_id"] == "old"
    assert restored.precedents["family"][0]["text"] == "old"
    restored.precedents = {}
    restored.save()
    assert SkillLibrary.load_or_init(str(tmp_path / "lib"), 4).precedents == {}
    (tmp_path / "lib" / "library.json").unlink()
    with pytest.raises(FileNotFoundError, match="index is missing"):
        SkillLibrary.load_or_init(str(tmp_path / "lib"), 4)


def test_router_deduplicates_concurrent_decisions(tmp_path, monkeypatch):
    cfg = _config(tmp_path, router_cache=True, transform_adjective_guard=False,
                  vacuum_fallback=False)
    library = _one_expert_library(tmp_path / "lib")
    router = Router(cfg)
    calls = []

    def slow_route(goal, lib, config):
        calls.append(goal)
        time.sleep(0.05)
        return "r001", "fake"

    monkeypatch.setattr(router, "_route", slow_route)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(
            lambda tid: router.route_top1("same goal", library, task_id=tid),
            ["b", "a"]))
    assert results == ["r001", "r001"]
    assert calls == ["same goal"]
    assert library.by_id("r001").routing_hits == 2
    assert library.by_id("r001").support_task_ids == ["a", "b"]
    assert [a["task_id"] for a in library.assignments] == ["a", "b"]

    calls.clear()
    none_calls = []

    def no_route(*args):
        none_calls.append(args[0])
        return None, "none"

    monkeypatch.setattr(router, "_route", no_route)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        none_results = list(pool.map(
            lambda _: router.route_top1("abstain", library), range(2)))
    assert none_results == [None, None]
    assert none_calls == ["abstain"]
    assert library.router_cache["abstain"] == "none"


def test_baseline_cache_binds_payload_and_runtime(tmp_path):
    cfg = _config(tmp_path)
    library = _one_expert_library(tmp_path / "lib")
    signature = runtime_signature(cfg)
    library.runtime_signature = signature
    task = {"id": "q1", "task_description": "question one",
            "question": "question one", "context": "context one",
            "answers": ["answer"], "gamefile": "q1", "task_type": "qa"}
    library.cache_route(goal_key(task["task_description"], "q1"), "r001")
    store = BaselineStore(cfg.out_root)
    result = dict(task, hard=1, soft=1.0, routed_id="r001")
    assert store.record_run(library, [result], epoch=0) == 1
    valid, missing = store.valid_for(library, [task])
    assert list(valid) == ["q1"] and not missing
    assert store.anchored_medians(library, [task])["q1"] == 1.0

    changed = dict(task, context="different context")
    valid, missing = store.valid_for(library, [changed])
    assert not valid and missing == [changed]
    store.record_run(library, [dict(changed, hard=1, soft=1.0,
                                      routed_id="r001")], epoch=1)
    assert len(store.entries["q1"]["readings"]) == 1
    other_cfg = _config(tmp_path, target_model="different-model")
    library.runtime_signature = runtime_signature(other_cfg)
    valid, missing = store.valid_for(library, [task])
    assert not valid and missing == [task]


def test_baseline_multitrial_cache_requires_consistent_task_payloads(tmp_path):
    cfg = _config(tmp_path)
    library = _one_expert_library(tmp_path / "lib")
    library.runtime_signature = runtime_signature(cfg)
    task = {"id": "q1", "task_description": "question one",
            "question": "question one", "context": "context one",
            "answers": ["answer"], "gamefile": "q1", "task_type": "qa"}
    library.cache_route(goal_key(task["task_description"], "q1"), "r001")
    trials = [[dict(task, hard=hard, soft=float(hard), routed_id="r001")]
              for hard in (0, 1)]
    store = BaselineStore(cfg.out_root)
    assert store.record_trials(library, trials, epoch=0) == 1
    valid, missing = store.valid_for_trials(library, [task], k=2)
    assert [r["hard"] for r in valid["q1"]] == [0, 1]
    assert not missing
    assert store.anchored_medians(library, [task])["q1"] == 0.5

    changed_trials = [trials[0],
                      [dict(task, context="different context", hard=1,
                            soft=1.0, routed_id="r001")]]
    changed_store = BaselineStore(str(tmp_path / "changed"))
    assert changed_store.record_trials(library, changed_trials, epoch=0) == 0
    valid, missing = changed_store.valid_for_trials(library, [task], k=2)
    assert not valid and missing == [task]


def test_baseline_cache_binds_original_task_and_actual_rollout_goal(tmp_path):
    cfg = _config(tmp_path)
    cases = [
        ({"id": "sw-1", "task": "boil", "variation": 1, "gamefile": "sw-1"},
         {"task_description": "boil water", "task_type": "boil"}),
        ({"id": "qa-1", "question": "q", "context": "c", "answers": ["a"]},
         {"task_description": "q", "task_type": "qa", "gamefile": "qa-1"}),
        ({"id": "sb-1", "instruction": "edit", "answer_sheet": "Sheet1",
          "answer_position": "J2:J4", "spreadsheet_path": "missing/sb-1"},
         {"task_description": "edit", "answer_position": "Sheet1!J2:J4",
          "task_type": "cell_level"}),
    ]
    for index, (task, normalized) in enumerate(cases):
        library = _one_expert_library(tmp_path / f"lib-{index}")
        library.runtime_signature = runtime_signature(cfg)
        result = dict(task, **normalized, hard=1, soft=1.0, routed_id="r001")
        library.cache_route(goal_key(result["task_description"], task["id"]),
                            "r001")
        store = BaselineStore(str(tmp_path / f"store-{index}"))
        assert store.record_run(library, [result], epoch=0, tasks=[task]) == 1
        valid, missing = store.valid_for(library, [task])
        assert list(valid) == [task["id"]] and not missing
        assert store.anchored_medians(library, [task])[task["id"]] == 1.0


def test_partial_baseline_refresh_does_not_duplicate_cached_readings(tmp_path):
    cfg = _config(tmp_path)
    library = _one_expert_library(tmp_path / "lib")
    library.runtime_signature = runtime_signature(cfg)
    tasks = [{"id": f"q{i}", "task_description": f"q{i}", "context": "old",
              "gamefile": f"q{i}"} for i in range(2)]
    for task in tasks:
        library.cache_route(goal_key(task["task_description"], task["id"]), "r001")
    trials = [[dict(task, hard=1, soft=1.0, routed_id="r001")
               for task in tasks] for _ in range(2)]
    store = BaselineStore(cfg.out_root)
    assert store.record_trials(library, trials, epoch=0, tasks=tasks) == 2
    changed = dict(tasks[1], context="new")
    valid, missing = store.valid_for_trials(library, [tasks[0], changed], k=2)
    assert list(valid) == ["q0"] and missing == [changed]
    fresh = [[dict(changed, hard=0, soft=0.0, routed_id="r001")]
             for _ in range(2)]
    combined = [[valid["q0"][0]] + fresh[k] for k in range(2)]
    assert store.record_trials(library, combined, epoch=1, tasks=missing) == 1
    assert len(store.entries["q0"]["readings"]) == 1
    assert len(store.entries["q1"]["readings"]) == 1
    # Re-persisting the exact same committed measurement is also idempotent.
    store.record_trials(library, fresh, epoch=1, tasks=missing)
    assert len(store.entries["q1"]["readings"]) == 1


def test_spreadsheet_baseline_binds_workbook_contents(tmp_path):
    cfg = _config(tmp_path)
    workbook_root = tmp_path / "workbooks"
    task_dir = workbook_root / "spreadsheet" / "q1"
    task_dir.mkdir(parents=True)
    workbook = task_dir / "input.xlsx"
    workbook.write_bytes(b"original workbook")
    library = _one_expert_library(tmp_path / "lib")
    library.runtime_signature = runtime_signature(cfg)
    library.sb_data_root = str(workbook_root)
    task = {"id": "q1", "task_description": "edit", "gamefile": "q1",
            "spreadsheet_path": "spreadsheet/q1", "answer_position": "A1"}
    library.cache_route(goal_key(task["task_description"], "q1"), "r001")
    store = BaselineStore(cfg.out_root)
    store.record_run(library, [dict(task, hard=1, soft=1.0, routed_id="r001")],
                     epoch=0, tasks=[task])
    assert not store.valid_for(library, [task])[1]
    workbook.write_bytes(b"changed workbook")
    assert store.valid_for(library, [task])[1] == [task]


def test_router_cache_invalidates_after_expert_changes_and_releases_locks(
        tmp_path, monkeypatch):
    cfg = _config(tmp_path, router_cache=True, transform_adjective_guard=False,
                  vacuum_fallback=False)
    library = SkillLibrary(str(tmp_path / "lib"), kmax=4)
    router = Router(cfg)
    monkeypatch.setattr(router, "_route", lambda *args: (None, "none"))
    assert router.route_top1("new goal", library) is None
    assert library.router_cache["new goal"] == "none"
    library.add_routed(RoutedSkill(
        id="r001", content="expert", route_card="new goal",
        signature_keywords=["new", "goal"]))
    assert library.router_cache == {}
    monkeypatch.setattr(router, "_route", lambda *args: ("r001", "fake"))
    assert router.route_top1("new goal", library) == "r001"
    library.replace_routed_content(
        "r001", "new body", "different card", ["other"],
        __import__("evomoskill.library", fromlist=["Evidence"]).Evidence(
            epoch=1, source_task_ids=[], lesson_texts=[]))
    assert library.router_cache == {}
    assert router.route_top1("new goal", library) == "r001"
    assert router._route_locks == {}


def test_resume_rejects_live_decoding_and_external_input_changes(
        tmp_path, monkeypatch):
    from evomoskill.data_integrity import load_items

    cfg = _config(tmp_path, num_epochs=0)
    train = [{"id": "train-1", "task_description": "train"}]
    val = [{"id": "val-1", "task_description": "val"}]
    original = _training_compatibility_signature(cfg, train, val)
    monkeypatch.setenv("QWEN_CHAT_OMIT_TEMPERATURE_FOR", "changed-model")
    assert _training_compatibility_signature(cfg, train, val) != original
    monkeypatch.delenv("QWEN_CHAT_OMIT_TEMPERATURE_FOR")
    external = tmp_path / "external.json"
    external.write_text('{"version": 1}')
    seeded = _config(tmp_path, sb_seed_manual=str(external))
    seeded_signature = _training_compatibility_signature(seeded, train, val)
    external.write_text('{"version": 2}')
    assert _training_compatibility_signature(seeded, train, val) != seeded_signature

    split = tmp_path / "split"
    for name, item in (("train", train[0]), ("val", val[0])):
        (split / name).mkdir(parents=True)
        (split / name / "items.json").write_text(json.dumps([item]))
    assert [item["id"] for item in load_items(str(split), "val")] == ["val-1"]


def test_resume_requires_calibration_after_completed_epochs(tmp_path):
    cfg = _config(tmp_path, num_epochs=0, p34_gate=True, gate_calibrate=True)
    train = [{"id": "train-1"}]
    val = [{"id": "val-1"}]
    trainer = EvoMoSkillTrainer(cfg, train, val)
    trainer.library.meta["epochs_completed"] = 1
    trainer.library.save()
    trainer._save_effective_config()
    with pytest.raises(ValueError, match="calibration.json is missing"):
        EvoMoSkillTrainer(cfg, train, val)


def test_resume_restores_last_family_regressions(tmp_path):
    cfg = _config(tmp_path, num_epochs=1)
    trainer = EvoMoSkillTrainer(cfg, [], [])

    def complete(epoch, epoch_dir, rec):
        rec["accepted"] = True
        rec["gate"] = {"whole": {"case_level": True, "family_fr": {
            "family-a": {"fix": 0, "regress": 2},
            "family-b": {"fix": 1, "regress": 1},
        }}}

    trainer._run_epoch_v5 = complete
    trainer.train()
    resumed = EvoMoSkillTrainer(cfg, [], [])
    assert resumed._last_regressed_families == {"family-a"}
    assert resumed._last_gate_had_case_level is True


def test_episode_aliases_and_searchqa_generation_are_fail_closed(tmp_path):
    from evomoskill.data_integrity import assert_disjoint_splits, items_sha256, load_items

    with pytest.raises(ValueError, match="episode overlap"):
        assert_disjoint_splits((
            ("train", [{"id": "episode-7"}]),
            ("validation", [{"gamefile": "./episode-7"}]),
        ))
    # Absolute and relative aliases of one path are the same episode.
    gamefile = tmp_path / "games" / "episode-7"
    with pytest.raises(ValueError, match="episode overlap"):
        assert_disjoint_splits((
            ("train", [{"gamefile": str(gamefile)}]),
            ("ood_holdout", [{"gamefile": os.path.relpath(gamefile)}]),
        ))

    split = tmp_path / "verified"
    (split / "val").mkdir(parents=True)
    items = [{"id": "keep", "question": "q"},
             {"id": "excluded", "question": "x", "official_exclude": True}]
    (split / "val" / "items.json").write_text(json.dumps(items))
    (split / "split_manifest.json").write_text(json.dumps({
        "counts": {"val": 2}, "split_sha256": {"val": items_sha256(items)}}))
    assert [item["id"] for item in load_items(str(split), "val")] == ["keep"]
    items[0]["question"] = "tampered"
    (split / "val" / "items.json").write_text(json.dumps(items))
    with pytest.raises(ValueError, match="do not match"):
        load_items(str(split), "val")


def test_optimizer_parallel_results_keep_input_order(tmp_path, monkeypatch):
    from evomoskill import aggregator, analyzer, assignment

    cfg = _config(tmp_path, analyst_workers=3)
    library = _one_expert_library(tmp_path / "lib")
    lessons = [{"lesson": f"lesson-{i}", "source_task_id": f"task-{i}",
                "source_task_type": "family", "confidence": 1.0}
               for i in range(3)]

    def delayed_assign(args):
        lesson = args[0]
        time.sleep(0.03 * (2 - int(lesson["source_task_id"][-1])))
        return dict(lesson, assignment="new")

    monkeypatch.setattr(assignment, "_assign_one", delayed_assign)
    assigned = assignment.assign_lessons(lessons, library, cfg)
    assert [r["source_task_id"] for r in assigned["new"]] == [
        "task-0", "task-1", "task-2"]

    def delayed_analyze(args):
        result = args[0]
        time.sleep(0.03 * (2 - int(result["id"][-1])))
        return {"task_id": result["id"],
                "lessons": [{"lesson": result["id"]}]}

    monkeypatch.setattr(analyzer, "analyze_task", delayed_analyze)
    results = [{"id": f"task-{i}", "hard": 0} for i in range(3)]
    analyzed = analyzer.analyze_batch(results, library, cfg, pred_dir="")
    assert [r["task_id"] for r in analyzed] == ["task-0", "task-1", "task-2"]

    def delayed_aggregate(job):
        time.sleep(0.02 if job[0] == "shared" else 0)
        return {"kind": job[0], "id": job[1], "source_lessons": job[2]}

    monkeypatch.setattr(aggregator, "_aggregate_one", delayed_aggregate)
    packaged = aggregator.aggregate_cold_start(assigned, library, cfg)
    assert [l["source_task_id"] for l in packaged["shared"]["source_lessons"]] == [
        "task-0", "task-1", "task-2"]
    assert packaged["new"][0]["source_lessons"][0]["source_task_id"] == "task-0"


def test_safe_task_ids_fail_before_model_calls():
    from evomoskill.rollout import run_searchqa_batch_with_chatfn

    called = []
    with pytest.raises(ValueError, match="safe prediction path"):
        run_searchqa_batch_with_chatfn(
            [{"id": "safe", "question": "q", "context": "c", "answers": []}],
            result_ids=["../escape"], out_root="",
            chat_fn=lambda **kwargs: called.append(kwargs))
    assert not called


def test_spreadsheetbench_score_reuse_requires_exact_pool():
    items = [{"id": "1"}, {"id": "2"}]
    assert _same_result_pool([{"id": "2"}, {"id": "1"}], items)
    assert not _same_result_pool([{"id": "1"}, {"id": "1"}], items)
    assert not _same_result_pool([{"id": "1"}, {"id": "3"}], items)
    assert not _same_result_pool([{"id": "1"}], items)


def test_searchqa_manifest_isolation_and_content_hashes(tmp_path):
    materializer = _load_script("materialize_searchqa")
    manifest = tmp_path / "manifest"
    for split, item_id in (("train", "a"), ("val", "b"), ("test", "c")):
        (manifest / split).mkdir(parents=True)
        (manifest / split / "items.json").write_text(json.dumps([{"id": item_id}]))
    rows = [{"key": key, "question": f"q-{key}", "context": f"c-{key}",
             "answers": [key]} for key in ("a", "b", "c")]
    counts = materializer.materialize_searchqa_splits(
        manifest, tmp_path / "out", {"train": rows}, dataset_name="test",
        source_revision="a" * 40, source_files={"train/shard": "hash"})
    assert counts == {"train": 1, "val": 1, "test": 1}
    metadata = json.loads((tmp_path / "out" / "split_manifest.json").read_text())
    assert metadata["source_revision"] == "a" * 40
    assert metadata["source_files_sha256"] == {"train/shard": "hash"}
    assert len(set(metadata["split_sha256"].values())) == 3

    (manifest / "val" / "items.json").write_text(json.dumps([{"id": "a"}]))
    with pytest.raises(ValueError, match="split overlap"):
        materializer.load_manifest_ids(manifest)
    (manifest / "val" / "items.json").write_text(json.dumps([{"id": "b"}, {"id": "b"}]))
    with pytest.raises(ValueError, match="duplicate IDs"):
        materializer.load_manifest_ids(manifest)


def test_frozen_multitrial_evaluation_restores_run_config(tmp_path, monkeypatch):
    evaluation = _load_script("eval_evomoskill")
    from evomoskill import rollout

    lib_dir = tmp_path / "lib"
    _one_expert_library(lib_dir)
    (lib_dir / "config.json").write_text(json.dumps({
        "history_length": 8, "max_steps": 17, "target_max_tokens": 333,
        "target_timeout": 123, "enable_thinking": False,
        "target_model": "offline-target", "optimizer_model": "offline-router",
        "router_cache": True, "decoding": {"target": {"temperature": 0.0}},
    }))
    split = tmp_path / "split"
    (split / "test").mkdir(parents=True)
    (split / "test" / "items.json").write_text(json.dumps([
        {"id": "task-1", "task_type": "pick_and_place",
         "task_description": "put the mug in the cabinet", "gamefile": "game-1"}]))
    before = _tree_hashes(lib_dir)
    route_calls = []
    rollout_calls = []
    history_values = []

    def fake_route(self, goal, library, cfg=None, *, log_entry=None,
                   task_type="", task_id=""):
        route_calls.append((id(self), id(library)))
        entry = {"task_id": task_id, "goal": goal, "gt_task_type": task_type,
                 "routed_id": "r001", "source": "fake"}
        log_entry.append(entry)
        if self._jsonl_path:
            with open(self._jsonl_path, "a", encoding="utf-8") as file:
                file.write(json.dumps(entry) + "\n")
        return "r001"

    class FakeEnv:
        pass

    def fake_build(items, count, seed, history_length):
        history_values.append(history_length)
        return FakeEnv()

    def fake_rollout(env, *, skill_fn, inject_skill, max_steps,
                     max_completion_tokens, result_ids, **kwargs):
        content = skill_fn({"task_description": "put the mug in the cabinet",
                            "task_type": "pick_and_place", "gamefile": "game-1"}) \
            if inject_skill else ""
        if inject_skill:
            assert "ZERO-HIT EXPERT" in content
        rollout_calls.append((max_steps, max_completion_tokens, content))
        return [{"id": "task-1", "task_type": "pick_and_place", "hard": 1,
                 "soft": 1.0, "task_description": "put the mug in the cabinet",
                 "gamefile": "game-1", "answers": []}]

    monkeypatch.setattr(Router, "route_top1", fake_route)
    monkeypatch.setattr(rollout, "build_env_for_items", fake_build)
    monkeypatch.setattr(rollout, "run_alfworld_batch_with_chatfn", fake_rollout)
    monkeypatch.setattr(rollout, "close_env", lambda env: None)
    monkeypatch.delenv("EVOMOSKILL_EVAL_SAVE_SWEEP", raising=False)
    monkeypatch.setenv("EVOMOSKILL_EVAL_PERTASK", "1")
    out_root = tmp_path / "eval"
    predictions = tmp_path / "predictions.jsonl"
    monkeypatch.setattr(sys, "argv", [
        "eval", "--lib_dir", str(lib_dir), "--out_root", str(out_root),
        "--unseen_split", str(split), "--eval_trials", "2",
        "--conditions", "evomoskill,no_skill", "--workers", "1",
        "--load_run_config", "--dump_predictions", str(predictions)])
    assert evaluation.main() == 0
    assert _tree_hashes(lib_dir) == before
    assert len(set(route_calls)) == 2
    assert history_values == [8, 8, 8, 8]
    assert [(steps, tokens) for steps, tokens, _ in rollout_calls] == [
        (17, 333), (17, 333), (17, 333), (17, 333)]
    for trial in (0, 1):
        log = out_root / f"eval_unseen_routing_t{trial}.jsonl"
        assert len(log.read_text().splitlines()) == 1
    summary = json.loads((out_root / "eval_summary_trials.json").read_text())
    assert summary["unseen"]["evomoskill"]["routing_calls"] == 2
    for condition in ("evomoskill", "no_skill"):
        path = predictions.with_name(f"predictions_unseen_{condition}.jsonl")
        records = [json.loads(line) for line in path.read_text().splitlines()]
        assert [record["trial"] for record in records] == [0, 1]
        assert {record["condition"] for record in records} == {condition}
    routed_records = [json.loads(line) for line in (
        out_root / "eval_unseen_evomoskill_pertask.jsonl").read_text().splitlines()]
    assert [record["routed_id"] for record in routed_records] == ["r001", "r001"]
    no_skill_records = [json.loads(line) for line in (
        out_root / "eval_unseen_no_skill_pertask.jsonl").read_text().splitlines()]
    assert [record["routed_id"] for record in no_skill_records] == [None, None]


def test_evaluation_rejects_output_inside_input_library(tmp_path, monkeypatch):
    evaluation = _load_script("eval_evomoskill")
    lib_dir = _one_expert_library(tmp_path / "lib").out_root
    split = tmp_path / "split"
    (split / "test").mkdir(parents=True)
    (split / "test" / "items.json").write_text("[]")
    before = _tree_hashes(Path(lib_dir))
    monkeypatch.setattr(sys, "argv", [
        "eval", "--lib_dir", lib_dir, "--unseen_split", str(split),
        "--out_root", str(tmp_path / "eval"),
        "--dump_predictions", str(Path(lib_dir) / "library.json")])
    assert evaluation.main() == 2
    assert _tree_hashes(Path(lib_dir)) == before


def test_official_exclusions_and_packaged_spreadsheet_population():
    evaluation = _load_script("eval_evomoskill")
    items = json.loads((ROOT / "data/manifests/spreadsheetbench/test/items.json").read_text())
    assert len(items) == 280
    assert sum(bool(item.get("official_exclude")) for item in items) == 1
    evaluation._BENCH = "spreadsheetbench"
    eligible = evaluation._load_items(str(ROOT / "data/manifests/spreadsheetbench"))
    assert len(eligible) == 279
    assert all(not item.get("official_exclude") for item in eligible)


def test_legacy_ood_probe_source_fails_before_reading_test(tmp_path, monkeypatch):
    split = tmp_path / "split"
    (split / "test").mkdir(parents=True)
    (split / "test" / "items.json").write_text(json.dumps([{"id": "final-test"}]))
    opened = []
    real_open = open

    def guarded_open(path, *args, **kwargs):
        opened.append(str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", guarded_open)
    cfg = _config(tmp_path, split_dir=str(split), ood_probe=True,
                  ood_probe_source="legacy_test")
    with pytest.raises(ValueError, match="final test split"):
        EvoMoSkillTrainer(cfg, [], [])
    assert not any(str(split / "test" / "items.json") == path for path in opened)


def test_baseline_cache_binds_task_type_environment_and_precedents(tmp_path):
    cfg = _config(tmp_path)
    library = _one_expert_library(tmp_path / "lib")
    library.runtime_signature = runtime_signature(cfg)
    library.precedents = {"qa": [{"question": "original", "answer": "a"}]}
    library.meta["qa_output_contract"] = {"slot_first": True, "checklist": False}
    task = {"id": "q1", "task_description": "question one",
            "question": "question one", "context": "context one",
            "answers": ["answer"], "gamefile": "q1", "task_type": "qa"}
    library.cache_route(goal_key(task["task_description"], "q1"), "r001")
    store = BaselineStore(cfg.out_root)
    assert store.record_run(library, [dict(task, hard=1, soft=1.0,
                                          routed_id="r001")], epoch=0) == 1
    assert not store.valid_for(library, [task])[1]

    changed_type = dict(task, task_type="other")
    assert store.valid_for(library, [changed_type])[1] == [changed_type]
    library.precedents["qa"][0]["answer"] = "changed"
    assert store.valid_for(library, [task])[1] == [task]
    library.precedents["qa"][0]["answer"] = "a"
    library.meta["qa_output_contract"]["checklist"] = True
    assert store.valid_for(library, [task])[1] == [task]
    library.meta["qa_output_contract"]["checklist"] = False
    assert not store.valid_for(library, [task])[1]

    for overrides in (
            {"sw_step_limit": 77}, {"sw_max_valid_actions": 7},
            {"sb_data_root": str(tmp_path / "other-workbooks")},
            {"sb_use_eval_feedback": False}, {"detox_skill_text": False},
            {"qa_precedents": True}, {"qa_slot_first": True}):
        other = _config(tmp_path, **overrides)
        assert runtime_signature(other) != runtime_signature(cfg)


def test_searchqa_no_skill_never_receives_output_contract():
    from evomoskill.rollout import (
        run_searchqa_batch_with_chatfn,
        set_qa_output_contract,
    )

    set_qa_output_contract(slot_first=True, checklist=True)
    prompts = []

    def chat_fn(**kwargs):
        prompts.append(kwargs["system"])
        return "answer"

    item = {"id": "q1", "question": "q", "context": "c", "answers": ["answer"]}
    run_searchqa_batch_with_chatfn(
        [item], inject_skill=False, chat_fn=chat_fn, out_root="")
    run_searchqa_batch_with_chatfn(
        [item], inject_skill=True, skill_content="guide", chat_fn=chat_fn,
        out_root="", qa_contract={"slot_first": True, "checklist": True})
    assert "Output Procedure" not in prompts[0]
    assert "Final Self-Check" not in prompts[0]
    assert "Output Procedure" in prompts[1]
    assert "Final Self-Check" in prompts[1]
    set_qa_output_contract()


def test_resume_rejects_changed_model_seed_and_split_content(tmp_path):
    items = [{"id": "task-1", "task_description": "original"}]
    original = _config(tmp_path, num_epochs=0)
    EvoMoSkillTrainer(original, items, []).train()
    for overrides in ({"target_model": "changed"}, {"seed": 43}):
        changed = _config(tmp_path, num_epochs=0, **overrides)
        with pytest.raises(ValueError, match="incompatible resume"):
            EvoMoSkillTrainer(changed, items, [])
    changed_items = [{"id": "task-1", "task_description": "changed"}]
    with pytest.raises(ValueError, match="incompatible resume"):
        EvoMoSkillTrainer(original, changed_items, [])
    EvoMoSkillTrainer(original, items, []).train()


def test_resume_rejects_incompatible_calibration(tmp_path):
    cfg = _config(tmp_path, num_epochs=0, p34_gate=True, gate_calibrate=True)
    Path(cfg.out_root).mkdir(parents=True)
    (Path(cfg.out_root) / "calibration.json").write_text(json.dumps({
        "gate_trials_k": 4, "training_signature": "different-run"}))
    trainer = EvoMoSkillTrainer(cfg, [], [])
    with pytest.raises(ValueError, match="incompatible calibration"):
        trainer.train()


def test_interrupted_epoch_restores_all_persistent_optimizer_state(tmp_path):
    cfg = _config(tmp_path, num_epochs=0)
    trainer = EvoMoSkillTrainer(cfg, [], [])
    trainer.library.shared.content = "ORIGINAL"
    trainer.library.save()
    trainer.memory.rejected_candidates.append({"candidate": "ORIGINAL"})
    trainer.memory.save()
    store = BaselineStore(cfg.out_root)
    store.entries = {"original": {"epoch": 0}}
    store.save()
    trainer.train()
    trainer._begin_epoch(1)

    trainer.library.shared.content = "PARTIAL"
    trainer.library.meta["partial"] = True
    trainer.library.save()
    trainer.memory.rejected_candidates.append({"candidate": "PARTIAL"})
    trainer.memory.save()
    store.entries = {"partial": {"epoch": 1}}
    store.save()
    stale = Path(cfg.out_root) / "epochs" / "e01"
    stale.mkdir(parents=True)
    (stale / "stale.json").write_text("{}")

    recovered = EvoMoSkillTrainer(cfg, [], [])
    assert recovered.library.shared.content == "ORIGINAL"
    assert "partial" not in recovered.library.meta
    assert [item["candidate"] for item in recovered.memory.rejected_candidates] == [
        "ORIGINAL"]
    assert list(BaselineStore(cfg.out_root).entries) == ["original"]
    assert not stale.exists()
    assert not (Path(cfg.out_root) / ".epoch_transaction.json").exists()


def test_interrupted_first_epoch_recovers_without_live_library_index(tmp_path):
    cfg = _config(tmp_path, num_epochs=0)
    trainer = EvoMoSkillTrainer(cfg, [], [])
    trainer._begin_epoch(1)
    root = Path(cfg.out_root)
    (root / "shared.md").write_text("PARTIAL")
    (root / "routed").mkdir()
    (root / "routed" / "r001.md").write_text("PARTIAL EXPERT")
    (root / "memory.json").write_text(json.dumps({"rejected": ["partial"]}))
    (root / "slow_pending.json").write_text(json.dumps({"partial": True}))
    (root / "epochs" / "e01").mkdir(parents=True)
    (root / "epochs" / "e01" / "prediction.xlsx").write_bytes(b"stale")

    recovered = EvoMoSkillTrainer(cfg, [], [])
    assert recovered.library.shared.content == ""
    assert recovered.library.routed == []
    assert not (root / "library.json").exists()
    assert not (root / "shared.md").exists()
    assert not (root / "routed").exists()
    assert not (root / "memory.json").exists()
    assert not (root / "slow_pending.json").exists()
    assert not (root / "epochs" / "e01").exists()


def test_interrupted_epoch_restores_slow_pending_and_qa_guard(tmp_path):
    cfg = _config(tmp_path, num_epochs=0)
    trainer = EvoMoSkillTrainer(cfg, [], [])
    trainer.library.shared.content = "ORIGINAL"
    trainer.library.save()
    root = Path(cfg.out_root)
    (root / "slow_pending.json").write_text(json.dumps({"guidance": "original"}))
    (root / "ood_probe_retired.json").write_text(json.dumps(["old-probe"]))
    (root / "qa_guard_best").mkdir()
    (root / "qa_guard_best" / "state.json").write_text(json.dumps({"epoch": 0}))
    trainer.train()
    trainer._begin_epoch(1)

    (root / "slow_pending.json").unlink()
    (root / "ood_probe_retired.json").write_text(json.dumps(["partial-probe"]))
    (root / "qa_guard_best" / "state.json").write_text(json.dumps({"epoch": 1}))
    (root / "qa_guard_best" / "partial.json").write_text("{}")
    trainer.library.shared.content = "PARTIAL"
    trainer.library.save()

    recovered = EvoMoSkillTrainer(cfg, [], [])
    assert recovered.library.shared.content == "ORIGINAL"
    assert json.loads((root / "slow_pending.json").read_text()) == {
        "guidance": "original"}
    assert json.loads((root / "ood_probe_retired.json").read_text()) == ["old-probe"]
    assert json.loads((root / "qa_guard_best" / "state.json").read_text()) == {
        "epoch": 0}
    assert not (root / "qa_guard_best" / "partial.json").exists()


@pytest.mark.parametrize("relative", [
    "library.json", "memory.json", os.path.join("baseline", "store.json"),
    "slow_pending.json",
])
def test_recovery_rejects_missing_backups_without_touching_live_state(
        tmp_path, relative):
    cfg = _config(tmp_path, num_epochs=0)
    trainer = EvoMoSkillTrainer(cfg, [], [])
    trainer.library.shared.content = "ORIGINAL"
    trainer.library.save()
    trainer.memory.save()
    BaselineStore(cfg.out_root).save()
    (Path(cfg.out_root) / "slow_pending.json").write_text("{}")
    trainer._begin_epoch(1)
    backup = Path(trainer._transaction_root(1)) / "files" / relative
    backup.unlink()
    live = Path(cfg.out_root) / "library.json"
    live.write_text(json.dumps({"meta": {"epochs_completed": 0}, "partial": True}))
    before = live.read_bytes()

    with pytest.raises(ValueError, match="missing or corrupt epoch backup"):
        EvoMoSkillTrainer(cfg, [], [])
    assert live.read_bytes() == before
    assert Path(trainer._transaction_marker()).exists()


def test_recovery_rejects_tampered_backup_and_missing_manifest(tmp_path):
    cfg = _config(tmp_path, num_epochs=0)
    trainer = EvoMoSkillTrainer(cfg, [], [])
    trainer.library.shared.content = "ORIGINAL"
    trainer.library.save()
    trainer._begin_epoch(1)
    backup = Path(trainer._transaction_root(1)) / "files" / "library.json"
    backup.write_text("{}")
    with pytest.raises(ValueError, match="missing or corrupt epoch backup"):
        EvoMoSkillTrainer(cfg, [], [])

    # Recreate a valid transaction, then remove its integrity manifest.
    (Path(cfg.out_root) / ".epoch_transaction.json").unlink()
    trainer._begin_epoch(1)
    (Path(trainer._transaction_root(1)) / "manifest.json").unlink()
    with pytest.raises(ValueError, match="missing or unreadable epoch manifest"):
        EvoMoSkillTrainer(cfg, [], [])


@pytest.mark.parametrize("marker", [
    None, [], "epoch", {"version": 1, "epoch": True},
    {"version": 1, "epoch": 0}, {"version": 1, "epoch": -1},
    {"version": 1, "epoch": "1"},
])
def test_recovery_rejects_invalid_markers(tmp_path, marker):
    root = tmp_path / "run"
    root.mkdir()
    (root / ".epoch_transaction.json").write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="epoch transaction marker"):
        EvoMoSkillTrainer(_config(tmp_path, num_epochs=0), [], [])


def test_committed_transaction_cleanup_preserves_committed_library(tmp_path):
    cfg = _config(tmp_path, num_epochs=0)
    trainer = EvoMoSkillTrainer(cfg, [], [])
    trainer.library.meta["epochs_completed"] = 1
    trainer.library.shared.content = "COMMITTED"
    trainer.library.save()
    trainer.train()
    trainer._begin_epoch(1)
    trainer.library.shared.content = "COMMITTED UPDATE"
    trainer.library.save()

    recovered = EvoMoSkillTrainer(cfg, [], [])
    assert recovered.library.shared.content == "COMMITTED UPDATE"
    assert recovered.library.meta["epochs_completed"] == 1
    assert not Path(trainer._transaction_marker()).exists()
    assert not Path(trainer._transaction_root(1)).exists()


def test_cleanup_interruption_after_marker_removal_needs_no_rollback(
        tmp_path, monkeypatch):
    cfg = _config(tmp_path, num_epochs=0)
    trainer = EvoMoSkillTrainer(cfg, [], [])
    trainer.library.shared.content = "ORIGINAL"
    trainer.library.save()
    trainer.train()
    trainer._begin_epoch(1)
    trainer.library.shared.content = "PARTIAL"
    trainer.library.save()
    trainer._restore_epoch_state(1)

    real_rmtree = shutil.rmtree

    def fail_backup_cleanup(path, *args, **kwargs):
        if str(path) == trainer._transaction_root(1):
            raise OSError("injected cleanup interruption")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", fail_backup_cleanup)
    with pytest.raises(OSError, match="cleanup interruption"):
        trainer._finish_epoch(1)
    assert not Path(trainer._transaction_marker()).exists()
    monkeypatch.undo()
    recovered = EvoMoSkillTrainer(cfg, [], [])
    assert recovered.library.shared.content == "ORIGINAL"

    cfg = _config(tmp_path / "run", num_epochs=1, early_stop_patience=2)
    trainer = EvoMoSkillTrainer(cfg, [], [])
    trainer._run_epoch_v5 = lambda epoch, epoch_dir, rec: rec.update(accepted=False)

    def crash_history_mirror():
        raise OSError("injected post-commit history failure")

    monkeypatch.setattr(trainer, "_save_history", crash_history_mirror)
    with pytest.raises(OSError, match="post-commit"):
        trainer.train()
    assert trainer.library.meta["epochs_completed"] == 1
    assert len(trainer.library.meta["committed_history"]) == 1

    resumed_cfg = _config(tmp_path / "run", num_epochs=3, early_stop_patience=2)
    resumed = EvoMoSkillTrainer(resumed_cfg, [], [])
    assert resumed._no_progress == 1
    calls = []

    def no_accept(epoch, epoch_dir, rec):
        calls.append(epoch)
        rec["accepted"] = False

    resumed._run_epoch_v5 = no_accept
    summary = resumed.train()
    assert calls == [2]
    assert summary["epochs"] == 2
    assert [rec["epoch"] for rec in resumed.history if not rec.get("error")] == [1, 2]


def test_train_validation_overlap_checks_gamefile_and_task_variation():
    training = _load_script("train_evomoskill")
    with pytest.raises(ValueError, match="episode overlap"):
        training._assert_disjoint_train_val(
            [{"id": "train-1", "gamefile": "/same/episode"}],
            [{"id": "val-1", "gamefile": "/same/episode"}])
    with pytest.raises(ValueError, match="episode overlap"):
        training._assert_disjoint_train_val(
            [{"id": "train-1", "task": "task", "variation": 1}],
            [{"id": "val-1", "task": "task", "variation": 1}])
    training._assert_disjoint_train_val(
        [{"id": "train-1", "gamefile": "/train/episode"}],
        [{"id": "val-1", "gamefile": "/val/episode"}])


def test_scienceworld_evaluation_restores_environment_limits(tmp_path, monkeypatch):
    evaluation = _load_script("eval_evomoskill")
    from evomoskill import rollout

    lib_dir = tmp_path / "lib"
    _one_expert_library(lib_dir)
    (lib_dir / "config.json").write_text(json.dumps({
        "target_model": "offline-target", "optimizer_model": "offline-router",
        "sw_step_limit": 73, "sw_max_valid_actions": 9,
        "detox_skill_text": False, "max_steps": 17,
    }))
    split = tmp_path / "split"
    (split / "test").mkdir(parents=True)
    (split / "test" / "items.json").write_text(json.dumps([
        {"id": "task-1", "task": "boil", "variation": 1,
         "task_type": "boil", "task_description": "boil water"}]))
    calls = []

    def fake_rollout(items, **kwargs):
        calls.append(kwargs)
        return [{"id": "task-1", "task_type": "boil", "hard": 1, "soft": 1.0}]

    monkeypatch.setattr(rollout, "run_scienceworld_batch_with_chatfn", fake_rollout)
    monkeypatch.setattr(sys, "argv", [
        "eval", "--lib_dir", str(lib_dir), "--out_root", str(tmp_path / "eval"),
        "--unseen_split", str(split), "--bench", "scienceworld",
        "--conditions", "no_skill", "--workers", "1", "--load_run_config"])
    assert evaluation.main() == 0
    assert calls[0]["step_limit"] == 73
    assert calls[0]["max_valid"] == 9
    assert calls[0]["max_steps"] == 17


def test_default_workbook_path_and_payload_field_set_invalidate_cache(tmp_path):
    workbook_root = tmp_path / "workbooks"
    task_dir = workbook_root / "spreadsheet" / "q1"
    task_dir.mkdir(parents=True)
    workbook = task_dir / "input.xlsx"
    workbook.write_bytes(b"original")
    library = _one_expert_library(tmp_path / "lib")
    library.runtime_signature = runtime_signature(_config(tmp_path))
    library.sb_data_root = str(workbook_root)
    task = {"id": "q1", "task_description": "edit", "gamefile": "q1",
            "answer_position": "A1"}
    library.cache_route(goal_key(task["task_description"], "q1"), "r001")
    store = BaselineStore(str(tmp_path / "store"))
    store.record_run(library, [dict(task, hard=1, soft=1.0, routed_id="r001")],
                     epoch=0, tasks=[task])
    assert not store.valid_for(library, [task])[1]
    workbook.write_bytes(b"changed")
    assert store.valid_for(library, [task])[1] == [task]
    workbook.write_bytes(b"original")
    entry = store.entries["q1"]
    entry["task_payload_fields"].remove("answer_position")
    assert store.valid_for(library, [task])[1] == [task]


def test_runtime_signature_binds_worker_layout_and_request_switches(monkeypatch):
    cfg = _config(Path("unused"), workers=2)
    baseline = runtime_signature(cfg)
    assert runtime_signature(_config(Path("unused"), workers=3)) != baseline
    monkeypatch.setenv("QWEN_CHAT_TOP_LEVEL_ENABLE_THINKING", "1")
    assert runtime_signature(cfg) != baseline


def test_frozen_router_does_not_mutate_knn_state(tmp_path):
    cfg = _config(tmp_path, router_mode="knn", router_cache=True,
                  transform_adjective_guard=False, vacuum_fallback=False)
    library = SkillLibrary(str(tmp_path / "lib"), kmax=2)
    library.add_routed(RoutedSkill(
        id="r001", content="expert", route_card="mug", family="pick_and_place"))
    library.record_assignment("train-1", "put mug", "pick_and_place", "r001",
                              epoch=0)
    before = json.dumps([library.assignments, library.router_cache,
                         [r.routing_hits for r in library.routed]], sort_keys=True)
    router = Router(cfg, read_only=True)
    assert router.route_top1("put mug", library, task_id="test-1") == "r001"
    after = json.dumps([library.assignments, library.router_cache,
                        [r.routing_hits for r in library.routed]], sort_keys=True)
    assert after == before


def test_result_ids_reject_duplicates_before_model_calls():
    from evomoskill.rollout import run_searchqa_batch_with_chatfn
    called = []
    with pytest.raises(ValueError, match="must be unique"):
        run_searchqa_batch_with_chatfn(
            [{"id": "a", "question": "q", "context": "c", "answers": []},
             {"id": "b", "question": "q", "context": "c", "answers": []}],
            result_ids=["same", "same"], out_root="",
            chat_fn=lambda **kwargs: called.append(kwargs))
    assert not called


def test_alfworld_result_ids_match_slots_and_are_unique():
    from evomoskill.rollout import _run_alfworld_batch_subset, run_alfworld_batch_with_chatfn

    class Env:
        def reset(self, _):
            return {"text": ["one", "two"], "anchor": ["", ""]}, [{}, {}]

    with pytest.raises(ValueError, match="exactly one"):
        run_alfworld_batch_with_chatfn(
            Env(), result_ids=["only-one"], max_steps=0, chat_fn=lambda **kwargs: "")
    with pytest.raises(ValueError, match="must be unique"):
        run_alfworld_batch_with_chatfn(
            Env(), result_ids=["same", "same"], max_steps=0,
            chat_fn=lambda **kwargs: "")
    with pytest.raises(ValueError, match="must be unique"):
        _run_alfworld_batch_subset(
            Env(), ["one", "two"], result_ids=["same", "same"], out_dir="")


def test_alfworld_subset_resolves_manifest_paths_and_library_overrides(
        tmp_path, monkeypatch):
    from evomoskill import rollout

    data_root = tmp_path / "alfworld-data"
    relative = "json_2.1.1/train/task/trial/game.tw-pddl"
    resolved = str(data_root / relative)
    monkeypatch.setenv("ALFWORLD_DATA", str(data_root))
    monkeypatch.delenv("EVOMOSKILL_SUBSET_FORCE", raising=False)
    cfg = _config(tmp_path, bench="alfworld")
    base = SkillLibrary(str(tmp_path / "base"), kmax=1)
    base.shared.content = "base"
    override = SkillLibrary(str(tmp_path / "override"), kmax=1)
    override.shared.content = "override"
    item = {"id": "episode", "gamefile": relative,
            "task_description": "put the mug away"}
    seen = {}

    def fake_subset(env, wanted, *, skill_fn, **kwargs):
        seen["wanted"] = wanted
        seen["context"] = skill_fn({
            "gamefile": wanted[0], "task_description": item["task_description"],
            "task_type": "pick_and_place_simple"})
        return [{"id": "episode", "gamefile": wanted[0]}]

    monkeypatch.setattr(rollout, "_run_alfworld_batch_subset", fake_subset)
    result = rollout.rollout_on_env(
        object(), [item], library=base, router=Router(cfg, read_only=True), cfg=cfg,
        out_dir=str(tmp_path / "predictions"), subset_gamefiles=[relative],
        library_overrides={"episode": override})

    assert seen == {"wanted": [resolved], "context": "override"}
    assert result[0]["gamefile"] == resolved


def test_router_uses_effective_confidence_and_temperature_overrides(
        tmp_path, monkeypatch):
    library = _one_expert_library(tmp_path / "lib")
    base = _config(tmp_path, router_mode="llm", router_cache=True,
                   router_min_confidence=0.0, router_allow_abstain=False,
                   router_temperature=0.7, transform_adjective_guard=False,
                   vacuum_fallback=False)
    override = _config(tmp_path, router_mode="llm", router_cache=False,
                       router_min_confidence=0.9, router_allow_abstain=True,
                       router_temperature=0.0, transform_adjective_guard=False,
                       vacuum_fallback=False)
    calls = []

    def chat(**kwargs):
        calls.append(kwargs)
        return '{"routed_id": "r001", "confidence": 0.5}', {}

    monkeypatch.setattr("evomoskill.router.chat_optimizer", chat)
    entries = []
    routed_id = Router(base).route_top1(
        "unrelated goal", library, override, log_entry=entries)
    assert routed_id is None
    assert entries[0]["source"] == "llm_abstain"
    assert calls[0]["temperature"] == 0.0
    assert '"confidence"' in calls[0]["user"]


def test_router_confidence_override_does_not_reuse_unqualified_cache(
        tmp_path, monkeypatch):
    library = _one_expert_library(tmp_path / "lib")
    library.routed[0].signature_keywords = ["unrelated"]
    base = _config(
        tmp_path, router_mode="llm", router_cache=True,
        router_min_confidence=0.0, router_allow_abstain=False,
        transform_adjective_guard=False, vacuum_fallback=False)
    override = _config(
        tmp_path, router_mode="llm", router_cache=True,
        router_min_confidence=0.9, router_temperature=0.0,
        transform_adjective_guard=False, vacuum_fallback=False)
    calls = []

    def chat(**kwargs):
        calls.append(kwargs)
        return '{"routed_id": "r001", "confidence": 0.5}', {}

    monkeypatch.setattr("evomoskill.router.chat_optimizer", chat)
    router = Router(base)
    assert router.route_top1("unrelated goal", library, base) == "r001"
    entries = []
    assert router.route_top1(
        "unrelated goal", library, override, log_entry=entries) is None
    assert entries[0]["source"] == "llm_abstain"
    assert len(calls) == 2
    assert calls[-1]["temperature"] == 0.0

    entries = []
    assert router.route_top1(
        "unrelated goal", library, base, log_entry=entries) == "r001"
    assert entries[0]["source"] == "cache"
    assert len(calls) == 2


def test_router_uses_effective_abstention_override(tmp_path, monkeypatch):
    library = _one_expert_library(tmp_path / "lib")
    library.routed[0].signature_keywords = ["unrelated"]
    base = _config(tmp_path, router_mode="llm", router_cache=True,
                   router_allow_abstain=False, transform_adjective_guard=False,
                   vacuum_fallback=False)
    override = _config(tmp_path, router_mode="llm", router_cache=False,
                       router_allow_abstain=True, transform_adjective_guard=False,
                       vacuum_fallback=False)
    monkeypatch.setattr(
        "evomoskill.router.chat_optimizer",
        lambda **kwargs: ('{"routed_id": "none"}', {}))
    entries = []
    routed_id = Router(base).route_top1(
        "unrelated goal", library, override, log_entry=entries)
    assert routed_id is None
    assert entries[0]["source"] == "llm_none"


def test_shared_op_without_mining_has_empty_teacher_cache(tmp_path, monkeypatch):
    from evomoskill import aggregator, sampler

    cfg = _config(tmp_path, v10_teacher_signal=True,
                  teacher_trajectory_mining=False, v10_anchor_digest=False)
    trainer = EvoMoSkillTrainer.__new__(EvoMoSkillTrainer)
    trainer.cfg = cfg
    trainer.library = SkillLibrary(str(tmp_path / "lib"), kmax=1)
    trainer.train_items = [{"id": "train-1", "task_description": "synthetic"}]
    trainer.val_items = []
    trainer.memory = object()
    monkeypatch.setattr(trainer, "_v5_exclude_ids", lambda: set())
    monkeypatch.setattr(sampler, "global_rotating_set",
                        lambda items, *args, **kwargs: list(items))
    monkeypatch.setattr(trainer, "_v5_measure_arm", lambda *args, **kwargs: [])
    monkeypatch.setattr(trainer, "_v5_stable_failures", lambda trials: [])
    monkeypatch.setattr(aggregator, "v5_shared_brief", lambda **kwargs: {})
    monkeypatch.setattr(trainer, "_teach_preflight", lambda *args: True)
    monkeypatch.setattr(trainer, "_record_detox", lambda *args: None)
    monkeypatch.setattr(
        trainer, "_teach_with_lane_recovery",
        lambda *args, **kwargs: {"shared": {}, "_stats": {}})
    rec = {}
    assert trainer._v5_shared_op(1, str(tmp_path / "epoch"), rec,
                                 env_override=object()) is False
    assert rec["traj_pair_rate"]["shared"]["cache"] == 0
    assert rec["v5_shared"].startswith("teach_empty")


def test_alfworld_zero_step_batch_returns_without_model_calls():
    from evomoskill.rollout import run_alfworld_batch_with_chatfn

    class Env:
        def reset(self, _):
            return ({"text": ["observation"],
                     "anchor": ["Your task is to: examine the mug"]},
                    [{"extra.gamefile": "look_at_obj_in_light/game.tw-pddl"}])

        def step(self, actions):
            raise AssertionError("zero-step rollout must not step the environment")

    def chat(**kwargs):
        raise AssertionError("zero-step rollout must not call the model")

    def skill_fn(_):
        raise AssertionError("zero-step rollout must not evaluate skills")

    results = run_alfworld_batch_with_chatfn(
        Env(), result_ids=["episode"], max_steps=0, chat_fn=chat,
        skill_fn=skill_fn, out_root="")
    assert len(results) == 1
    assert results[0]["id"] == "episode"
    assert results[0]["hard"] == 0
    assert results[0]["n_turns"] == 0
    assert results[0]["fail_reason"] == "Timeout after 0 steps"


def test_alfworld_empty_batch_returns_without_model_calls():
    from evomoskill.rollout import run_alfworld_batch_with_chatfn

    class Env:
        def reset(self, _):
            return {"text": [], "anchor": []}, []

        def step(self, actions):
            raise AssertionError("empty rollout must not step the environment")

    def chat(**kwargs):
        raise AssertionError("empty rollout must not call the model")

    assert run_alfworld_batch_with_chatfn(
        Env(), max_steps=1, chat_fn=chat, out_root="") == []


def test_fresh_gate_rollout_preserves_explicit_temperature(monkeypatch):
    from evomoskill.gate import _run_fresh_env
    calls = []
    monkeypatch.setattr("evomoskill.gate.build_env_for_items", lambda *args: object())
    monkeypatch.setattr("evomoskill.gate.close_env", lambda env: None)
    monkeypatch.setattr("evomoskill.gate.rollout_on_env",
                        lambda *args, **kwargs: calls.append(kwargs) or [])
    cfg = _config(Path("unused"), gate_temperature=0.0)
    _run_fresh_env([], object(), object(), cfg, "unused")
    assert calls[0]["temperature"] == 0.0


def test_resume_signature_binds_default_workbook_contents(tmp_path):
    root = tmp_path / "workbooks"
    task_dir = root / "spreadsheet" / "q1"
    task_dir.mkdir(parents=True)
    workbook = task_dir / "input.xlsx"
    workbook.write_bytes(b"one")
    cfg = _config(tmp_path, bench="spreadsheetbench", sb_data_root=str(root))
    task = {"id": "q1", "instruction": "edit", "gamefile": "q1"}
    before = _training_compatibility_signature(cfg, [task], [])
    workbook.write_bytes(b"two")
    assert _training_compatibility_signature(cfg, [task], []) != before


def test_direct_trainer_checks_splits_and_explicit_holdout(tmp_path):
    cfg = _config(tmp_path)
    with pytest.raises(ValueError, match="overlap|duplicate"):
        EvoMoSkillTrainer(cfg, [{"id": "same"}], [{"id": "same"}])
    missing = _config(tmp_path / "missing-holdout", ood_probe=True,
                      holdout_split_dir=str(tmp_path / "does-not-exist"))
    with pytest.raises(FileNotFoundError):
        EvoMoSkillTrainer(missing, [], [])


def test_best_checkpoint_promotion_keeps_live_index(tmp_path):
    from evomoskill.bench import set_bench
    cfg = _config(tmp_path, bench="spreadsheetbench", sb_best_checkpoint=True,
                  sb_patch_evolution=True)
    trainer = EvoMoSkillTrainer(cfg, [], [])
    checkpoint = Path(cfg.out_root) / "epochs" / "e01" / "checkpoint"
    checkpoint.mkdir(parents=True)
    (checkpoint / "shared.md").write_text("best shared")
    trainer.library.meta["epochs_completed"] = 2
    trainer.library.meta["sb_val_scores"] = {
        "1": {"hard": 1, "soft": 1.0, "n": 1},
        "2": {"hard": 0, "soft": 0.0, "n": 1},
    }
    trainer.library.save()
    set_bench("spreadsheetbench")
    try:
        trainer._promote_final()
    finally:
        set_bench("alfworld")
    assert (Path(cfg.out_root) / "library.json").is_file()
    assert (Path(cfg.out_root) / "library_lastepoch.json").is_file()
    assert trainer.library.shared.content == "best shared"


def test_ratio_split_manifest_is_accepted_by_strict_loader(tmp_path):
    from skillopt.datasets.base import SplitDataLoader
    source = tmp_path / "source.json"
    source.write_text(json.dumps([{"id": f"q{i}"} for i in range(10)]))
    output = tmp_path / "split"
    loader = SplitDataLoader(data_path=str(source), split_output_dir=str(output),
                             split_ratio="2:1:7", split_seed=42)
    loader.setup({})
    from evomoskill.data_integrity import load_items
    assert len(load_items(str(output), "train")) == 2
    assert len(load_items(str(output), "val")) == 1
    assert len(load_items(str(output), "test")) == 7


def test_ratio_split_reuses_only_an_identical_valid_generation(tmp_path, monkeypatch):
    from evomoskill.data_integrity import load_items
    from skillopt.datasets.base import SplitDataLoader
    source = tmp_path / "source.json"
    source.write_text(json.dumps([{"id": f"q{i}"} for i in range(10)]))
    output = tmp_path / "split"
    SplitDataLoader(data_path=str(source), split_output_dir=str(output),
                    split_ratio="2:1:7", split_seed=42).setup({})
    before = (output / "train" / "items.json").read_bytes()

    reused = SplitDataLoader(data_path=str(source), split_output_dir=str(output),
                             split_ratio="2:1:7", split_seed=42)
    monkeypatch.setattr(reused, "write_split_items",
                        lambda *args: (_ for _ in ()).throw(AssertionError("rewrote split")))
    reused.setup({})
    assert (output / "train" / "items.json").read_bytes() == before

    source.write_text(json.dumps([{"id": f"q{i}"} for i in range(11)]))
    changed = SplitDataLoader(data_path=str(source), split_output_dir=str(output),
                              split_ratio="2:1:7", split_seed=42)
    with pytest.raises(FileExistsError, match="immutable"):
        changed.setup({})
    assert (output / "train" / "items.json").read_bytes() == before
    assert len(load_items(str(output), "test")) == 7


def test_ratio_split_staging_failure_leaves_no_partial_generation(tmp_path, monkeypatch):
    from skillopt.datasets.base import SplitDataLoader
    source = tmp_path / "source.json"
    source.write_text(json.dumps([{"id": f"q{i}"} for i in range(10)]))
    output = tmp_path / "split"
    loader = SplitDataLoader(data_path=str(source), split_output_dir=str(output))

    def fail_after_train(path, items):
        if path.endswith("/val"):
            raise RuntimeError("injected staging failure")
        SplitDataLoader.write_split_items(loader, path, items)

    monkeypatch.setattr(loader, "write_split_items", fail_after_train)
    with pytest.raises(RuntimeError, match="injected staging failure"):
        loader.setup({})
    assert not output.exists()
    assert not list(tmp_path.glob(".split.staging-*"))


def test_ratio_split_rejects_changed_configuration(tmp_path):
    from skillopt.datasets.base import SplitDataLoader
    source = tmp_path / "source.json"
    source.write_text(json.dumps([{"id": f"q{i}"} for i in range(10)]))
    output = tmp_path / "split"
    SplitDataLoader(data_path=str(source), split_output_dir=str(output),
                    split_ratio="2:1:7", split_seed=42).setup({})
    with pytest.raises(FileExistsError, match="immutable"):
        SplitDataLoader(data_path=str(source), split_output_dir=str(output),
                        split_ratio="2:1:7", split_seed=43).setup({})


def test_spreadsheet_code_execution_is_bounded_by_task_deadline(tmp_path, monkeypatch):
    from evomoskill import rollout
    timeouts = []
    cases = [("1", str(tmp_path / "in1"), str(tmp_path / "gold1")),
             ("2", str(tmp_path / "in2"), str(tmp_path / "gold2"))]
    monkeypatch.setattr("skillopt.envs.spreadsheetbench.rollout._find_test_cases",
                        lambda root: cases)
    monkeypatch.setattr("skillopt.envs.spreadsheetbench.executor.run_generated_code",
                        lambda *args, timeout=120: timeouts.append(timeout) or (False, "stop"))
    result = rollout._sb_episode(
        {"id": "q1", "instruction": "edit"}, "q1", skill_fn=None,
        skill_prompt_const="", messages_fn=lambda *args: "```python\npass\n```",
        role="student", data_root=str(tmp_path), pred_dir="",
        max_completion_tokens=10, max_turns=1, use_eval_feedback=False,
        task_timeout=30)
    assert result["agent_ok"]
    assert len(timeouts) == 3
    assert all(timeout is not None and 1 <= timeout <= 30 for timeout in timeouts)
