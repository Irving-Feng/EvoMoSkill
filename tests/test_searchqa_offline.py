#!/usr/bin/env python
"""Offline regression tests for EvoMoSkill."""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evomoskill import bench as bench_mod  # noqa: E402
from evomoskill import rollout as R  # noqa: E402
from evomoskill.config import EvoMoSkillConfig  # noqa: E402

GOLD = "Abraham Lincoln"


def _fake_chat_factory(record: list):
    def chat_fn(system, user, max_completion_tokens, retries=5, stage="rollout",
                timeout=None, temperature=None):
        record.append({"system": system, "user": user})
        # answer correctly only when the routed skill text was injected
        if "MAGIC_SKILL_TEXT" in system:
            ans = "Philadelphia" if "Liberty Bell" in user else GOLD
            return f"Reasoning...\n<answer>{ans}</answer>"
        return "Reasoning...\n<answer>Wrong Name</answer>"
    return chat_fn


class _FakeRouter:
    def __init__(self):
        self.calls = []

    def route_top1(self, goal, lib, cfg, log_entry=None, task_type=None, task_id=None):
        self.calls.append({"goal": goal, "task_type": task_type, "task_id": task_id})
        if log_entry is not None:
            log_entry.append({"task_id": task_id, "routed_id": "r001",
                              "gt_task_type": task_type, "source": "llm"})
        return "r001"


class _FakeLib:
    def __init__(self):
        self.ctx_calls = 0

    def context_for(self, rid):
        self.ctx_calls += 1
        return f"MAGIC_SKILL_TEXT[{rid}]"


def _qa_cfg(**over):
    cfg = EvoMoSkillConfig(skillopt_dir=".")
    cfg.bench = "searchqa"
    cfg.max_api_workers = 4
    cfg.target_max_tokens = 512
    cfg.workers = 4
    cfg.optimizer_max_tokens = 512
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def _items():
    return [
        {"id": "q1", "question": "This president wrote the Gettysburg Address",
         "context": "[DOC] [TLE] Abraham Lincoln [PAR] ... Gettysburg Address ...",
         "answers": [GOLD, "Lincoln"], "task_type": "qa_person",
         "gamefile": "q1", "task_description": "This president wrote the Gettysburg Address"},
        {"id": "q2", "question": "This city hosts the Liberty Bell",
         "context": "[DOC] [TLE] Philadelphia [PAR] ... Liberty Bell ...",
         "answers": ["Philadelphia"], "task_type": "qa_place",
         "gamefile": "q2", "task_description": "This city hosts the Liberty Bell"},
    ]


# ── tests ──────────────────────────────────────────────────────────
def test_bench_qa_flags():
    bench_mod.set_bench("searchqa")
    assert bench_mod.is_qa() and not bench_mod.is_scienceworld()
    assert bench_mod.env_word() == "SearchQA"
    bench_mod.set_bench("alfworld")
    assert not bench_mod.is_qa() and bench_mod.env_word() == "ALFWorld"


def test_prompt_variant_selection():
    from evomoskill.prompts import _CACHE, load_prompt
    _CACHE.clear()
    bench_mod.set_bench("alfworld")
    alf = load_prompt("teach_rewrite")
    assert "ALFWorld style" in alf
    bench_mod.set_bench("searchqa")
    qa = load_prompt("teach_rewrite")
    assert "SearchQA style" in qa and "ALFWorld style" not in qa
    # The strict JSON contract must be present.
    assert '"new_content"' in qa and '"patches"' in qa
    assert "Output ONLY the new body text" not in qa
    bench_mod.set_bench("alfworld")
    _CACHE.clear()


def test_build_env_placeholder():
    bench_mod.set_bench("searchqa")
    env = R.build_env_for_items(_items(), 2, 42)
    assert isinstance(env, R.SWEnvPlaceholder)
    R.close_env(env)
    bench_mod.set_bench("alfworld")


def test_searchqa_episode_end_to_end(tmp_path):
    bench_mod.set_bench("searchqa")
    calls: list = []
    skill_fn_calls: list = []
    out_root = str(tmp_path)

    def skill_fn(meta):
        skill_fn_calls.append(dict(meta))
        return "MAGIC_SKILL_TEXT: copy the name verbatim."

    res = R.run_searchqa_batch_with_chatfn(
        _items(), skill_fn=skill_fn, chat_fn=_fake_chat_factory(calls),
        role="student", out_root=out_root, max_api_workers=2,
        max_completion_tokens=128, result_ids=["q1", "q2"], inject_skill=True)
    assert len(res) == 2
    for r in res:
        assert r["hard"] == 1 and r["soft"] == 1.0, r
        assert r["agent_ok"] is True and r["n_turns"] == 1
        assert r["gamefile"] == r["id"]
        assert r["task_description"]
        conv = json.load(open(os.path.join(
            out_root, "predictions", r["id"], "conversation.json")))
        assert conv[0]["content"].startswith("Reasoning") and "score" in conv[0]
        assert "[EVALUATION RESULT]" in conv[1]["content"]
    # skill_fn saw the question as the routing goal
    assert all(m["task_description"] for m in skill_fn_calls)
    assert any("MAGIC_SKILL_TEXT" in c["system"] for c in calls)

    assert all("question answering agent" in c["system"] for c in calls)
    import shutil
    shutil.rmtree(out_root, ignore_errors=True)
    bench_mod.set_bench("alfworld")


def test_qa_goldform_stats_cache_separates_boundary_lesson_modes(
        tmp_path, monkeypatch):
    from evomoskill.attribution import qa_goldform_stats

    train_dir = tmp_path / "train"
    train_dir.mkdir()
    (train_dir / "items.json").write_text(json.dumps([
        {"id": "synthetic-1", "answers": ["Lincoln"]},
        {"id": "synthetic-2", "answers": ["The Title", "1884"]},
    ]), encoding="utf-8")
    monkeypatch.setattr(qa_goldform_stats, "_cache", {}, raising=False)

    plain = qa_goldform_stats(str(tmp_path), max_examples=0)
    with_boundary = qa_goldform_stats(str(tmp_path), max_examples=1)
    assert "GOLD-ANSWER FORM STATISTICS" in plain
    assert "Boundary lesson:" not in plain
    assert "Boundary lesson:" in with_boundary
    assert with_boundary.startswith(plain)

    qa_goldform_stats._cache.clear()
    with_boundary_first = qa_goldform_stats(str(tmp_path), max_examples=1)
    plain_second = qa_goldform_stats(str(tmp_path), max_examples=0)
    assert with_boundary_first == with_boundary
    assert plain_second == plain


def test_searchqa_no_skill_miss():
    bench_mod.set_bench("searchqa")
    res = R.run_searchqa_batch_with_chatfn(
        _items()[:1], chat_fn=_fake_chat_factory([]), out_root="",
        max_api_workers=1, inject_skill=False)
    r = res[0]
    assert r["hard"] == 0 and r["soft"] == 0.0  # "Wrong Name" vs Lincoln
    assert "EM=0" in r["fail_reason"]
    bench_mod.set_bench("alfworld")


def _patch_chat_factory():
    orig = R._default_chat_fn_factory
    R._default_chat_fn_factory = lambda role, temperature=None: _fake_chat_factory([])
    return orig


def test_rollout_on_env_qa_dispatch():
    bench_mod.set_bench("searchqa")
    orig = _patch_chat_factory()
    try:
        cfg = _qa_cfg()
        lib, router = _FakeLib(), _FakeRouter()
        res = R.rollout_on_env(R.SWEnvPlaceholder(), _items(), library=lib,
                               router=router, cfg=cfg, out_dir="")
        assert len(res) == 2 and all(r["hard"] == 1 for r in res)
        assert all(r.get("routed_id") == "r001" for r in res)
        assert lib.ctx_calls == 2
        res2 = R.rollout_on_env(R.SWEnvPlaceholder(), _items(), library=lib,
                                router=router, cfg=cfg, out_dir="",
                                subset_gamefiles=["q2"])
        assert len(res2) == 1 and res2[0]["id"] == "q2"
    finally:
        R._default_chat_fn_factory = orig
        bench_mod.set_bench("alfworld")


def test_student_and_teacher_rollout_dispatch(tmp_path):
    bench_mod.set_bench("searchqa")
    orig = _patch_chat_factory()
    try:
        cfg = _qa_cfg()
        lib, router = _FakeLib(), _FakeRouter()
        out = str(tmp_path)
        res = R.student_rollout(_items(), library=lib, router=router, cfg=cfg,
                                out_dir=out)
        assert len(res) == 2 and all(r["hard"] == 1 for r in res)
        assert all(r.get("routed_id") == "r001" for r in res)
        res_t = R.teacher_rollout(_items()[:1], cfg=cfg, out_dir=out,
                                  inject_skill=False)
        assert len(res_t) == 1 and res_t[0]["role"] == "teacher"
        assert res_t[0]["hard"] == 0  # teacher without skill misses (fake fn)
        import shutil
        shutil.rmtree(out, ignore_errors=True)
    finally:
        R._default_chat_fn_factory = orig
        bench_mod.set_bench("alfworld")


def test_eval_normalize_and_buckets():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import eval_evomoskill as EV
    EV._BENCH = "alfworld"
    assert EV._normalize("pick_and_place_simple") == "pick_and_place"
    b = EV._buckets([{"task_type": "qa_date", "hard": 1, "soft": 1.0}])
    assert "soft_acc" not in b["overall"]
    EV._BENCH = "searchqa"
    assert EV._normalize("qa_date") == "qa_date"
    b = EV._buckets([{"task_type": "qa_date", "hard": 1, "soft": 0.7},
                     {"task_type": "qa_date", "hard": 0, "soft": 0.5}])
    assert b["qa_date"]["total"] == 2 and b["qa_date"]["hard_acc"] == 0.5
    assert abs(b["qa_date"]["soft_acc"] - 0.6) < 1e-6
    assert abs(b["overall"]["soft_acc"] - 0.6) < 1e-6
    EV._BENCH = "alfworld"


def test_eval_load_items_family_map():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import tempfile

    import eval_evomoskill as EV
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "test"))
    # use a REAL id from the family map so the label is deterministic
    fam_map = json.load(open(os.path.join(
        ROOT, "evomoskill", "data", "searchqa_family_map.json")))
    real_id = next(iter(fam_map))
    with open(os.path.join(d, "test", "items.json"), "w") as f:
        json.dump([{"id": real_id, "question": "q", "context": "c",
                    "answers": ["a"]}], f)
    EV._BENCH = "searchqa"
    items = EV._load_items(d)
    assert items[0]["gamefile"] == real_id
    assert items[0]["task_type"] == fam_map[real_id]
    assert items[0]["task_description"] == "q"
    EV._BENCH = "alfworld"


def test_family_map_covers_all_splits():
    fam_map = json.load(open(os.path.join(
        ROOT, "evomoskill", "data", "searchqa_family_map.json")))
    assert len(fam_map) == 2000
    for split, n in (("train", 400), ("val", 200), ("test", 1400)):
        items = json.load(open(os.path.join(
            ROOT, "data", "manifests", "searchqa", split, "items.json")))
        assert len(items) == n
        assert all(str(it["id"]) in fam_map for it in items)
    fams = set(fam_map.values())
    assert fams <= {"qa_other", "qa_person", "qa_date", "qa_place", "qa_work"}
    assert len(fams) == 5


def test_config_yaml_loads():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import train_evomoskill as TS
    cfg = EvoMoSkillConfig(skillopt_dir=".")
    TS._apply_yaml(os.path.join(ROOT, "configs", "paper", "searchqa.yaml"), cfg)
    assert cfg.bench == "searchqa"
    assert cfg.kmax == 6
    assert cfg.num_epochs == 4
    assert cfg.max_steps == 1
    assert cfg.ood_probe is False
    assert cfg.v15_violation_scan is False
    assert abs(cfg.v13_evaltemp - 0.1) < 1e-9
    assert cfg.max_api_workers == 24
    for name in (
            "qa_boundary_attribution", "qa_goldform_brief", "qa_hardcode_lint",
            "qa_hardcode_lint_v2", "qa_success_mining", "qa_margin_gate",
            "qa_paired_flip_gate", "qa_family_scoped_gate",
            "qa_shared_pool_from_val", "qa_precedents", "qa_precedents_f4_mine",
            "qa_family_pool_from_val", "qa_screen_playoff", "qa_flip_ratio_fuse",
            "qa_library_cleanse", "qa_cleanse_drop_mode", "qa_val_guard",
            "qa_rule_audit", "qa_form_precedents"):
        assert getattr(cfg, name) is True, name
    assert cfg.qa_precedents_max_per_family == 5
    assert cfg.qa_precedents_max_attempts == 5
    assert cfg.qa_slot_first is False
    assert cfg.qa_output_checklist is False
    # kmax_bound must not clip kmax for train400
    assert cfg.kmax_bound(400) == 6


def test_teacher_env_spec_qa():
    from evomoskill import teacher as T
    bench_mod.set_bench("searchqa")
    assert "SearchQA" in T._env_spec() and "exact match" in T._env_spec()
    assert "<answer>" in T._review_defect_items()
    assert T._env_word() == "SearchQA"
    bench_mod.set_bench("alfworld")
    assert "ALFWorld" in T._env_spec()


def test_attribution_adjudicate_qa():
    from evomoskill import attribution as A
    bench_mod.set_bench("searchqa")
    assert "SearchQA" in A._adjudicate_system(False)
    assert "do NOT default to CAPABILITY" in A._adjudicate_system(True)
    bench_mod.set_bench("alfworld")
    assert "ALFWorld" in A._adjudicate_system(False)


def test_fmt_trajectory_qa():
    conv = [{"type": "message", "turn": 1, "content": "Reasoning... <answer>X</answer>"},
            {"role": "system", "content": "[EVALUATION RESULT]\nEM 1"}]
    txt = R.fmt_trajectory(conv)
    assert "Reasoning" in txt and "EVALUATION RESULT" in txt
    # ALF step records still render the legacy way
    alf = [{"step": 0, "action": "look", "env_feedback": "ok", "reasoning": "r"}]
    assert "[step 0 action] look" in R.fmt_trajectory(alf)


ALL = [
    test_bench_qa_flags,
    test_prompt_variant_selection,
    test_build_env_placeholder,
    test_searchqa_episode_end_to_end,
    test_searchqa_no_skill_miss,
    test_rollout_on_env_qa_dispatch,
    test_student_and_teacher_rollout_dispatch,
    test_eval_normalize_and_buckets,
    test_eval_load_items_family_map,
    test_family_map_covers_all_splits,
    test_config_yaml_loads,
    test_teacher_env_spec_qa,
    test_attribution_adjudicate_qa,
    test_fmt_trajectory_qa,
]


def main() -> int:
    npass = 0
    for t in ALL:
        try:
            t()
            npass += 1
            print(f"  PASS {t.__name__}")
        except Exception as e:  # noqa: BLE001
            import traceback
            print(f"  FAIL {t.__name__}: {e}")
            traceback.print_exc()
    print(f"\n═══ test_searchqa_offline: {npass} PASS / {len(ALL) - npass} FAIL ═══")
    return 0 if npass == len(ALL) else 1


if __name__ == "__main__":
    sys.exit(main())
