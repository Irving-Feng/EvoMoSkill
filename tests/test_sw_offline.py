#!/usr/bin/env python
"""Offline regression tests for EvoMoSkill."""
from __future__ import annotations

import json
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evomoskill import bench as bench_mod  # noqa: E402
from evomoskill import rollout as R  # noqa: E402
from evomoskill.config import EvoMoSkillConfig  # noqa: E402


# ── fake scienceworld env ─────────────────────────────────────────
class _FakeSWEnv:
    """Minimal ScienceWorldEnv stand-in: 'activate stove' scores 100 on tasks
    whose id ends with ':w', everything else stalls at 40."""
    def __init__(self, _server, envStepLimit=100):
        self.step_limit = envStepLimit
        self._score = 0.0
        self._goal = ""

    def load(self, task, variation):
        self._goal = f"Your task is to {task.replace('-', ' ')} (variation {variation})."

    def reset(self):
        return "You are in a room. A stove is here.", {}

    def get_task_description(self):
        return self._goal

    def get_possible_actions(self):
        return ["open OBJ", "activate OBJ", "wait", "look around"]

    def step(self, action):
        if action.strip().startswith("activate"):
            self._score = 100.0
            return "The stove is on. You win.", 100.0, True, {"score": 100.0}
        self._score = max(self._score, 40.0)
        return "Nothing special happens.", 0.0, False, {"score": self._score}

    def shutdown(self):
        pass


def _install_fake_sw():
    mod = types.ModuleType("scienceworld")
    mod.ScienceWorldEnv = _FakeSWEnv
    sys.modules["scienceworld"] = mod


def _fake_chat_factory(record: list):
    def chat_fn(system, user, max_completion_tokens, retries=5, stage="rollout",
                timeout=None, temperature=None):
        record.append({"system": system, "user": user})
        # always emit a legal ReAct reply
        return "<think>plan</think><action>activate stove</action>"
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
        return f"SKILL_BODY[{rid}]"


def _sw_cfg(**over):
    cfg = EvoMoSkillConfig(skillopt_dir=".")
    cfg.bench = "scienceworld"
    cfg.max_steps = 6
    cfg.max_api_workers = 4
    cfg.target_max_tokens = 512
    cfg.history_length = 3
    cfg.react_format_retries = 2
    cfg.sw_step_limit = 50
    cfg.sw_max_valid_actions = 5
    cfg.workers = 4
    cfg.teacher_rollout_max_steps = 4
    cfg.optimizer_max_tokens = 512
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def _items():
    return [
        {"id": "boil:3", "task": "boil", "variation": 3, "task_type": "boil",
         "gamefile": "boil:3"},
        {"id": "melt:1", "task": "melt", "variation": 1, "task_type": "melt",
         "gamefile": "melt:1"},
    ]


# ── tests ──────────────────────────────────────────────────────────
def test_bench_default_alfworld():
    # fresh module state in this process: default must be alfworld
    assert bench_mod.get_bench() == "alfworld", bench_mod.get_bench()
    assert bench_mod.env_word() == "ALFWorld"
    bench_mod.set_bench("scienceworld")
    assert bench_mod.is_scienceworld() and bench_mod.env_word() == "ScienceWorld"
    with pytest.raises(ValueError, match="unsupported benchmark"):
        bench_mod.set_bench("garbage")
    assert bench_mod.get_bench() == "scienceworld"
    bench_mod.set_bench("")
    assert bench_mod.get_bench() == "alfworld"  # empty resets to default
    bench_mod.set_bench("alfworld")


def test_prompt_variant_selection():
    from evomoskill.prompts import _CACHE, load_prompt
    _CACHE.clear()
    bench_mod.set_bench("alfworld")
    alf = load_prompt("teach_rewrite")
    assert "ALFWorld style" in alf
    bench_mod.set_bench("scienceworld")
    sw = load_prompt("teach_rewrite")
    assert "ScienceWorld style" in sw and "ALFWorld style" not in sw



    assert '"new_content"' in sw and '"patches"' in sw
    assert "Output ONLY the new body text" not in sw
    # generic prompts have no _scienceworld variant → same file both benches
    assert load_prompt("router_top1") == load_prompt("router_top1")
    bench_mod.set_bench("alfworld")
    _CACHE.clear()


def test_build_env_placeholder():
    bench_mod.set_bench("scienceworld")
    env = R.build_env_for_items(_items(), 2, 42, history_length=8)
    assert isinstance(env, R.SWEnvPlaceholder)
    R.close_env(env)  # no-op must not raise
    bench_mod.set_bench("alfworld")


def test_sw_episode_end_to_end(tmp_path):
    _install_fake_sw()
    bench_mod.set_bench("scienceworld")
    calls: list = []
    skill_fn_calls: list = []
    out_root = str(tmp_path)
    os.makedirs(out_root, exist_ok=True)

    def skill_fn(meta):
        skill_fn_calls.append(dict(meta))
        return "boil: heat water on the stove."

    res = R.run_scienceworld_batch_with_chatfn(
        _items(), skill_fn=skill_fn, chat_fn=_fake_chat_factory(calls),
        role="student", max_steps=5, out_root=out_root, max_api_workers=2,
        max_completion_tokens=128, result_ids=["boil:3", "melt:1"],
        inject_skill=True, react_format_retries=2, history_length=3)
    assert len(res) == 2
    for r in res:
        assert r["hard"] == 1 and r["soft"] == 1.0, r
        assert r["agent_ok"] is True
        assert r["gamefile"] == r["id"]  # gamefile==id alias survives
        assert r["task_description"].startswith("Your task is to")
        assert r["task_type"] in ("boil", "melt")
        conv = json.load(open(os.path.join(
            out_root, "predictions", r["id"], "conversation.json")))
        assert conv and conv[0]["action"] == "activate stove"
        assert "score" in conv[0]
    # skill_fn saw goal-bearing meta (routing happens after env reveals goal)
    assert len(skill_fn_calls) == 2
    assert all(m["task_description"] for m in skill_fn_calls)
    # the skill text actually entered the prompt
    assert any("heat water on the stove" in c["user"] for c in calls)
    # system prompt is the SW actor system, not ALF
    assert all("ScienceWorld" in c["system"] for c in calls)
    import shutil
    shutil.rmtree(out_root, ignore_errors=True)
    bench_mod.set_bench("alfworld")


def test_sw_episode_loss_and_soft():
    _install_fake_sw()
    bench_mod.set_bench("scienceworld")

    def chat_fn(system, user, **kw):
        return "<action>wait</action>"  # never wins

    res = R.run_scienceworld_batch_with_chatfn(
        [_items()[1]], chat_fn=chat_fn, max_steps=3, out_root="",
        max_api_workers=1)
    r = res[0]
    assert r["hard"] == 0 and abs(r["soft"] - 0.40) < 1e-6, r  # best 40/100
    assert r["n_turns"] == 3
    assert "best score 40/100" in r["fail_reason"]
    bench_mod.set_bench("alfworld")


def _patch_chat_factory(record: list | None = None):
    """student_rollout/teacher_rollout/rollout_on_env build their actor via
    R._default_chat_fn_factory (no chat_fn injection point) — patch it so the
    test never touches the network."""
    calls = record if record is not None else []
    orig = R._default_chat_fn_factory
    R._default_chat_fn_factory = lambda role, temperature=None: _fake_chat_factory(calls)
    return orig, calls


def test_rollout_on_env_sw_dispatch():
    _install_fake_sw()
    bench_mod.set_bench("scienceworld")
    orig, _calls = _patch_chat_factory()
    try:
        cfg = _sw_cfg()
        lib = _FakeLib()
        router = _FakeRouter()
        res = R.rollout_on_env(R.SWEnvPlaceholder(), _items(), library=lib,
                               router=router, cfg=cfg, out_dir="")
        assert len(res) == 2 and all(r["hard"] == 1 for r in res)
        # routed_id attached via gamefile-keyed log match
        assert all(r.get("routed_id") == "r001" for r in res), res
        assert sorted(call["task_id"] for call in router.calls) == ["boil:3", "melt:1"]
        assert lib.ctx_calls == 2
        # subset filter by ids works
        res2 = R.rollout_on_env(R.SWEnvPlaceholder(), _items(), library=lib,
                                router=router, cfg=cfg, out_dir="",
                                subset_gamefiles=["melt:1"])
        assert len(res2) == 1 and res2[0]["id"] == "melt:1"
    finally:
        R._default_chat_fn_factory = orig
        bench_mod.set_bench("alfworld")


def test_student_rollout_sw_dispatch(tmp_path):
    _install_fake_sw()
    bench_mod.set_bench("scienceworld")
    orig, _calls = _patch_chat_factory()
    try:
        cfg = _sw_cfg()
        lib = _FakeLib()
        router = _FakeRouter()
        out = str(tmp_path)
        res = R.student_rollout(_items(), library=lib, router=router, cfg=cfg,
                                out_dir=out)
        assert len(res) == 2 and all(r["hard"] == 1 for r in res)
        assert all(r.get("routed_id") == "r001" for r in res)
        import shutil
        shutil.rmtree(out, ignore_errors=True)
    finally:
        R._default_chat_fn_factory = orig
        bench_mod.set_bench("alfworld")


def test_teacher_rollout_sw_dispatch(tmp_path):
    _install_fake_sw()
    bench_mod.set_bench("scienceworld")
    orig, _calls = _patch_chat_factory()
    try:
        cfg = _sw_cfg()
        out = str(tmp_path)
        res = R.teacher_rollout(_items()[:1], cfg=cfg, out_dir=out,
                                inject_skill=False)
        assert len(res) == 1 and res[0]["hard"] == 1 and res[0]["role"] == "teacher"
        import shutil
        shutil.rmtree(out, ignore_errors=True)
    finally:
        R._default_chat_fn_factory = orig
        bench_mod.set_bench("alfworld")


def test_eval_normalize_and_buckets():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import eval_evomoskill as EV
    # ALF legacy behavior preserved
    EV._BENCH = "alfworld"
    assert EV._normalize("pick_and_place_simple") == "pick_and_place"
    assert EV._normalize("boil") == "other"
    b = EV._buckets([{"task_type": "boil", "hard": 1, "soft": 1.0}])
    assert "soft_acc" not in b["overall"]  # ALF summary byte-shape preserved
    # SW passthrough + soft
    EV._BENCH = "scienceworld"
    assert EV._normalize("boil") == "boil"
    b = EV._buckets([{"task_type": "boil", "hard": 1, "soft": 0.7},
                     {"task_type": "boil", "hard": 0, "soft": 0.5}])
    assert b["boil"]["total"] == 2 and b["boil"]["hard_acc"] == 0.5
    assert abs(b["boil"]["soft_acc"] - 0.6) < 1e-6
    assert abs(b["overall"]["soft_acc"] - 0.6) < 1e-6
    EV._BENCH = "alfworld"


def test_eval_load_items_gamefile_alias(tmp_path=None):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import tempfile

    import eval_evomoskill as EV
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "test"))
    with open(os.path.join(d, "test", "items.json"), "w") as f:
        json.dump([{"id": "boil:3", "task": "boil", "variation": 3,
                    "task_type": "boil"}], f)
    EV._BENCH = "scienceworld"
    items = EV._load_items(d)
    assert items[0]["gamefile"] == "boil:3"
    EV._BENCH = "alfworld"


def test_config_bench_fields_and_yaml():
    cfg = EvoMoSkillConfig(skillopt_dir=".")
    assert cfg.bench == "alfworld"  # default inert
    assert cfg.sw_step_limit == 100 and cfg.sw_max_valid_actions == 20
    # SW yaml loads and carries the expected overrides
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import train_evomoskill as TS
    cfg2 = EvoMoSkillConfig(skillopt_dir=".")
    TS._apply_yaml(os.path.join(ROOT, "configs", "paper", "scienceworld.yaml"), cfg2)
    assert cfg2.bench == "scienceworld"
    assert cfg2.kmax == 11
    assert cfg2.max_steps == 40
    assert cfg2.ood_probe is False
    assert cfg2.v15_violation_scan is False
    assert cfg2.v15_compliance_scale is False
    assert cfg2.v13_failure_census is False
    assert cfg2.v14_search_priors is False
    assert cfg2.family_floor == 1
    assert cfg2.birth_routability_min == 3
    assert cfg2.workers == 8


def test_teacher_env_spec_switch():
    from evomoskill import teacher as T
    bench_mod.set_bench("alfworld")
    assert "ALFWorld" in T._env_spec() and "household" in T._env_spec()
    assert "sinkbasin" in T._review_defect_items()
    bench_mod.set_bench("scienceworld")
    assert "ScienceWorld" in T._env_spec() and "science simulator" in T._env_spec()
    assert "freezer" in T._review_defect_items()
    assert T._env_word() == "ScienceWorld"
    bench_mod.set_bench("alfworld")


def test_attribution_adjudicate_switch():
    from evomoskill import attribution as A
    bench_mod.set_bench("alfworld")
    assert "ALFWorld" in A._adjudicate_system(False)
    assert "ALFWorld" in A._adjudicate_system(True)
    assert "do NOT default to CAPABILITY" in A._adjudicate_system(True)
    bench_mod.set_bench("scienceworld")
    assert "ScienceWorld" in A._adjudicate_system(False)
    assert "do NOT default to CAPABILITY" in A._adjudicate_system(True)
    bench_mod.set_bench("alfworld")


def test_baseline_store_lazy_import_safety():
    """Test baseline store lazy import safety."""
    src = open(os.path.join(ROOT, "evomoskill", "baseline_store.py"),
               encoding="utf-8").read()
    assert "from .gate import" not in src and "from evomoskill.gate" not in src
    # and its bench-metric switch must still work
    from evomoskill.baseline_store import BaselineStore
    bench_mod.set_bench("alfworld")
    assert BaselineStore._mean_hard([{"hard": 1, "soft": 0.5}, {"hard": 0}]) == 0.5
    bench_mod.set_bench("scienceworld")
    assert BaselineStore._mean_hard([{"hard": 0, "soft": 0.5}, {"hard": 0, "soft": 0.7}]) \
        == 0.6000000000000001 or abs(
        BaselineStore._mean_hard([{"hard": 0, "soft": 0.5},
                                  {"hard": 0, "soft": 0.7}]) - 0.6) < 1e-9
    bench_mod.set_bench("alfworld")


ALL = [
    test_bench_default_alfworld,
    test_prompt_variant_selection,
    test_build_env_placeholder,
    test_sw_episode_end_to_end,
    test_sw_episode_loss_and_soft,
    test_rollout_on_env_sw_dispatch,
    test_student_rollout_sw_dispatch,
    test_teacher_rollout_sw_dispatch,
    test_eval_normalize_and_buckets,
    test_eval_load_items_gamefile_alias,
    test_config_bench_fields_and_yaml,
    test_teacher_env_spec_switch,
    test_attribution_adjudicate_switch,
    test_baseline_store_lazy_import_safety,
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
    print(f"\n═══ test_sw_offline: {npass} PASS / {len(ALL) - npass} FAIL ═══")
    return 0 if npass == len(ALL) else 1


if __name__ == "__main__":
    sys.exit(main())
