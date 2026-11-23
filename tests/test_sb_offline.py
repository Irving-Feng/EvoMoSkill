#!/usr/bin/env python
"""Offline regression tests for EvoMoSkill."""
from __future__ import annotations

import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evomoskill import bench as bench_mod  # noqa: E402
from evomoskill import rollout as R  # noqa: E402
from evomoskill.config import EvoMoSkillConfig  # noqa: E402

GOOD_CODE = """
```python
import openpyxl
wb = openpyxl.load_workbook(INPUT_PATH)
ws = wb.active
ws["B1"] = (ws["A1"].value or 0) + (ws["A2"].value or 0)
wb.save(OUTPUT_PATH)
```
"""


def _make_task_dir(root: str, task_id: str = "t001") -> str:
    """One-case fixture: initial.xlsx A1=1,A2=2; golden.xlsx same + B1=3."""
    import openpyxl
    d = os.path.join(root, "spreadsheet", task_id)
    os.makedirs(d, exist_ok=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws["A1"], ws["A2"] = 1, 2
    wb.save(os.path.join(d, "initial.xlsx"))
    ws["B1"] = 3
    wb.save(os.path.join(d, "golden.xlsx"))
    return d


def _items(data_root: str):
    return [{
        "id": "t001", "instruction": "Write the sum of A1 and A2 into B1.",
        "instruction_type": "Cell-Level Manipulation",
        "answer_position": "Sheet1!B1", "answer_sheet": "Sheet1",
        "spreadsheet_path": "spreadsheet/t001",
        "task_type": "cell_level", "gamefile": "t001",
        "task_description": "Write the sum of A1 and A2 into B1.",
    }]


def _fake_messages_factory(record: list, code: str = GOOD_CODE):
    def messages_fn(messages, max_completion_tokens, stage):
        record.append(list(messages))
        return f"Here is the script.\n{code}"
    return messages_fn


def test_executor_invalidates_stale_output_before_an_attempt():
    from skillopt.envs.spreadsheetbench.executor import run_generated_code

    with tempfile.TemporaryDirectory() as root:
        input_path = os.path.join(root, "input.xlsx")
        output_path = os.path.join(root, "prediction.xlsx")
        with open(input_path, "wb") as f:
            f.write(b"input")
        with open(output_path, "wb") as f:
            f.write(b"stale")
        ok, error = run_generated_code(
            "raise RuntimeError('intentional failure')",
            input_path, output_path, timeout=10,
        )
        assert not ok
        assert "intentional failure" in error
        assert not os.path.exists(output_path)


def test_executor_discards_output_from_failed_attempt():
    from skillopt.envs.spreadsheetbench.executor import run_generated_code

    with tempfile.TemporaryDirectory() as root:
        input_path = os.path.join(root, "input.xlsx")
        output_path = os.path.join(root, "prediction.xlsx")
        with open(input_path, "wb") as f:
            f.write(b"input")
        code = (
            "with open(OUTPUT_PATH, 'wb') as f:\n"
            "    f.write(b'partial prediction')\n"
            "raise RuntimeError('failure after save')\n"
        )
        ok, error = run_generated_code(code, input_path, output_path, timeout=10)
        assert not ok
        assert "failure after save" in error
        assert not os.path.exists(output_path)


def test_executor_discards_output_after_timeout():
    from skillopt.envs.spreadsheetbench.executor import run_generated_code

    with tempfile.TemporaryDirectory() as root:
        input_path = os.path.join(root, "input.xlsx")
        output_path = os.path.join(root, "prediction.xlsx")
        with open(input_path, "wb") as f:
            f.write(b"input")
        code = (
            "import time\n"
            "with open(OUTPUT_PATH, 'wb') as f:\n"
            "    f.write(b'partial prediction')\n"
            "time.sleep(5)\n"
        )
        ok, error = run_generated_code(code, input_path, output_path, timeout=1)
        assert not ok
        assert "timeout after 1s" in error
        assert not os.path.exists(output_path)


class _FakeRouter:
    def route_top1(self, goal, lib, cfg, log_entry=None, task_type=None, task_id=None):
        if log_entry is not None:
            log_entry.append({"task_id": task_id, "routed_id": "r001",
                              "gt_task_type": task_type, "source": "llm"})
        return "r001"


class _FakeLib:
    def __init__(self):
        self.ctx_calls = 0

    def context_for(self, rid):
        self.ctx_calls += 1
        return "SB_MAGIC_SKILL"


def _sb_cfg(**over):
    cfg = EvoMoSkillConfig(skillopt_dir=".")
    cfg.bench = "spreadsheetbench"
    cfg.max_api_workers = 2
    cfg.target_max_tokens = 512
    cfg.workers = 2
    cfg.optimizer_max_tokens = 512
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


# ── tests ──────────────────────────────────────────────────────────
def test_bench_sb_flags():
    bench_mod.set_bench("spreadsheetbench")
    assert bench_mod.is_spreadsheetbench() and not bench_mod.is_qa()
    assert bench_mod.env_word() == "SpreadsheetBench"
    bench_mod.set_bench("alfworld")
    assert not bench_mod.is_spreadsheetbench()


def test_prompt_variant_selection():
    from evomoskill.prompts import _CACHE, load_prompt
    _CACHE.clear()
    bench_mod.set_bench("spreadsheetbench")
    sb = load_prompt("teach_rewrite")
    assert "SpreadsheetBench style" in sb and "ALFWorld style" not in sb
    assert '"new_content"' in sb and '"patches"' in sb
    bench_mod.set_bench("alfworld")
    _CACHE.clear()


def test_build_env_placeholder():
    bench_mod.set_bench("spreadsheetbench")
    env = R.build_env_for_items(_items("/nonexistent"), 1, 42)
    assert isinstance(env, R.SWEnvPlaceholder)
    R.close_env(env)
    bench_mod.set_bench("alfworld")


def test_sb_episode_end_to_end():
    bench_mod.set_bench("spreadsheetbench")
    with tempfile.TemporaryDirectory() as root:
        _make_task_dir(root)
        calls: list = []
        skill_seen: list = []
        out_root = os.path.join(root, "out")

        def skill_fn(meta):
            skill_seen.append(dict(meta))
            return "SB_MAGIC_SKILL: write to Sheet1!B1 only."

        res = R.run_spreadsheetbench_batch_with_chatfn(
            _items(root), skill_fn=skill_fn,
            messages_fn=_fake_messages_factory(calls),
            role="student", data_root=root, out_root=out_root,
            max_api_workers=1, max_completion_tokens=256,
            result_ids=["t001"], inject_skill=True, max_turns=3)
        assert len(res) == 1
        r = res[0]
        assert r["hard"] == 1 and r["soft"] == 1.0, r
        assert r["agent_ok"] and r["n_turns"] == 1
        assert r["n_cases"] == 1 and r["n_pass"] == 1
        assert r["task_type"] == "cell_level"
        # skill text reached the system message
        assert any("SB_MAGIC_SKILL" in m[0]["content"] for m in calls)
        assert skill_seen and skill_seen[0]["task_type"] == "cell_level"
        # artifacts written
        assert os.path.exists(os.path.join(
            out_root, "predictions", "t001", "conversation.json"))
        assert os.path.exists(os.path.join(
            out_root, "predictions", "t001", "code.py"))
    bench_mod.set_bench("alfworld")


def test_sb_episode_wrong_code_scores_zero():
    bench_mod.set_bench("spreadsheetbench")
    with tempfile.TemporaryDirectory() as root:
        _make_task_dir(root)
        bad = "```python\nimport openpyxl\nwb = openpyxl.load_workbook(INPUT_PATH)\n" \
              "ws = wb.active\nws['B1'] = 999\nwb.save(OUTPUT_PATH)\n```"
        res = R.run_spreadsheetbench_batch_with_chatfn(
            _items(root), messages_fn=_fake_messages_factory([], bad),
            data_root=root, out_root="", max_api_workers=1, max_turns=2,
            use_eval_feedback=True)  # training lane: wrong cells → feedback retry
        r = res[0]
        assert r["hard"] == 0 and r["soft"] == 0.0, r
        assert "eval-mismatch" in r["fail_reason"]
        assert r["n_turns"] == 2  # wrong cells → eval feedback → retried
    bench_mod.set_bench("alfworld")


def test_sb_episode_save_then_fail_scores_zero():
    bench_mod.set_bench("spreadsheetbench")
    with tempfile.TemporaryDirectory() as root:
        _make_task_dir(root)
        bad = GOOD_CODE.replace(
            "wb.save(OUTPUT_PATH)",
            "wb.save(OUTPUT_PATH)\nraise RuntimeError('failure after save')",
        )
        res = R.run_spreadsheetbench_batch_with_chatfn(
            _items(root), messages_fn=_fake_messages_factory([], bad),
            data_root=root, out_root="", max_api_workers=1, max_turns=1)
        r = res[0]
        assert r["hard"] == 0 and r["soft"] == 0.0, r
        assert r["n_pass"] == 0
        assert "exec-error" in r["fail_reason"]
        assert "failure after save" in r["fail_reason"]
    bench_mod.set_bench("alfworld")


def test_sb_dispatch():
    bench_mod.set_bench("spreadsheetbench")
    with tempfile.TemporaryDirectory() as root:
        _make_task_dir(root)
        orig = R._default_messages_fn_factory
        R._default_messages_fn_factory = (
            lambda role, temperature=None: _fake_messages_factory([]))
        try:
            cfg = _sb_cfg(sb_data_root=root)
            lib, router = _FakeLib(), _FakeRouter()
            res = R.rollout_on_env(R.SWEnvPlaceholder(), _items(root),
                                   library=lib, router=router, cfg=cfg,
                                   out_dir="")
            assert len(res) == 1 and res[0]["hard"] == 1
            assert res[0].get("routed_id") == "r001"
            assert lib.ctx_calls == 1
            out = os.path.join(root, "sr")
            res = R.student_rollout(_items(root), library=lib, router=router,
                                    cfg=cfg, out_dir=out)
            assert len(res) == 1 and res[0]["hard"] == 1
            res_t = R.teacher_rollout(_items(root), cfg=cfg, out_dir=out,
                                      inject_skill=False)
            assert len(res_t) == 1 and res_t[0]["role"] == "teacher"
        finally:
            R._default_messages_fn_factory = orig
    bench_mod.set_bench("alfworld")


def test_eval_normalize_and_buckets():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import eval_evomoskill as EV
    EV._BENCH = "spreadsheetbench"
    assert EV._normalize("cell_level") == "cell_level"
    b = EV._buckets([{"task_type": "cell_level", "hard": 1, "soft": 1.0},
                     {"task_type": "sheet_level", "hard": 0, "soft": 0.5}])
    assert b["cell_level"]["hard_acc"] == 1.0
    assert abs(b["overall"]["soft_acc"] - 0.75) < 1e-6
    EV._BENCH = "alfworld"


def test_eval_load_items_sb():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import eval_evomoskill as EV
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "test"))
    with open(os.path.join(d, "test", "items.json"), "w") as f:
        json.dump([{"id": "x1", "instruction": "instr",
                    "instruction_type": "Sheet-Level Manipulation",
                    "answer_position": "Sheet1!A1", "answer_sheet": "Sheet1",
                    "spreadsheet_path": "spreadsheet/x1"}], f)
    EV._BENCH = "spreadsheetbench"
    items = EV._load_items(d)
    assert items[0]["gamefile"] == "x1"
    assert items[0]["task_type"] == "sheet_level"
    assert items[0]["task_description"] == "instr"
    EV._BENCH = "alfworld"


def test_config_yaml_loads():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import train_evomoskill as TS
    cfg = EvoMoSkillConfig(skillopt_dir=".")
    TS._apply_yaml(os.path.join(ROOT, "configs", "paper", "spreadsheetbench.yaml"), cfg)
    assert cfg.bench == "spreadsheetbench"
    assert cfg.kmax == 4
    assert cfg.num_epochs == 4
    assert cfg.sb_max_turns == 30
    assert cfg.sb_use_eval_feedback is True
    assert cfg.ood_probe is False
    assert abs(cfg.v13_evaltemp - 0.7) < 1e-9
    assert cfg.kmax_bound(80) == 4


def test_teacher_attribution_sb_wording():
    from evomoskill import attribution as A
    from evomoskill import teacher as T
    bench_mod.set_bench("spreadsheetbench")
    assert "SpreadsheetBench" in T._env_spec() and "openpyxl" in T._env_spec()
    assert "INPUT_PATH" in T._review_defect_items()
    assert "SpreadsheetBench" in A._adjudicate_system(False)
    assert "do NOT default to CAPABILITY" in A._adjudicate_system(True)
    bench_mod.set_bench("alfworld")
    assert "ALFWorld" in T._env_spec()


ALL = [
    test_executor_invalidates_stale_output_before_an_attempt,
    test_executor_discards_output_from_failed_attempt,
    test_executor_discards_output_after_timeout,
    test_bench_sb_flags,
    test_prompt_variant_selection,
    test_build_env_placeholder,
    test_sb_episode_end_to_end,
    test_sb_episode_wrong_code_scores_zero,
    test_sb_episode_save_then_fail_scores_zero,
    test_sb_dispatch,
    test_eval_normalize_and_buckets,
    test_eval_load_items_sb,
    test_config_yaml_loads,
    test_teacher_attribution_sb_wording,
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
    print(f"\n═══ test_sb_offline: {npass} PASS / {len(ALL) - npass} FAIL ═══")
    return 0 if npass == len(ALL) else 1


if __name__ == "__main__":
    sys.exit(main())
