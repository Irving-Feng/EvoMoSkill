"""Hermetic tests for opt-in, user-owned training-evidence mining tools."""
from __future__ import annotations

import json

import pytest

from scripts.mine_alfworld_priors import main as mine_alfworld_main
from scripts.mine_alfworld_priors import mine_runs
from scripts.mine_spreadsheet_templates import mine_template_evidence, script_passed

TASK = "json_2.1.1__train__pick_and_place_simple-Pan-None-CounterTop-1__trial_000"


def _alf_conversation(*, reward: float = 1.0,
                      receptacle: str = "countertop") -> list[dict]:
    return [
        {"action": "go to countertop 1", "env_feedback": "You arrive."},
        {"action": f"take pan 1 from {receptacle} 1",
         "env_feedback": "You pick up the pan 1.", "reward": reward},
    ]


def test_alfworld_mining_uses_only_successful_training_episodes(tmp_path):
    run = tmp_path / "run"
    for epoch in (1, 2, 3):
        episode = (run / "epochs" / f"e{epoch:02d}" / "student_rollout" /
                   "predictions" / TASK)
        episode.mkdir(parents=True)
        (episode / "conversation.json").write_text(
            json.dumps(_alf_conversation()), encoding="utf-8")

    teacher = run / "teacher_trajectories"
    teacher.mkdir()
    (teacher / f"{TASK}.json").write_text(json.dumps({
        "won": True, "conversation": _alf_conversation()}), encoding="utf-8")

    for split in ("valid", "test"):
        episode = (run / "epochs" / "e04" / "student_rollout" / "predictions" /
                   TASK.replace("__train__", f"__{split}__"))
        episode.mkdir(parents=True)
        (episode / "conversation.json").write_text(json.dumps(
            _alf_conversation(receptacle="stoveburner")), encoding="utf-8")

    failed = run / "epochs" / "e05" / "student_rollout" / "predictions" / TASK
    failed.mkdir(parents=True)
    (failed / "conversation.json").write_text(json.dumps(
        _alf_conversation(reward=0.0, receptacle="stoveburner")), encoding="utf-8")

    table, stats = mine_runs([str(run)], min_n=3)
    assert table == {"pan": [["countertop", 4]]}
    assert stats["used"] == 4


def test_alfworld_mining_does_not_replace_output_by_default(tmp_path, capsys):
    output = tmp_path / "priors.json"
    output.write_text("user-owned data\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        mine_alfworld_main(["--runs", str(tmp_path / "run"),
                            "--output", str(output)])
    assert output.read_text(encoding="utf-8") == "user-owned data\n"
    assert "already exists" in capsys.readouterr().err


def _spreadsheet_episode(run, epoch: str, leg: str, task: str,
                         marker: str, code: str):
    episode = run / "epochs" / epoch / leg / "predictions" / task
    episode.mkdir(parents=True)
    (episode / "code.py").write_text(code, encoding="utf-8")
    (episode / "conversation.json").write_text(
        json.dumps([{"env_feedback": marker}]), encoding="utf-8")
    return episode / "code.py"


def test_spreadsheet_mining_deduplicates_tasks_and_rejects_gate_scripts(tmp_path):
    run = tmp_path / "run"
    code = (
        'import openpyxl\n'
        'wb = openpyxl.load_workbook("input.xlsx")\n'
        'ws = wb["Input"]\n'
        'ws.append([1, 2])\n'
        'check = openpyxl.load_workbook("output.xlsx", data_only=True)\n'
    )
    for epoch in ("e01", "e02"):
        _spreadsheet_episode(run, epoch, "train_rollout", "task_a",
                             "cases passed: 2 / 2", code)
    _spreadsheet_episode(run, "e01", "gate_rollout", "task_b",
                         "cases passed: 2 / 2", code)
    failed_path = _spreadsheet_episode(
        run, "e01", "train_rollout", "task_c",
        "cases passed: 2 / 2\ncases passed: 0 / 2", code)
    assert not script_passed(str(failed_path))

    reps = tmp_path / "representatives"
    report = tmp_path / "census.md"
    stats = mine_template_evidence([str(run)], str(reps), str(report), workers=2)
    assert stats["scripts"] == 3
    assert stats["passed"] == 2
    assert stats["unique_tasks"] == 1
    assert stats["unique_task_shapes"] == 1
    assert len(list(reps.rglob("*.py"))) == 1
    assert "append_rows+reload_check" in report.read_text(encoding="utf-8")

    with pytest.raises(FileExistsError):
        mine_template_evidence([str(run)], str(reps), str(report), workers=2)
