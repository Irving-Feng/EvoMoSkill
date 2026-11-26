"""Offline regressions for frozen evaluation configuration and diagnostics."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from evomoskill.config import EvoMoSkillConfig

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "eval_repro", ROOT / "scripts" / "eval_evomoskill.py")
EVAL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EVAL)


def test_run_config_restores_live_backend_including_null_temperature(tmp_path):
    run_config = {
        "target_base_url": "https://target.example/v1",
        "optimizer_base_url": "https://optimizer.example/v1",
        "target_model": "saved-target", "optimizer_model": "saved-optimizer",
        "seed": 123, "max_steps": 17,
        "decoding": {
            "target": {"temperature": None, "max_tokens": 2345,
                       "timeout_seconds": 456, "enable_thinking": True},
            "optimizer": {"temperature": 0.15, "enable_thinking": True},
            "omit_temperature_for": "saved-target",
        },
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(run_config))
    cfg = EvoMoSkillConfig()
    EVAL._apply_run_config_router_subset(cfg, path)
    assert cfg.seed == 123 and cfg.max_steps == 17
    assert cfg.target_base_url == run_config["target_base_url"]
    assert cfg.optimizer_base_url == run_config["optimizer_base_url"]

    from skillopt.model import configure_qwen_chat
    from skillopt.model.qwen_backend import OPTIMIZER_CONFIG, TARGET_CONFIG
    configure_qwen_chat(**EVAL._backend_configuration(
        cfg, cfg.optimizer_base_url, ""))
    assert TARGET_CONFIG.base_url == cfg.target_base_url
    assert TARGET_CONFIG.temperature is None
    assert TARGET_CONFIG.max_tokens == 2345
    assert TARGET_CONFIG.timeout_seconds == 456
    assert TARGET_CONFIG.enable_thinking is True
    assert OPTIMIZER_CONFIG.base_url == cfg.optimizer_base_url
    assert OPTIMIZER_CONFIG.temperature == 0.15
    assert OPTIMIZER_CONFIG.enable_thinking is True


def test_explicit_cli_values_override_saved_run_config(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"seed": 10, "max_steps": 20,
                                "target_max_tokens": 300, "history_length": 4,
                                "target_model": "saved",
                                "target_base_url": "https://saved.example/v1"}))
    cfg = EvoMoSkillConfig()
    EVAL._apply_run_config_router_subset(cfg, path)
    EVAL._apply_explicit_cli_overrides(cfg, SimpleNamespace(
        seed=99, max_steps=2, max_tokens=111, history_length=1,
        target_model="explicit",
        target_base_url="https://explicit.example/v1"))
    assert (cfg.seed, cfg.max_steps, cfg.target_max_tokens) == (99, 2, 111)
    assert cfg.history_length == 1 and cfg.target_model == "explicit"
    assert cfg.target_base_url == "https://explicit.example/v1"


def test_attempt_route_binding_ignores_failed_retry_and_rejects_conflicts():
    original = [{"task_id": "q1", "routed_id": "r-original"}]
    retry = [{"task_id": "q1", "routed_id": "r-retry"}]
    retained = [{"id": "q1", "hard": 0}]
    EVAL._bind_attempt_routes(retained, original, "evomoskill")
    assert retained[0]["routed_id"] == "r-original"
    adopted = [{"id": "q1", "hard": 1}]
    EVAL._bind_attempt_routes(adopted, retry, "evomoskill")
    assert adopted[0]["routed_id"] == "r-retry"
    with pytest.raises(ValueError, match="conflicting route"):
        EVAL._bind_attempt_routes([{"id": "q1"}], original + retry, "evomoskill")


def test_no_skill_oracle_and_qa_section_diagnostics_are_distinct():
    no_skill = [{"id": "q1", "routed_id": "stale"}]
    EVAL._bind_attempt_routes(no_skill, [], "no_skill")
    assert no_skill[0]["routed_id"] is None
    oracle = [{"id": "q1"}]
    EVAL._bind_attempt_routes(
        oracle, [{"task_id": "q1", "routed_id": "r-oracle",
                  "source": "oracle"}], "oracle")
    assert oracle[0]["routed_id"] == "r-oracle"
    section = [{"id": "q1"}]
    EVAL._bind_attempt_routes(
        section, [{"task_id": "q1", "routed_id": None,
                   "section_id": "qa_family", "lane": "qa_family_section"}],
        "evomoskill")
    assert section[0]["routed_id"] is None
    assert section[0]["section_id"] == "qa_family"


def _run_offline_searchqa(tmp_path, monkeypatch, *, run_config=None,
                          extra_argv=()):
    from evomoskill.library import SkillLibrary
    library_dir = tmp_path / "library"
    library = SkillLibrary(str(library_dir), kmax=2)
    library.shared.content = "shared"
    library.save()
    if run_config is not None:
        (library_dir / "config.json").write_text(json.dumps(run_config))
    split = tmp_path / "split"
    (split / "test").mkdir(parents=True)
    (split / "test" / "items.json").write_text(json.dumps([
        {"id": "q1", "question": "question", "context": "context",
         "answers": ["answer"]}]))
    configured = []
    deployments = []
    monkeypatch.setattr("skillopt.model.configure_qwen_chat",
                        lambda **kwargs: configured.append(kwargs))
    monkeypatch.setattr("skillopt.model.set_optimizer_deployment",
                        deployments.append)
    monkeypatch.setattr("skillopt.model.set_target_backend", lambda value: None)
    monkeypatch.setattr("skillopt.model.set_optimizer_backend", lambda value: None)
    monkeypatch.setattr("skillopt.model.set_target_deployment", lambda value: None)

    def fake_rollout(items, *, skill_fn, inject_skill, **kwargs):
        if inject_skill:
            skill_fn({"id": "q1", "task_type": "qa_other",
                      "task_description": "question"})
        return [{"id": "q1", "gamefile": "q1", "task_type": "qa_other",
                 "task_description": "question", "answers": ["answer"],
                 "predicted_answer": "answer", "hard": 1, "soft": 1.0}]

    monkeypatch.setattr("evomoskill.rollout.run_searchqa_batch_with_chatfn",
                        fake_rollout)
    argv = ["eval", "--bench", "searchqa", "--lib_dir", str(library_dir),
            "--out_root", str(tmp_path / "output"), "--unseen_split", str(split),
            "--workers", "1", *extra_argv]
    if run_config is not None:
        argv.append("--load_run_config")
    monkeypatch.setattr(sys, "argv", argv)
    assert EVAL.main() == 0
    return configured, deployments


def test_environment_backend_and_eval_router_override_survive(tmp_path, monkeypatch):
    monkeypatch.setenv("TARGET_QWEN_CHAT_BASE_URL", "https://env-target.example/v1")
    monkeypatch.setenv("TARGET_QWEN_CHAT_TIMEOUT_SECONDS", "61")
    monkeypatch.setenv("TARGET_QWEN_CHAT_ENABLE_THINKING", "true")
    monkeypatch.setenv("TARGET_QWEN_CHAT_MAX_TOKENS", "222")
    monkeypatch.setenv("EVOMOSKILL_EVAL_ROUTER_MODEL", "evaluation-router")
    configured, deployments = _run_offline_searchqa(tmp_path, monkeypatch)
    assert configured[0]["target_base_url"] == "https://env-target.example/v1"
    assert configured[0]["target_timeout_seconds"] == "61"
    assert configured[0]["target_enable_thinking"] is True
    assert configured[0]["target_max_tokens"] == "222"
    assert deployments == ["evaluation-router"]


def test_explicit_optimizer_url_overrides_empty_saved_run_config(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("OPTIMIZER_QWEN_CHAT_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("EVOMOSKILL_OPTIMIZER_BASE_URL",
                       "https://evaluation-router.example/v1")
    monkeypatch.setenv("EVOMOSKILL_EVAL_ROUTER_MODEL", "evaluation-router")
    configured, deployments = _run_offline_searchqa(
        tmp_path, monkeypatch,
        run_config={"optimizer_base_url": "",
                    "optimizer_model": "training-router"})
    assert configured[0]["optimizer_base_url"] == (
        "https://evaluation-router.example/v1")
    assert deployments == ["evaluation-router"]


def test_explicit_student_url_overrides_saved_run_config(tmp_path, monkeypatch):
    configured, _ = _run_offline_searchqa(
        tmp_path, monkeypatch,
        run_config={"target_base_url": "https://saved-student.example/v1"},
        extra_argv=["--target_base_url", "https://explicit-student.example/v1"])
    assert configured[0]["target_base_url"] == (
        "https://explicit-student.example/v1")


def test_run_config_restores_data_roots_but_not_eval_router_override(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("EVOMOSKILL_EVAL_ROUTER_MODEL", "evaluation-router")
    run_config = {
        "optimizer_model": "training-router", "sb_data_root": "~/saved-workbooks",
        "alfworld_data": "~/saved-games", "target_max_tokens": 333,
    }
    configured, deployments = _run_offline_searchqa(
        tmp_path, monkeypatch, run_config=run_config)
    assert deployments == ["evaluation-router"]
    assert configured[0]["target_max_tokens"] == "333"
    assert os.environ["ALFWORLD_DATA"] == os.path.abspath(
        os.path.expanduser("~/saved-games"))
    restored = EvoMoSkillConfig()
    EVAL._apply_run_config_router_subset(
        restored, tmp_path / "library" / "config.json")
    assert restored.sb_data_root == "~/saved-workbooks"


def test_fresh_backend_configuration_clears_previous_temperature(monkeypatch):
    from skillopt.model import configure_qwen_chat
    from skillopt.model.qwen_backend import TARGET_CONFIG
    monkeypatch.setattr(TARGET_CONFIG, "temperature", 0.25)
    cfg = EvoMoSkillConfig()
    configure_qwen_chat(**EVAL._backend_configuration(cfg, "", ""))
    assert TARGET_CONFIG.temperature is None
