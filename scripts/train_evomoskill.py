#!/usr/bin/env python
"""Train an EvoMoSkill library on a supported benchmark.

Model roles use OpenAI-compatible endpoints supplied through environment
variables. Benchmark data and outputs live outside the source package.

Usage:
  evomoskill-train --config configs/paper/searchqa.yaml
  python scripts/train_evomoskill.py --config configs/paper/alfworld.yaml --smoke
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from evomoskill.release import checkout_root, release_root

if TYPE_CHECKING:
    from evomoskill.config import EvoMoSkillConfig


def _load_repo_env() -> None:
    """Load the repository-local env file without overriding the process env.

    ``EVOMOSKILL_ENV_FILE`` can select another explicit file. No parent
    directories are searched, and values already present in the environment
    always win.
    """
    env_root = checkout_root() or Path.cwd()
    env_path = os.environ.get("EVOMOSKILL_ENV_FILE") or os.path.join(env_root, ".env")
    if not os.path.isfile(env_path):
        return
    with open(env_path, encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and value:
                os.environ.setdefault(key, value)


def _load_items(split_dir: str, split: str = "train") -> list[dict]:
    path = os.path.join(os.path.abspath(split_dir), split, "items.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _assert_disjoint_train_val(train_items: list[dict], val_items: list[dict]) -> None:
    """Reject exact episode reuse between optimization and model selection."""
    def episode_keys(items: list[dict], split: str) -> set[tuple[str, int] | str]:
        keys = set()
        for item in items:
            if item.get("task") is not None and item.get("variation") is not None:
                key = (str(item["task"]), int(item["variation"]))
            else:
                key = str(item.get("id") or item.get("gamefile") or "")
            if not key:
                raise ValueError(f"{split} item is missing an episode id")
            if key in keys:
                raise ValueError(f"duplicate episode within {split}: {key}")
            keys.add(key)
        return keys

    train_keys = episode_keys(train_items, "train")
    val_keys = episode_keys(val_items, "val")
    overlap = sorted(train_keys & val_keys, key=str)
    if overlap:
        preview = ", ".join(map(str, overlap[:5]))
        raise ValueError(
            f"train/validation episode overlap is forbidden ({len(overlap)} shared): {preview}"
        )


def main() -> int:
    _load_repo_env()
    ap = argparse.ArgumentParser(description=__doc__)
    repo_root = str(release_root())
    ap.add_argument("--config", default=os.path.join(repo_root, "configs", "paper", "alfworld.yaml"))
    ap.add_argument("--skillopt_dir", default=repo_root,
                    help="Runtime/data root (default: repository root; vendored adapters need no separate checkout)")
    ap.add_argument("--out_root", default="")
    ap.add_argument("--split_dir", default="")
    ap.add_argument("--seen_split_dir", default="")
    ap.add_argument("--alfworld_data", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--num_epochs", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0,
                    help="Environment worker count for discovery rollouts.")
    ap.add_argument("--max_api_workers", type=int, default=0,
                    help="Maximum concurrent LLM API requests for rollouts and gates.")
    ap.add_argument("--gate_tasks", type=int, default=0)
    ap.add_argument("--anchor_tasks", type=int, default=0)
    ap.add_argument("--discovery_budget", type=int, default=0)
    ap.add_argument("--q_channels", type=int, default=0)
    ap.add_argument("--teacher_mode", default="")
    ap.add_argument("--router_mode", default="")
    ap.add_argument("--bench", default="",
                    help="alfworld (default) | scienceworld — selects split "
                         "defaults, rollout backend, and prompt variants")
    args = ap.parse_args()

    skillopt_dir = os.path.abspath(args.skillopt_dir)
    from evomoskill.config import EvoMoSkillConfig
    from evomoskill.trainer import EvoMoSkillTrainer


    cfg = EvoMoSkillConfig(skillopt_dir=skillopt_dir)
    if not os.path.isfile(args.config):
        print(f"ERROR: config not found: {args.config}", file=sys.stderr)
        return 2
    _apply_yaml(args.config, cfg)


    if args.out_root:
        cfg.out_root = args.out_root
    if args.split_dir:
        cfg.split_dir = args.split_dir
    if args.seen_split_dir:
        cfg.seen_split_dir = args.seen_split_dir
    if args.alfworld_data:
        cfg.alfworld_data = args.alfworld_data

    if args.smoke:
        cfg.smoke = True
        cfg.num_epochs = 2
        cfg.batch_size = 8
        cfg.discovery_budget = 4
        cfg.q_channels = 1
        cfg.gate_tasks_per_candidate = 2
        cfg.anchor_tasks = 4
        cfg.workers = 8
        cfg.max_api_workers = 8
        cfg.analyst_workers = 8


    if args.num_epochs:
        cfg.num_epochs = args.num_epochs
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.workers:
        cfg.workers = args.workers
    if args.max_api_workers:
        cfg.max_api_workers = args.max_api_workers
        cfg.analyst_workers = args.max_api_workers
    if args.gate_tasks:
        cfg.gate_tasks_per_candidate = args.gate_tasks
    if args.anchor_tasks:
        cfg.anchor_tasks = args.anchor_tasks
    if args.discovery_budget:
        cfg.discovery_budget = args.discovery_budget
    if args.q_channels:
        cfg.q_channels = args.q_channels
    if args.teacher_mode:
        cfg.teacher_mode = args.teacher_mode
    if args.router_mode:
        cfg.router_mode = args.router_mode
    if args.bench:
        cfg.bench = args.bench.strip().lower()


    from evomoskill.bench import set_bench
    set_bench(cfg.bench)
    _is_sw = (cfg.bench == "scienceworld")
    if not cfg.out_root:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        cfg.out_root = os.path.join(os.getcwd(), "outputs", f"{cfg.bench}_{run_id}")






    if os.environ.get("EVOMOSKILL_TARGET_MODEL"):
        cfg.target_model = os.environ["EVOMOSKILL_TARGET_MODEL"]
    if os.environ.get("EVOMOSKILL_TARGET_BASE_URL"):
        cfg.target_base_url = os.environ["EVOMOSKILL_TARGET_BASE_URL"]
    if os.environ.get("EVOMOSKILL_OPTIMIZER_MODEL"):
        cfg.optimizer_model = os.environ["EVOMOSKILL_OPTIMIZER_MODEL"]
    for _f, _e in (("workers", "EVOMOSKILL_WORKERS"),
                   ("max_api_workers", "EVOMOSKILL_API_WORKERS"),
                   ("analyst_workers", "EVOMOSKILL_ANALYST_WORKERS")):
        if os.environ.get(_e):
            setattr(cfg, _f, int(os.environ[_e]))





    if os.environ.get("EVOMOSKILL_TARGET_MAX_TOKENS"):
        cfg.target_max_tokens = int(os.environ["EVOMOSKILL_TARGET_MAX_TOKENS"])

    if not cfg.split_dir:
        if cfg.bench == "searchqa":
            cfg.split_dir = os.path.join(os.getcwd(), "data", "searchqa_split")
        else:
            cfg.split_dir = os.path.join(
                skillopt_dir, "data",
                {"scienceworld": os.path.join("manifests", "scienceworld"),
                 "spreadsheetbench": os.path.join("manifests", "spreadsheetbench")}.get(
                     cfg.bench, os.path.join("manifests", "alfworld")))
    if not cfg.seen_split_dir:
        if cfg.bench == "searchqa":
            cfg.seen_split_dir = os.path.join(os.getcwd(), "data", "searchqa_split")
        else:
            cfg.seen_split_dir = os.path.join(
                skillopt_dir, "data",
                {"scienceworld": os.path.join("manifests", "scienceworld_seen"),
                 "spreadsheetbench": os.path.join("manifests", "spreadsheetbench")}.get(
                     cfg.bench, os.path.join("manifests", "alfworld_seen")))
    if cfg.bench == "spreadsheetbench" and not cfg.sb_data_root:
        cfg.sb_data_root = os.path.join(
            skillopt_dir, "data", "spreadsheetbench")
    if not cfg.alfworld_data:
        cfg.alfworld_data = os.environ.get("ALFWORLD_DATA") or os.path.join(
            skillopt_dir, "data", "alfworld")
    os.environ["ALFWORLD_DATA"] = os.path.abspath(cfg.alfworld_data)


    openai_base = (os.environ.get("EVOMOSKILL_OPTIMIZER_BASE_URL")
                   or os.environ.get("OPENAI_BASE_URL") or cfg.optimizer_base_url)
    openai_key = (os.environ.get("EVOMOSKILL_OPTIMIZER_API_KEY")
                  or os.environ.get("OPENAI_API_KEY") or cfg.optimizer_api_key)
    target_key = os.environ.get("EVOMOSKILL_TARGET_API_KEY") or cfg.target_api_key
    if not openai_base:
        print("ERROR: set EVOMOSKILL_OPTIMIZER_BASE_URL (or OPENAI_BASE_URL).", file=sys.stderr)
        return 2
    if not cfg.target_base_url:
        print("ERROR: set EVOMOSKILL_TARGET_BASE_URL or target_base_url in the config.", file=sys.stderr)
        return 2
    cfg.optimizer_base_url = openai_base
    cfg.optimizer_api_key = openai_key
    cfg.target_api_key = target_key

    os.environ.setdefault("TARGET_QWEN_CHAT_BASE_URL", cfg.target_base_url)
    os.environ.setdefault("TARGET_QWEN_CHAT_API_KEY", target_key or "")
    os.environ.setdefault("TARGET_QWEN_CHAT_MODEL", cfg.target_model)
    os.environ.setdefault("TARGET_QWEN_CHAT_MAX_TOKENS", str(cfg.target_max_tokens))
    os.environ.setdefault("TARGET_QWEN_CHAT_TIMEOUT_SECONDS", str(cfg.target_timeout))
    os.environ.setdefault("TARGET_QWEN_CHAT_ENABLE_THINKING", str(cfg.enable_thinking).lower())
    os.environ.setdefault("OPTIMIZER_QWEN_CHAT_BASE_URL", openai_base)
    os.environ.setdefault("OPTIMIZER_QWEN_CHAT_API_KEY", openai_key)
    os.environ.setdefault("OPTIMIZER_QWEN_CHAT_MODEL", cfg.optimizer_model)
    os.environ.setdefault("OPTIMIZER_QWEN_CHAT_MAX_TOKENS", str(cfg.optimizer_max_tokens))
    os.environ.setdefault("OPTIMIZER_QWEN_CHAT_TIMEOUT_SECONDS", str(cfg.optimizer_timeout))
    os.environ.setdefault("OPTIMIZER_QWEN_CHAT_ENABLE_THINKING", "false")

    from skillopt.model import (
        configure_qwen_chat,
        set_optimizer_backend,
        set_optimizer_deployment,
        set_target_backend,
        set_target_deployment,
    )
    set_target_backend("qwen_chat")
    set_target_deployment(cfg.target_model)
    set_optimizer_backend("qwen_chat")
    set_optimizer_deployment(cfg.optimizer_model)
    configure_qwen_chat(
        target_base_url=cfg.target_base_url,
        target_api_key=cfg.target_api_key or None,
        target_max_tokens=cfg.target_max_tokens,
        target_timeout_seconds=cfg.target_timeout,
        target_enable_thinking=cfg.enable_thinking,
        optimizer_base_url=openai_base,
        optimizer_api_key=openai_key or None,
        optimizer_max_tokens=cfg.optimizer_max_tokens,
        optimizer_timeout_seconds=cfg.optimizer_timeout,
        optimizer_enable_thinking=False,
    )


    train_items = _load_items(cfg.split_dir, "train")
    val_items: list[dict] = []
    val_path = os.path.join(os.path.abspath(cfg.split_dir), "val", "items.json")
    if os.path.exists(val_path):
        try:
            with open(val_path, encoding="utf-8") as f:
                val_items = json.load(f)
        except Exception as e:
            print(f"  [warn] failed to load val split ({e}) — gate falls back to "
                  "per-epoch random train partition", file=sys.stderr)
    if _is_sw:



        for _it in train_items + val_items:
            _it.setdefault("gamefile", str(_it.get("id") or ""))
    if cfg.bench == "searchqa":





        _fam_path = os.environ.get("EVOMOSKILL_SQ_FAMILY_MAP") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "evomoskill", "data",
            "searchqa_family_map.json")
        _fam_map = json.load(open(_fam_path))
        for _it in train_items + val_items:
            _it.setdefault("gamefile", str(_it.get("id") or ""))
            _it["task_description"] = str(_it.get("question") or "")
            _it["task_type"] = _fam_map.get(str(_it.get("id")), "qa_other")
        _fam_n = len({_it["task_type"] for _it in train_items})
        print(f"  [searchqa] families in train: {_fam_n} "
              f"(map={os.path.basename(_fam_path)})", flush=True)
    if cfg.bench == "spreadsheetbench":





        for _it in train_items + val_items:
            _it.setdefault("gamefile", str(_it.get("id") or ""))
            _it["task_description"] = str(_it.get("instruction") or "")
            _itl = str(_it.get("instruction_type") or "").lower()
            _it["task_type"] = ("cell_level" if "cell" in _itl
                                else "sheet_level" if "sheet" in _itl
                                else "other")
        _fam_n = len({_it["task_type"] for _it in train_items})
        print(f"  [spreadsheetbench] families in train: {_fam_n} "
              f"data_root={cfg.sb_data_root}", flush=True)
    _assert_disjoint_train_val(train_items, val_items)
    if cfg.smoke:
        train_items = train_items[:24]

    print(f"  [data] split_dir={cfg.split_dir}  train_items={len(train_items)}  "
          f"val_items={len(val_items)} (gate)", flush=True)

    os.makedirs(cfg.out_root, exist_ok=True)
    with open(os.path.join(cfg.out_root, "config.json"), "w") as f:
        public_config = cfg.to_dict()
        for secret_key in ("target_api_key", "optimizer_api_key"):
            if public_config.get(secret_key):
                public_config[secret_key] = "***REDACTED***"
        json.dump(public_config, f, ensure_ascii=False, indent=2)

    trainer = EvoMoSkillTrainer(cfg, train_items, val_items=val_items)
    summary = trainer.train()
    print(f"\n  [done] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return 0


def _apply_yaml(path: str, cfg: EvoMoSkillConfig) -> None:
    """Load a flat or nested YAML config without silent parser fallback."""
    import yaml
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    _set_from_dict(cfg, data)


def _set_from_dict(cfg, data: dict) -> None:
    for k, v in data.items():
        if isinstance(v, dict):
            _set_from_dict(cfg, v)
        elif hasattr(cfg, k):
            _set_field(cfg, k, v)


def _set_field(cfg, k: str, v) -> None:
    cur = getattr(cfg, k)
    if isinstance(cur, bool):
        setattr(cfg, k, str(v).lower() in ("1", "true", "yes"))
    elif isinstance(cur, int):
        setattr(cfg, k, int(v))
    elif isinstance(cur, float):
        setattr(cfg, k, float(v))
    elif cur is None:


        s = str(v).strip()
        sl = s.lower()
        if sl in ("null", "none", "~", ""):
            setattr(cfg, k, None)
        elif sl in ("true", "false"):
            setattr(cfg, k, sl == "true")
        else:
            try:
                setattr(cfg, k, int(s))
            except ValueError:
                try:
                    setattr(cfg, k, float(s))
                except ValueError:
                    setattr(cfg, k, s)
    elif isinstance(cur, list):




        if isinstance(v, list):
            setattr(cfg, k, [str(x) for x in v])
        else:
            setattr(cfg, k, [s.strip() for s in str(v).split(",") if s.strip()])
    else:
        setattr(cfg, k, str(v))


if __name__ == "__main__":
    sys.exit(main())
