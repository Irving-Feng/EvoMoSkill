#!/usr/bin/env python
"""Evaluate a user-supplied EvoMoSkill library on held-out tasks.

The default ``evomoskill`` condition composes the shared skill with at most one
routed expert. Optional ``no_skill`` and ``oracle`` conditions are internal
ablation/routing diagnostics, not comparisons with external methods.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections import defaultdict
from pathlib import Path


def _load_items(split_dir: str) -> list[dict]:
    from evomoskill.data_integrity import assert_disjoint_splits, load_items, safe_task_id
    items = load_items(split_dir, "test")
    if _BENCH == "scienceworld":
        for it in items:
            it.setdefault("gamefile", str(it.get("id") or ""))
    if _BENCH == "searchqa":


        fam_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "evomoskill", "data",
                                "searchqa_family_map.json")
        with open(fam_path, encoding="utf-8") as f:
            fam_map = json.load(f)
        for it in items:
            it.setdefault("gamefile", str(it.get("id") or ""))
            it["task_description"] = str(it.get("question") or "")
            it["task_type"] = fam_map.get(str(it.get("id")), "qa_other")
    if _BENCH == "spreadsheetbench":



        for it in items:
            it.setdefault("gamefile", str(it.get("id") or ""))
            it["task_description"] = str(it.get("instruction") or "")
            _itl = str(it.get("instruction_type") or "").lower()
            it["task_type"] = ("cell_level" if "cell" in _itl
                               else "sheet_level" if "sheet" in _itl
                               else "other")
    for item in items:
        safe_task_id(item.get("id"))
    assert_disjoint_splits((("evaluation", items),))
    return items


_BENCH = "alfworld"

_BACKEND_ENV_KEYS = tuple(
    f"{role}_QWEN_CHAT_{key}"
    for role in ("TARGET", "OPTIMIZER")
    for key in ("BASE_URL", "API_KEY", "MODEL", "MAX_TOKENS",
                "TIMEOUT_SECONDS", "ENABLE_THINKING", "TEMPERATURE")
) + ("QWEN_CHAT_OMIT_TEMPERATURE_FOR",)
_INITIAL_BACKEND_ENV: dict[str, str | None] | None = None
_LAST_BACKEND_ENV: dict[str, str | None] = {}


def _reset_backend_environment() -> None:
    global _INITIAL_BACKEND_ENV, _LAST_BACKEND_ENV
    if _INITIAL_BACKEND_ENV is None:
        _INITIAL_BACKEND_ENV = {key: os.environ.get(key)
                                for key in _BACKEND_ENV_KEYS}
        return
    for key, written in _LAST_BACKEND_ENV.items():
        if os.environ.get(key) != written:
            continue
        original = _INITIAL_BACKEND_ENV.get(key)
        if original is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = original
    _LAST_BACKEND_ENV = {}


def _set_backend_env(key: str, value: object) -> None:
    text = str(value)
    os.environ[key] = text
    _LAST_BACKEND_ENV[key] = text





_EVAL_ROUTER_MODEL = (os.environ.get("EVOMOSKILL_EVAL_ROUTER_MODEL")
                      or os.environ.get("EVOMOSKILL_OPTIMIZER_MODEL") or "gpt-5.6-sol")


def _apply_run_config_router_subset(cfg, path: str | os.PathLike[str]) -> list[str]:
    """Apply evaluation-relevant settings from the selected training run.

    A caller that explicitly requests a run config must never silently fall
    back to dataclass defaults: those defaults can change routing behavior.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(
            f"--load_run_config requires the selected run config: {config_path}"
        )
    with config_path.open(encoding="utf-8") as f:
        run_config = json.load(f)
    applied = []
    for key in (
        "vacuum_fallback", "router_temperature", "router_cache", "router_mode",
        "transform_adjective_guard", "router_allow_abstain",
        "router_min_confidence", "qa_section_inject", "history_length",
        "max_steps", "target_max_tokens", "target_timeout", "enable_thinking",
        "react_format_retries", "sb_max_turns", "target_model",
        "optimizer_model", "optimizer_max_tokens", "optimizer_timeout",
        "target_base_url", "optimizer_base_url", "seed", "sb_data_root",
        "alfworld_data",
        "detox_skill_text", "sw_step_limit", "sw_max_valid_actions",
        "kmax", "m_birth", "m_gate",
    ):
        if key in run_config and hasattr(cfg, key):
            setattr(cfg, key, run_config[key])
            applied.append(f"{key}={run_config[key]}")
    for role in ("target", "optimizer"):
        decoding = (run_config.get("decoding") or {}).get(role) or {}
        for key, env_key in (("temperature", "TEMPERATURE"),
                             ("max_tokens", "MAX_TOKENS"),
                             ("enable_thinking", "ENABLE_THINKING"),
                             ("timeout_seconds", "TIMEOUT_SECONDS")):
            if key in decoding:
                value = decoding[key]
                setattr(cfg, f"{role}_{key}", value)
                setattr(cfg, f"_{role}_{key}_restored", True)
                if key == "enable_thinking":
                    value = str(value).lower()
                # Empty text explicitly restores a JSON-null temperature.
                _set_backend_env(
                    f"{role.upper()}_QWEN_CHAT_{env_key}",
                    "" if value is None else value)
                applied.append(f"decoding.{role}.{key}={value}")
        if "base_url" in decoding:
            setattr(cfg, f"{role}_base_url", decoding["base_url"])
    omit = (run_config.get("decoding") or {}).get("omit_temperature_for")
    if omit is not None:
        _set_backend_env("QWEN_CHAT_OMIT_TEMPERATURE_FOR", omit)
        applied.append(f"decoding.omit_temperature_for={omit}")
    return applied


def _apply_explicit_cli_overrides(cfg, args) -> None:
    for argument, field in (("target_model", "target_model"),
                            ("target_base_url", "target_base_url"),
                            ("max_tokens", "target_max_tokens"),
                            ("max_steps", "max_steps"), ("seed", "seed"),
                            ("history_length", "history_length")):
        value = getattr(args, argument, None)
        if value is not None:
            setattr(cfg, field, value)


def _backend_configuration(cfg, optimizer_base_url: str,
                           optimizer_api_key: str) -> dict:
    return {
        "target_base_url": cfg.target_base_url,
        "target_api_key": os.environ.get("TARGET_QWEN_CHAT_API_KEY") or None,
        "target_max_tokens": str(cfg.target_max_tokens),
        "target_timeout_seconds": str(getattr(cfg, "target_timeout_seconds",
                                              cfg.target_timeout)),
        "target_enable_thinking": getattr(cfg, "target_enable_thinking",
                                         cfg.enable_thinking),
        "target_temperature": (
            "" if getattr(cfg, "target_temperature", None) is None
            else cfg.target_temperature),
        "optimizer_base_url": optimizer_base_url or None,
        "optimizer_api_key": optimizer_api_key or None,
        "optimizer_max_tokens": cfg.optimizer_max_tokens,
        "optimizer_timeout_seconds": getattr(cfg, "optimizer_timeout_seconds",
                                             cfg.optimizer_timeout),
        "optimizer_enable_thinking": getattr(cfg, "optimizer_enable_thinking", False),
        "optimizer_temperature": (
            "" if getattr(cfg, "optimizer_temperature", None) is None
            else cfg.optimizer_temperature),
    }


def _load_repo_env(repo_root: str) -> None:
    env_path = os.environ.get("EVOMOSKILL_ENV_FILE") or os.path.join(repo_root, ".env")
    if not os.path.isfile(env_path):
        return
    with open(env_path, encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            if key.strip() and value.strip():
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _env_defaults(model: str) -> None:
    target_base = os.environ.get("EVOMOSKILL_TARGET_BASE_URL") or "http://localhost:8000/v1"
    target_key = os.environ.get("EVOMOSKILL_TARGET_API_KEY") or ""
    os.environ.setdefault("TARGET_QWEN_CHAT_BASE_URL", target_base)
    os.environ.setdefault("TARGET_QWEN_CHAT_API_KEY", target_key)
    os.environ.setdefault("TARGET_QWEN_CHAT_MODEL", model)
    os.environ.setdefault("TARGET_QWEN_CHAT_MAX_TOKENS", "16384")
    os.environ.setdefault("TARGET_QWEN_CHAT_TIMEOUT_SECONDS", "900")
    os.environ.setdefault("TARGET_QWEN_CHAT_ENABLE_THINKING", "false")


TASK_KEYS = [
    "pick_and_place", "pick_two_obj_and_place", "look_at_obj_in_light",
    "pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep",
    "pick_clean_then_place_in_recep",
]


def _normalize(tt: str) -> str:
    t = (tt or "").strip()
    if _BENCH == "scienceworld":

        return t or "other"
    if _BENCH == "searchqa":

        return t or "qa_other"
    if _BENCH == "spreadsheetbench":

        return t or "other"
    if t == "pick_and_place_simple":
        return "pick_and_place"
    return t if t in TASK_KEYS else "other"


def _buckets(results):
    agg = defaultdict(lambda: {"total": 0, "hard": 0, "soft": 0.0})
    for r in results:
        tt = _normalize(str(r.get("task_type") or "unknown"))
        agg[tt]["total"] += 1
        agg[tt]["hard"] += int(bool(r.get("hard")))
        agg[tt]["soft"] += float(r.get("soft") or 0.0)
        agg["overall"]["total"] += 1
        agg["overall"]["hard"] += int(bool(r.get("hard")))
        agg["overall"]["soft"] += float(r.get("soft") or 0.0)
    out = {k: {"total": v["total"], "hard_acc": round(v["hard"] / v["total"], 4) if v["total"] else 0.0}
           for k, v in agg.items()}
    if _BENCH in ("scienceworld", "searchqa", "spreadsheetbench"):


        for k, v in agg.items():
            out[k]["soft_acc"] = round(v["soft"] / v["total"], 4) if v["total"] else 0.0
    return out


def _dominant_task_type(library, assignments) -> dict[str, str]:
    """Map each routed id → its dominant support task_type."""
    sup = defaultdict(lambda: defaultdict(int))
    for a in assignments:
        rid = a.get("routed_id")
        if rid:
            sup[rid][_normalize(a.get("task_type"))] += 1
    out = {}
    for rid, counts in sup.items():
        out[rid] = max(counts.items(), key=lambda x: x[1])[0] if counts else "other"
    return out


def _prediction_path(template: str, split: str, condition: str,
                     multiple_outputs: bool) -> Path:
    path = Path(template).expanduser().resolve()
    if not multiple_outputs:
        return path
    suffix = path.suffix or ".jsonl"
    stem = path.name[:-len(path.suffix)] if path.suffix else path.name
    return path.with_name(f"{stem}_{split}_{condition}{suffix}")


def _bind_attempt_routes(results: list[dict], entries: list[dict],
                         condition: str) -> list[dict]:
    """Attach and return only routes from the attempt whose result was adopted."""
    if condition == "no_skill":
        for result in results:
            result["routed_id"] = None
        return []
    entries_by_task: dict[str, list[dict]] = defaultdict(list)
    for entry in entries:
        entries_by_task[str(entry.get("task_id") or "")].append(entry)
    adopted_entries = []
    for result in results:
        task_ids = {str(value) for value in
                    (result.get("id"), result.get("gamefile")) if value}
        matches = [entry for task_id in task_ids
                   for entry in entries_by_task.get(task_id, [])]
        decisions = {(entry.get("routed_id"), entry.get("section_id"))
                     for entry in matches}
        if len(decisions) > 1:
            raise ValueError(
                f"conflicting route decisions within one attempt for {sorted(task_ids)}")
        if decisions:
            routed_id, section_id = next(iter(decisions))
            result["routed_id"] = routed_id
            if section_id:
                result["section_id"] = section_id
            adopted_entries.append(matches[0])
    return adopted_entries


def _prepare_output_root(bench: str, out_root: str) -> None:
    """Prevent SpreadsheetBench from scoring workbooks left by another run."""
    if bench == "spreadsheetbench" and os.path.isdir(out_root):
        with os.scandir(out_root) as entries:
            if any(entries):
                raise FileExistsError(
                    "SpreadsheetBench evaluation requires a fresh or empty --out_root; "
                    f"refusing to reuse {out_root}. Choose a new directory or move the "
                    "previous results elsewhere."
                )
    os.makedirs(out_root, exist_ok=True)


def main() -> int:
    _reset_backend_environment()
    from evomoskill.release import checkout_root, release_root

    repo_root = str(release_root())
    _load_repo_env(str(checkout_root() or Path.cwd()))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skillopt_dir", default=repo_root,
                    help="Runtime/data root (default: repository root)")
    ap.add_argument("--lib_dir", required=True, help="EvoMoSkill library directory with library.json")
    ap.add_argument("--out_root", default="",
                    help="Evaluation output directory (default: ./outputs/eval_<library-name>; "
                         "SpreadsheetBench requires a fresh/empty directory; library stays read-only)")
    ap.add_argument("--unseen_split", default="",
                    help="Split root containing test/items.json (default: <runtime root>/data/<benchmark>)")
    ap.add_argument("--seen_split", default="")
    ap.add_argument("--alfworld_data", default=None)
    ap.add_argument("--conditions", default="evomoskill",
                    help="Comma-separated internal conditions: evomoskill (default), "
                         "no_skill (ablation), oracle (routing diagnostic).")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--max_tokens", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--history_length", type=int, default=None,
                    help="Student memory window (default: run config or 2).")
    ap.add_argument("--skip_unseen", action="store_true",
                    help="Evaluate only the seen split.")
    ap.add_argument("--eval_trials", type=int, default=1,
                    help="Repeat each condition with different environment seeds. "
                         "Values above one write trial summaries and per-task win counts; "
                         "one trial writes only eval_summary.json.")
    ap.add_argument("--target_model", default=None)
    ap.add_argument("--target_base_url", default=None,
                    help="Explicit student endpoint; overrides a loaded run config.")
    ap.add_argument("--bench", default="alfworld",
                    choices=["alfworld", "scienceworld", "searchqa",
                             "spreadsheetbench"],
                    help="Benchmark adapter and metrics to use.")
    ap.add_argument("--sb_data_root", default=None,
                    help="SpreadsheetBench workbook root "
                         "(default: <runtime root>/data/spreadsheetbench).")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1,
                    help="Uniformly subsample items with items[::stride].")
    ap.add_argument("--load_run_config", action="store_true",
                    help="Load inference and routing settings from the selected run's config.json "
                         "instead of dataclass defaults.")
    ap.add_argument("--dump_predictions", default="",
                    help="Optional JSONL path for per-item predictions and offline error analysis.")
    args = ap.parse_args()

    global _BENCH, _EVAL_ROUTER_MODEL
    _BENCH = args.bench
    _EVAL_ROUTER_MODEL = (os.environ.get("EVOMOSKILL_EVAL_ROUTER_MODEL")
                          or os.environ.get("EVOMOSKILL_OPTIMIZER_MODEL") or "gpt-5.6-sol")
    from evomoskill.bench import set_bench
    set_bench(args.bench)

    args.skillopt_dir = os.path.abspath(args.skillopt_dir)
    if not args.unseen_split:
        if args.bench == "searchqa":
            args.unseen_split = os.path.join(os.getcwd(), "data", "searchqa_split")
        else:
            split_name = {
                "scienceworld": os.path.join("manifests", "scienceworld"),
                "spreadsheetbench": os.path.join("manifests", "spreadsheetbench"),
            }.get(args.bench, os.path.join("manifests", "alfworld"))
            args.unseen_split = os.path.join(args.skillopt_dir, "data", split_name)
    if not os.path.isfile(os.path.join(args.lib_dir, "library.json")):
        print(f"ERROR: library.json not found in {args.lib_dir}", file=sys.stderr)
        return 2
    if not args.skip_unseen and not os.path.isfile(
            os.path.join(args.unseen_split, "test", "items.json")):
        print(f"ERROR: test items not found: {args.unseen_split}/test/items.json", file=sys.stderr)
        return 2
    if not args.out_root:
        lib_name = os.path.basename(os.path.abspath(args.lib_dir))
        args.out_root = os.path.join(os.getcwd(), "outputs", f"eval_{lib_name}")
    library_root = Path(args.lib_dir).expanduser().resolve()
    output_paths = [("--out_root", Path(args.out_root).expanduser().resolve())]
    if args.dump_predictions:
        output_paths.append(("--dump_predictions",
                             Path(args.dump_predictions).expanduser().resolve()))
    for label, output_path in output_paths:
        if output_path == library_root or library_root in output_path.parents:
            print(f"ERROR: {label} must be outside --lib_dir; evaluation is read-only "
                  f"for the input library: {library_root}", file=sys.stderr)
            return 2
    _prepare_output_root(args.bench, args.out_root)

    from evomoskill.config import EvoMoSkillConfig
    from evomoskill.library import SkillLibrary
    from evomoskill.rollout import build_env_for_items, close_env, run_alfworld_batch_with_chatfn
    from evomoskill.router import Router

    def env_bool(key: str, default: bool = False) -> bool:
        raw = os.environ.get(key)
        return default if raw is None else raw.strip().lower() in {
            "1", "true", "yes", "on"}

    def optional_float(raw: str | None):
        if raw is None:
            return None
        return None if raw.strip().lower() in {
            "", "none", "null", "default"} else float(raw)

    target_temperature_raw = os.environ.get("TARGET_QWEN_CHAT_TEMPERATURE")
    optimizer_temperature_raw = os.environ.get("OPTIMIZER_QWEN_CHAT_TEMPERATURE")
    explicit_optimizer_base_url = (
        os.environ.get("OPTIMIZER_QWEN_CHAT_BASE_URL")
        or os.environ.get("EVOMOSKILL_OPTIMIZER_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL") or "")
    cfg = EvoMoSkillConfig(
        skillopt_dir=args.skillopt_dir,
        target_model=(args.target_model
                      or os.environ.get("TARGET_QWEN_CHAT_MODEL")
                      or os.environ.get("EVOMOSKILL_TARGET_MODEL")
                      or "qwen3-32b"),
        optimizer_model=_EVAL_ROUTER_MODEL,
        target_base_url=(os.environ.get("TARGET_QWEN_CHAT_BASE_URL")
                         or os.environ.get("EVOMOSKILL_TARGET_BASE_URL")
                         or "http://localhost:8000/v1"),
        optimizer_base_url=explicit_optimizer_base_url,
        workers=args.workers, max_api_workers=args.workers,
        target_max_tokens=(args.max_tokens or int(os.environ.get(
            "TARGET_QWEN_CHAT_MAX_TOKENS", "16384"))),
        optimizer_max_tokens=int(os.environ.get(
            "OPTIMIZER_QWEN_CHAT_MAX_TOKENS", "16000")),
        target_timeout=int(float(os.environ.get(
            "TARGET_QWEN_CHAT_TIMEOUT_SECONDS", "900"))),
        optimizer_timeout=int(float(os.environ.get(
            "OPTIMIZER_QWEN_CHAT_TIMEOUT_SECONDS", "900"))),
        enable_thinking=env_bool("TARGET_QWEN_CHAT_ENABLE_THINKING"))
    cfg.optimizer_enable_thinking = env_bool(
        "OPTIMIZER_QWEN_CHAT_ENABLE_THINKING")
    if target_temperature_raw is not None:
        cfg.target_temperature = optional_float(target_temperature_raw)
        cfg._target_temperature_restored = True
    if optimizer_temperature_raw is not None:
        cfg.optimizer_temperature = optional_float(optimizer_temperature_raw)
        cfg._optimizer_temperature_restored = True




    if getattr(args, "load_run_config", False):
        _applied = _apply_run_config_router_subset(
            cfg, os.path.join(args.lib_dir, "config.json")
        )
        print(f"  [eval] loaded run config inference/router subset: "
              f"{', '.join(_applied) or '(none)'}", flush=True)
    # An explicit endpoint belongs to the evaluation router override. In
    # particular, an empty saved endpoint must not silently restore the
    # backend's localhost default when the documented generic env var is used.
    if explicit_optimizer_base_url:
        cfg.optimizer_base_url = explicit_optimizer_base_url
    # Explicit command-line values have the highest precedence.
    _apply_explicit_cli_overrides(cfg, args)
    _EVAL_ROUTER_MODEL = (os.environ.get("EVOMOSKILL_EVAL_ROUTER_MODEL")
                          or cfg.optimizer_model)
    if args.alfworld_data is not None:
        cfg.alfworld_data = args.alfworld_data
    elif not cfg.alfworld_data:
        cfg.alfworld_data = (os.environ.get("ALFWORLD_DATA")
                             or os.path.join(args.skillopt_dir, "data", "alfworld"))
    cfg.alfworld_data = os.path.abspath(os.path.expanduser(cfg.alfworld_data))
    os.environ["ALFWORLD_DATA"] = cfg.alfworld_data
    if args.sb_data_root is not None:
        cfg.sb_data_root = args.sb_data_root
    elif not cfg.sb_data_root:
        cfg.sb_data_root = os.path.join(
            args.skillopt_dir, "data", "spreadsheetbench")
    cfg.sb_data_root = os.path.abspath(os.path.expanduser(cfg.sb_data_root))
    args.sb_data_root = cfg.sb_data_root
    _env_defaults(cfg.target_model)
    _set_backend_env("TARGET_QWEN_CHAT_BASE_URL", cfg.target_base_url)
    _set_backend_env("TARGET_QWEN_CHAT_MODEL", cfg.target_model)
    _set_backend_env("TARGET_QWEN_CHAT_MAX_TOKENS", cfg.target_max_tokens)
    _set_backend_env("TARGET_QWEN_CHAT_TIMEOUT_SECONDS", cfg.target_timeout)
    _set_backend_env("TARGET_QWEN_CHAT_ENABLE_THINKING",
                     str(cfg.enable_thinking).lower())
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
    set_optimizer_deployment(_EVAL_ROUTER_MODEL)
    openai_base = cfg.optimizer_base_url
    openai_key = (os.environ.get("EVOMOSKILL_OPTIMIZER_API_KEY")
                  or os.environ.get("OPENAI_API_KEY") or "")
    configure_qwen_chat(**_backend_configuration(cfg, openai_base, openai_key))
    for _key in _BACKEND_ENV_KEYS:
        _LAST_BACKEND_ENV[_key] = os.environ.get(_key)
    library = SkillLibrary.load_or_init(args.lib_dir, cfg.kmax, cfg.m_birth, cfg.m_gate)

    library.detox_on_inject = bool(getattr(cfg, "detox_skill_text", True))





    if args.bench == "searchqa":
        _qc = dict(library.meta.get("qa_output_contract") or {})
        if _qc.get("slot_first") or _qc.get("checklist"):
            print(f"  [eval] qa_output_contract from library meta: {_qc}",
                  flush=True)




        if library.precedents:
            cfg.qa_precedents = True
            print(f"  [eval] precedents loaded: "
                  f"{ {f: len(c) for f, c in library.precedents.items()} }",
                  flush=True)











    swept = [r.id for r in list(library.active)
             if r.routing_hits == 0 and not getattr(r, "ab_verified", False)]
    dom = _dominant_task_type(library, library.assignments)
    print(f"\nLoaded library: K={library.K}  shared_tok={library.shared_tokens()}  "
          f"dominant_types={dom}", flush=True)

    splits = [] if getattr(args, "skip_unseen", False) else \
            [("unseen", args.unseen_split)]
    if args.seen_split:
        splits.append(("seen", args.seen_split))

    conds = list(dict.fromkeys(
        c.strip() for c in args.conditions.split(",") if c.strip()))
    allowed_conditions = {"evomoskill", "no_skill", "oracle"}
    unknown_conditions = sorted(set(conds) - allowed_conditions)
    if unknown_conditions:
        print(f"ERROR: unsupported conditions: {', '.join(unknown_conditions)}; "
              "choose evomoskill, no_skill, or oracle", file=sys.stderr)
        return 2
    summary = {}




    n_trials = max(1, int(args.eval_trials))
    per_task_trials: dict = defaultdict(dict)

    def run_cond(name, items, skill_fn, inject_skill, skill_content="", seed_offset=0,
                 route_log=None, condition="evomoskill"):
        route_log = route_log if route_log is not None else []
        n = len(items)
        out_dir = os.path.join(args.out_root, f"eval_{name}")
        os.makedirs(out_dir, exist_ok=True)
        results = []
        adopted_rlog = []
        chunk = max(1, min(args.workers, n))




        if args.bench == "searchqa" and os.environ.get("EVOMOSKILL_EVAL_NOCHUNK") == "1":
            chunk = max(1, n)
        for start in range(0, n, chunk):
            sub = items[start:start + chunk]
            cs = len(sub)
            rids = [str(it["id"]) for it in sub]
            attempt_start = len(route_log)
            if args.bench == "spreadsheetbench":


                from evomoskill.rollout import run_spreadsheetbench_batch_with_chatfn
                res = run_spreadsheetbench_batch_with_chatfn(
                    sub, skill_fn=skill_fn, skill_content=skill_content,
                    role="student", inject_skill=inject_skill,
                    data_root=args.sb_data_root,
                    out_root=os.path.join(out_dir, f"chunk_{start}"),
                    max_api_workers=min(args.workers, cs),
                    max_completion_tokens=cfg.target_max_tokens, result_ids=rids,
                    max_turns=int(getattr(cfg, "sb_max_turns", 30)),
                    use_eval_feedback=False)





                retry_ids = []
                for r in res:
                    tid = str(r.get("id") or "")
                    cdp = os.path.join(out_dir, f"chunk_{start}",
                                       "predictions", tid)
                    if not os.path.exists(os.path.join(cdp, "code.py")):
                        retry_ids.append(tid)
                if retry_ids:
                    print(f"    [sb phantom retry] {len(retry_ids)} tasks "
                          f"with no code.py — one retry", flush=True)
                    sub2 = [it for it in sub
                            if str(it.get("id")) in set(retry_ids)]
                    retry_start = len(route_log)
                    res2 = run_spreadsheetbench_batch_with_chatfn(
                        sub2, skill_fn=skill_fn, skill_content=skill_content,
                        role="student", inject_skill=inject_skill,
                        data_root=args.sb_data_root,
                        out_root=os.path.join(out_dir,
                                              f"chunk_{start}_retry"),
                        max_api_workers=min(args.workers, len(sub2)),
                        max_completion_tokens=cfg.target_max_tokens,
                        result_ids=retry_ids,
                        max_turns=int(getattr(cfg, "sb_max_turns", 30)),
                        use_eval_feedback=False)
                    fixed = {str(r.get("id")): r for r in res2
                             if os.path.exists(os.path.join(
                                 out_dir, f"chunk_{start}_retry",
                                 "predictions", str(r.get("id")), "code.py"))}
                    adopted = {str(r.get("id")): r for r in fixed.values()}
                    adopted_rlog.extend(_bind_attempt_routes(
                        list(adopted.values()), route_log[retry_start:], condition))
                    retained = [r for r in res if str(r.get("id")) not in adopted]
                    adopted_rlog.extend(_bind_attempt_routes(
                        retained, route_log[attempt_start:retry_start], condition))
                    res = [adopted.get(str(r.get("id")), r) for r in res]
                else:
                    adopted_rlog.extend(_bind_attempt_routes(
                        res, route_log[attempt_start:], condition))
            elif args.bench == "searchqa":

                from evomoskill.rollout import run_searchqa_batch_with_chatfn
                res = run_searchqa_batch_with_chatfn(
                    sub, skill_fn=skill_fn, skill_content=skill_content,
                    role="student", inject_skill=inject_skill,
                    out_root=os.path.join(out_dir, f"chunk_{start}"),
                    max_api_workers=min(args.workers, cs),
                    max_completion_tokens=cfg.target_max_tokens, result_ids=rids,
                    qa_contract=_qc)
            elif args.bench == "scienceworld":
                from evomoskill.rollout import run_scienceworld_batch_with_chatfn
                res = run_scienceworld_batch_with_chatfn(
                    sub, skill_fn=skill_fn, skill_content=skill_content,
                    role="student", inject_skill=inject_skill,
                    max_steps=cfg.max_steps,
                    out_root=os.path.join(out_dir, f"chunk_{start}"),
                    max_api_workers=min(args.workers, cs),
                    max_completion_tokens=cfg.target_max_tokens, result_ids=rids,
                    react_format_retries=int(getattr(cfg, "react_format_retries", 0) or 0),
                    history_length=int(cfg.history_length),
                    step_limit=int(getattr(cfg, "sw_step_limit", 100)),
                    max_valid=int(getattr(cfg, "sw_max_valid_actions", 20)))
            else:
                env = build_env_for_items(sub, cs, cfg.seed + seed_offset + start,
                                          history_length=int(cfg.history_length))
                try:
                    res = run_alfworld_batch_with_chatfn(
                        env, skill_fn=skill_fn, skill_content=skill_content,
                        role="student", inject_skill=inject_skill, max_steps=cfg.max_steps,
                        out_root=os.path.join(out_dir, f"chunk_{start}"),
                        max_api_workers=min(args.workers, cs),
                        max_completion_tokens=cfg.target_max_tokens, result_ids=rids,
                        react_format_retries=int(getattr(cfg, "react_format_retries", 0) or 0))
                finally:
                    close_env(env)
            if args.bench != "spreadsheetbench":
                adopted_rlog.extend(_bind_attempt_routes(
                    res, route_log[attempt_start:], condition))
            results.extend(res)
            done = min(start + chunk, n)
            print(f"    [{name}] {done}/{n} wins={sum(int(r['hard']) for r in results)}",
                  flush=True)
        return results, adopted_rlog

    for split_name, split_dir in splits:
        items = _load_items(split_dir)
        if args.stride > 1:
            items = items[::args.stride]
        if args.limit:
            items = items[:args.limit]
        print(f"\n{'='*60}\n  SPLIT: {split_name}  n={len(items)}\n{'='*60}", flush=True)
        summary[split_name] = {}

        for cond in conds:
            name_base = f"{split_name}_{cond}"
            inject = cond != "no_skill"
            trial_res = []
            rlog = []
            for t in range(n_trials):
                # Trials and conditions must not share router counters, cache
                # updates, assignments, or any in-memory library mutation.
                trial_library = (copy.deepcopy(library)
                                 if cond != "no_skill" else library)
                trial_router = Router(cfg, read_only=True) if cond == "evomoskill" else None
                trial_rlog = []
                rjsonl = None
                if cond == "evomoskill":
                    rjsonl = os.path.join(
                        args.out_root,
                        f"eval_{split_name}_routing.jsonl" if n_trials == 1
                        else f"eval_{split_name}_routing_t{t}.jsonl")
                    if os.path.exists(rjsonl):
                        os.remove(rjsonl)
                    trial_router.set_jsonl(rjsonl)
                    qa_sect = bool(_BENCH == "searchqa"
                                   and getattr(cfg, "qa_section_inject", False))

                    def sfn(meta, _lib=trial_library, _router=trial_router,
                            _rlog=trial_rlog, _rjsonl=rjsonl, _qa_sect=qa_sect):
                        if _qa_sect:
                            fam = str(meta.get("task_type") or "")
                            entry = {"task_id": str(meta.get("id")
                                                          or meta.get("gamefile") or ""),
                                     "routed_id": None,
                                     "section_id": fam or None,
                                     "source": "qa_family_section",
                                     "goal": str(meta.get("task_description") or "")[:120],
                                     "lane": "qa_family_section"}
                            _rlog.append(entry)
                            try:
                                with open(_rjsonl, "a", encoding="utf-8") as _jf:
                                    _jf.write(json.dumps(
                                        entry, ensure_ascii=False) + "\n")
                            except OSError:
                                pass
                            return _lib.context_for_qa(fam)
                        goal = str(meta.get("task_description") or "")
                        rid = _router.route_top1(
                            goal, _lib, cfg, log_entry=_rlog,
                            task_type=meta.get("task_type"),
                            task_id=str(meta.get("id") or meta.get("gamefile") or ""))
                        if getattr(cfg, "qa_precedents", False) \
                                and getattr(_lib, "precedents", None):
                            return _lib.context_for_qa_v5(
                                rid, str(meta.get("task_type") or ""))
                        return _lib.context_for(rid)
                elif cond == "oracle":
                    trial_dom = _dominant_task_type(
                        trial_library, trial_library.assignments)

                    def sfn(meta, _lib=trial_library, _dom=trial_dom,
                            _rlog=trial_rlog):
                        tt = _normalize(meta.get("task_type"))
                        rid = next((r.id for r in _lib.active
                                    if _dom.get(r.id) == tt), None)
                        _rlog.append({
                            "task_id": str(meta.get("id")
                                           or meta.get("gamefile") or ""),
                            "routed_id": rid, "source": "oracle",
                            "gt_task_type": str(meta.get("task_type") or "")})
                        return _lib.context_for(rid)
                else:
                    sfn = None

                nm = name_base if n_trials == 1 else f"{name_base}_t{t}"
                current_results, adopted_rlog = run_cond(
                    nm, items, sfn, inject, "", seed_offset=t * 100000,
                    route_log=trial_rlog, condition=cond)
                trial_res.append(current_results)
                if trial_router is not None:
                    trial_router.set_jsonl(None)
                rlog.extend(adopted_rlog)
            if cond == "evomoskill":
                from evomoskill.router import _expert_family
                from evomoskill.sampler import same_family
                tlog = [entry for entry in rlog
                        if entry.get("lane") != "qa_family_section"]
                n_routed = len(tlog)
                n_none = sum(1 for r in tlog if not r.get("routed_id"))
                correct = 0
                families = {}
                for r in tlog:
                    rid = r.get("routed_id")
                    if not rid:
                        continue
                    gt = _normalize(str(r.get("gt_task_type") or ""))
                    if rid not in families:
                        families[rid] = _expert_family(library, rid)
                    ef = families[rid]
                    if gt != "other" and ef and same_family(ef, gt):
                        correct += 1
                by_source = defaultdict(int)
                for r in tlog:
                    by_source[str(r.get("source") or "?")] += 1
                summary[split_name][cond] = {
                    "routing_alignment": round(correct / max(1, n_routed), 4),
                    "routing_none": n_none,
                    "routing_by_source": dict(by_source),
                    "routing_calls": n_routed,
                }
            n = len(trial_res[0]) if trial_res and trial_res[0] else 0
            per_trial_hard = [sum(int(r.get("hard", 0)) for r in res) for res in trial_res]
            accs = [h / n if n else 0.0 for h in per_trial_hard]
            acc = sum(accs) / len(accs) if accs else 0.0
            pooled = [r for res in trial_res for r in res]
            hard = sum(int(r.get("hard", 0)) for r in pooled)
            entry = {"n": n, "hard": round(acc * n, 2), "hard_acc": round(acc, 4),
                     "by_task_type": _buckets(pooled)}

            if os.environ.get("EVOMOSKILL_EVAL_PERTASK"):
                with open(os.path.join(args.out_root, f"eval_{split_name}_{cond}_pertask.jsonl"),
                          "w", encoding="utf-8") as _pf:
                    for _ti, res in enumerate(trial_res):
                        for r in res:
                            _pf.write(json.dumps({
                                "trial": _ti, "id": str(r.get("id")),
                                "task_type": r.get("task_type"),
                                "hard": int(bool(r.get("hard"))),
                                "soft": r.get("soft"),
                                "routed_id": r.get("routed_id")},
                                ensure_ascii=False) + "\n")
            if args.dump_predictions:
                _dp = _prediction_path(
                    args.dump_predictions, split_name, cond,
                    multiple_outputs=len(splits) * len(conds) > 1)
                _dp.parent.mkdir(parents=True, exist_ok=True)
                with _dp.open("w", encoding="utf-8") as _df:
                    for trial_index, trial_results in enumerate(trial_res):
                        for r in trial_results:
                            _df.write(json.dumps({
                                "trial": trial_index,
                                "split": split_name,
                                "condition": cond,
                                "id": str(r.get("id")),
                                "task_type": str(r.get("task_type") or ""),
                                "question": str(r.get("question") or
                                                r.get("task_description") or ""),
                                "gold": list(r.get("answers") or []),
                                "predicted_answer": str(r.get("predicted_answer") or ""),
                                "em": int(r.get("hard", 0)),
                                "f1": float(r.get("soft") or 0.0),
                            }, ensure_ascii=False) + "\n")
                print(f"  predictions dumped to {_dp}", flush=True)
            if _BENCH == "scienceworld":

                soft_all = [float(r.get("soft") or 0.0) for r in pooled]
                per_trial_soft = [
                    (sum(float(r.get("soft") or 0.0) for r in res) / len(res)
                     if res else 0.0)
                    for res in trial_res]
                entry["soft_acc"] = round(sum(per_trial_soft) / len(per_trial_soft), 4) \
                    if per_trial_soft else 0.0
                entry["soft_acc_pooled"] = round(
                    sum(soft_all) / len(soft_all), 4) if soft_all else 0.0
            if n_trials > 1:
                entry["trials"] = per_trial_hard
                entry["hard_acc_min"] = round(min(accs), 4)
                entry["hard_acc_max"] = round(max(accs), 4)
                tw: dict = defaultdict(list)
                for res in trial_res:
                    for r in res:
                        tw[str(r.get("id"))].append(int(r.get("hard", 0)))
                per_task_trials[f"{split_name}/{cond}"] = dict(tw)
            summary[split_name].setdefault(cond, {}).update(entry)
            rng = (f"  range=[{entry['hard_acc_min']:.4f},{entry['hard_acc_max']:.4f}]"
                   if n_trials > 1 else "")
            print(f"  -> {split_name}/{cond}: hard_acc={acc:.4f} ({hard}/{len(pooled)}){rng}",
                  flush=True)

    out = os.path.join(args.out_root,
                       "eval_summary.json" if n_trials == 1 else "eval_summary_trials.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nSummary written to {out}", flush=True)
    if n_trials > 1:
        detail = os.path.join(args.out_root, "eval_trials_detail.json")
        with open(detail, "w", encoding="utf-8") as f:
            json.dump(dict(per_task_trials), f, ensure_ascii=False, indent=1)
        print(f"Per-task trial detail written to {detail}", flush=True)
    print("\n=== FINAL ===")
    for sp, conds_d in summary.items():
        for c, e in conds_d.items():
            print(f"  {sp}/{c}: hard_acc={e.get('hard_acc')}  by_type={e.get('by_task_type', {}).get('overall', {})}")
    if os.environ.get("EVOMOSKILL_EVAL_SAVE_SWEEP") == "1" and swept:
        # This opt-in maintenance operation is deliberately after every score
        # and log has been produced; default evaluation never mutates the input.
        for rid in swept:
            library.retire(rid, int(library.meta.get("epochs_completed", 0)),
                           reason="post-evaluation zero-hit retirement")
        library.save()
        print(f"  [eval] post-eval maintenance retired {swept}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
