#!/usr/bin/env python
"""Check EvoMoSkill installation, resources, data, and model configuration."""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import sys
from pathlib import Path, PurePosixPath


def _split_counts(root: Path) -> dict:
    counts = {}
    for name in ("train", "val", "test"):
        path = root / name / "items.json"
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                counts[name] = len(payload)
            except (OSError, ValueError) as exc:
                counts[name] = f"ERROR: {type(exc).__name__}"
        else:
            counts[name] = "missing"
    return counts


def _missing_installed_resources() -> list[str]:
    """Check every runtime resource recorded by an installed distribution.

    Wheel ``RECORD`` retains the expected inventory even when a file is later
    deleted. Source/editable installs may not enumerate package files, so the
    explicit core resource checks below remain as a fallback.
    """
    try:
        dist = importlib.metadata.distribution("evomoskill")
    except importlib.metadata.PackageNotFoundError:
        return []
    missing = []
    for member in dist.files or []:
        path = PurePosixPath(str(member))
        if not path.parts or path.parts[0] not in {"evomoskill", "skillopt"}:
            continue
        if path.suffix not in {".json", ".md", ".toml", ".txt", ".yaml"}:
            continue
        if not Path(dist.locate_file(member)).is_file():
            missing.append(str(path))
    return sorted(set(missing))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark", choices=["alfworld", "scienceworld", "searchqa", "spreadsheetbench"])
    ap.add_argument("--split-dir", help="Optional split root containing train/val/test/items.json")
    ap.add_argument("--require-model-config", action="store_true", help="Require endpoint and model variables")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = ap.parse_args()

    from evomoskill.release import release_root

    root = release_root()
    runtime_root = Path(__file__).resolve().parents[1]
    core_modules = ["yaml", "openai", "numpy", "openpyxl", "httpx"]
    optional_modules = {
        "alfworld": ["alfworld", "gymnasium", "omegaconf"],
        "scienceworld": ["scienceworld", "jdk4py"],
        "searchqa": [],
        "spreadsheetbench": [],
    }
    modules = list(core_modules)
    if args.benchmark:
        modules += optional_modules[args.benchmark]
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    resources = [
        "evomoskill/prompts/router_top1.md",
        "evomoskill/data/searchqa_family_map.json",
        "skillopt/envs/alfworld/vendor/config_tw.yaml",
        "skillopt/envs/searchqa/prompts/rollout_system.md",
    ]
    missing_resources = [name for name in resources if not (runtime_root / name).is_file()]
    release_resources = [
        "configs/paper/alfworld.yaml",
        "configs/paper/searchqa.yaml",
        "configs/paper/scienceworld.yaml",
        "configs/paper/spreadsheetbench.yaml",
        "data/manifests/searchqa/test/items.json",
    ]
    missing_resources += [name for name in release_resources if not (root / name).is_file()]
    missing_resources += _missing_installed_resources()
    missing_resources = sorted(set(missing_resources))
    report = {
        "python": sys.version.split()[0],
        "python_supported": sys.version_info >= (3, 10),
        "missing_modules": missing,
        "missing_resources": missing_resources,
    }
    if args.split_dir:
        report["splits"] = _split_counts(Path(args.split_dir).expanduser())
    if args.require_model_config:
        required = [
            "EVOMOSKILL_TARGET_BASE_URL",
            "EVOMOSKILL_TARGET_MODEL",
            "EVOMOSKILL_OPTIMIZER_BASE_URL",
            "EVOMOSKILL_OPTIMIZER_MODEL",
        ]
        standard_fallbacks = {"EVOMOSKILL_OPTIMIZER_BASE_URL": "OPENAI_BASE_URL"}
        report["missing_model_variables"] = [
            name for name in required
            if not (os.environ.get(name) or os.environ.get(standard_fallbacks.get(name, "")))
        ]
    ok = report["python_supported"] and not missing and not missing_resources
    if args.require_model_config:
        ok = ok and not report["missing_model_variables"]
    if "splits" in report:
        ok = ok and all(isinstance(v, int) for v in report["splits"].values())
    report["ok"] = ok
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"EvoMoSkill doctor: {'OK' if ok else 'FAILED'}")
        print(f"Python: {report['python']}")
        print("Missing modules:", ", ".join(missing) or "none")
        print("Missing packaged resources:", ", ".join(missing_resources) or "none")
        if "splits" in report:
            print("Split sizes:", report["splits"])
        if args.require_model_config:
            print("Missing model variables:", ", ".join(report["missing_model_variables"]) or "none")
        print("No model calls were made.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
