"""Build and exercise the public distributions without model calls."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRY_POINTS = {
    "evomoskill-train",
    "evomoskill-eval",
    "evomoskill-inspect",
    "evomoskill-doctor",
    "evomoskill-materialize-searchqa",
}


def test_built_distributions_preserve_runtime_and_testability():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        source = work / "source"
        ignore = shutil.ignore_patterns(
            ".git", ".venv", "build", "dist", "*.egg-info", "__pycache__",
            ".pytest_cache", ".ruff_cache",
        )
        shutil.copytree(ROOT, source, ignore=ignore)
        dist = work / "dist"
        subprocess.run(
            [sys.executable, "-m", "build", "--no-isolation", "--wheel", "--sdist",
             "--outdir", str(dist)],
            cwd=source, check=True, capture_output=True, text=True,
        )
        wheel = next(dist.glob("*.whl"))
        sdist = next(dist.glob("*.tar.gz"))

        configs = {
            str(path.relative_to(source))
            for path in (source / "configs").rglob("*.yaml")
        }
        manifests = {
            str(path.relative_to(source))
            for path in (source / "data" / "manifests").rglob("*.json")
        }
        prompts = {
            str(path.relative_to(source))
            for base in (source / "evomoskill" / "prompts", source / "skillopt")
            for path in base.rglob("*")
            if path.is_file() and path.suffix in {".md", ".yaml"}
        }
        with zipfile.ZipFile(wheel) as archive:
            wheel_files = set(archive.namelist())
        assert "skillopt/envs/alfworld/vendor/LICENSE" in wheel_files
        assert any(path.endswith(".dist-info/licenses/NOTICE") for path in wheel_files)
        assert any(
            path.endswith(".dist-info/licenses/skillopt/envs/alfworld/vendor/LICENSE")
            for path in wheel_files
        )
        for relative in configs | manifests:
            assert f"evomoskill/release/{relative}" in wheel_files
        for relative in prompts:
            assert relative in wheel_files

        with tarfile.open(sdist) as archive:
            sdist_files = set(archive.getnames())
        prefix = sdist.name.removesuffix(".tar.gz")
        assert f"{prefix}/skillopt/envs/alfworld/vendor/LICENSE" in sdist_files
        assert f"{prefix}/NOTICE" in sdist_files
        for path in (source / "tests").glob("*.py"):
            assert f"{prefix}/tests/{path.name}" in sdist_files

        installed = work / "installed"
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps", "--target",
             str(installed), str(wheel)],
            cwd=work, check=True, capture_output=True, text=True,
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = str(installed)
        for name in ("EVOMOSKILL_ENV_FILE", "ALFWORLD_DATA"):
            env.pop(name, None)
        train_count = len(json.loads(
            (source / "data/manifests/alfworld/train/items.json").read_text()
        ))
        val_count = len(json.loads(
            (source / "data/manifests/alfworld/val/items.json").read_text()
        ))
        probe = r"""
import importlib.metadata as metadata
import json
import sys
from evomoskill.config import EvoMoSkillConfig
from evomoskill.release import checkout_root, release_root
from scripts.train_evomoskill import _apply_yaml, _load_items
assert checkout_root() is None
root = release_root()
dist = metadata.distribution("evomoskill")
entries = {ep.name: ep for ep in dist.entry_points}
expected_entries = set(json.loads(sys.argv[1]))
assert expected_entries <= entries.keys()
assert all(callable(entries[name].load()) for name in expected_entries)
cfg = EvoMoSkillConfig(skillopt_dir=str(root))
_apply_yaml(str(root / "configs/paper/alfworld.yaml"), cfg)
counts = [len(_load_items(str(root / "data/manifests/alfworld"), split))
          for split in ("train", "val")]
assert counts == json.loads(sys.argv[2]), counts
"""
        subprocess.run(
            [sys.executable, "-c", probe, json.dumps(sorted(ENTRY_POINTS)),
             json.dumps([train_count, val_count])],
            cwd=work, env=env, check=True, capture_output=True, text=True,
        )
        doctor = subprocess.run(
            [sys.executable, "-m", "scripts.doctor", "--json"],
            cwd=work, env=env, check=True, capture_output=True, text=True,
        )
        assert json.loads(doctor.stdout)["ok"] is True

        (installed / "evomoskill/prompts/aggregator.md").unlink()
        damaged = subprocess.run(
            [sys.executable, "-m", "scripts.doctor", "--json"],
            cwd=work, env=env, capture_output=True, text=True,
        )
        assert damaged.returncode != 0
        assert "evomoskill/prompts/aggregator.md" in json.loads(
            damaged.stdout
        )["missing_resources"]
