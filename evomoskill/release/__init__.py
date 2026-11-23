"""Locate source or wheel-installed EvoMoSkill release resources."""
from __future__ import annotations

from pathlib import Path


def checkout_root() -> Path | None:
    """Return the source-checkout root, or None for a regular wheel install."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").is_file() and \
            (candidate / "configs" / "paper").is_dir() and \
            (candidate / "data" / "manifests").is_dir():
        return candidate
    return None


def release_root() -> Path:
    """Return the root containing configs/, data manifests, and runtime packages."""
    return checkout_root() or Path(__file__).resolve().parent
