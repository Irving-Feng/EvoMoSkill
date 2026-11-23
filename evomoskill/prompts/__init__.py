"""EvoMoSkill runtime utilities."""
from __future__ import annotations

import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_CACHE: dict[str, str] = {}


def load_prompt(name: str) -> str:
    """Load prompt."""
    from ..bench import get_bench
    b = get_bench()
    if b and b != "alfworld":
        variant = f"{name}_{b}"
        if variant not in _CACHE and os.path.exists(os.path.join(_HERE, f"{variant}.md")):
            with open(os.path.join(_HERE, f"{variant}.md"), encoding="utf-8") as f:
                _CACHE[variant] = f.read()
        if variant in _CACHE:
            return _CACHE[variant]
    if name in _CACHE:
        return _CACHE[name]
    path = os.path.join(_HERE, f"{name}.md")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    _CACHE[name] = text
    return text
