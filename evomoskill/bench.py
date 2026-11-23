"""EvoMoSkill runtime utilities."""
from __future__ import annotations

_BENCH = "alfworld"


def set_bench(bench: str) -> None:
    global _BENCH
    _BENCH = str(bench or "alfworld").strip().lower() or "alfworld"


def get_bench() -> str:
    return _BENCH


def is_scienceworld() -> bool:
    return _BENCH == "scienceworld"


def is_qa() -> bool:
    """Is qa."""
    return _BENCH == "searchqa"


def is_spreadsheetbench() -> bool:
    """Is spreadsheetbench."""
    return _BENCH == "spreadsheetbench"


_ENV_WORDS = {
    "alfworld": "ALFWorld",
    "scienceworld": "ScienceWorld",
    "searchqa": "SearchQA",
    "spreadsheetbench": "SpreadsheetBench",
}


def env_word() -> str:
    """Bench display name for LLM-facing prompt text."""
    return _ENV_WORDS.get(_BENCH, "ALFWorld")
