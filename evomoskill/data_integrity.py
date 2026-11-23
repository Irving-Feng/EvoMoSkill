"""Shared manifest loading and data-role isolation checks."""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping


def items_sha256(items: list[dict]) -> str:
    canonical = json.dumps(items, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def safe_task_id(value) -> str:
    """Require a single portable path component for prediction artifacts."""
    task_id = str(value)
    if (not task_id or task_id in {".", ".."} or os.path.isabs(task_id)
            or any(char in task_id for char in ("/", "\\", "\x00"))):
        raise ValueError(f"task id is not a safe prediction path component: {task_id!r}")
    return task_id


def load_items(split_dir: str, split: str = "train") -> list[dict]:
    """Load a complete split, verify its generation, then apply exclusions."""
    root = os.path.abspath(os.path.expanduser(split_dir))
    path = os.path.join(root, split, "items.json")
    with open(path, encoding="utf-8") as file:
        items = json.load(file)
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError(f"{split} items.json must contain a list of objects")
    manifest_path = os.path.join(root, "split_manifest.json")
    if os.path.isfile(manifest_path):
        with open(manifest_path, encoding="utf-8") as file:
            manifest = json.load(file)
        hashes = manifest.get("split_sha256")
        counts = manifest.get("counts")
        if not isinstance(hashes, dict) or not isinstance(counts, dict):
            raise ValueError("split manifest must declare split_sha256 and counts")
        expected_hash = hashes.get(split)
        expected_count = counts.get(split)
        if not isinstance(expected_hash, str) or not isinstance(expected_count, int):
            raise ValueError(f"split manifest has no integrity record for {split}")
        if expected_count != len(items) or expected_hash != items_sha256(items):
            raise ValueError(
                f"{split} items do not match split_manifest.json; rematerialize "
                "the complete dataset generation instead of mixing split files")
    return [item for item in items if not item.get("official_exclude")]


def _episode_values(value) -> set[str]:
    text = os.path.expanduser(str(value).strip())
    if not text:
        return set()
    # IDs and gamefile paths are aliases for the same episode namespace. ALFWorld
    # relative gamefiles are based at ALFWORLD_DATA, not the process CWD.
    candidates = {text}
    alf_root = os.environ.get("ALFWORLD_DATA")
    if alf_root and not os.path.isabs(text):
        candidates.add(os.path.join(os.path.expanduser(alf_root), text))
    return {os.path.normcase(os.path.normpath(os.path.abspath(candidate)))
            for candidate in candidates}


def episode_keys(item: Mapping, split: str = "split") -> set[tuple[str, ...]]:
    keys: set[tuple[str, ...]] = set()
    for field in ("id", "gamefile"):
        values = (_episode_values(item.get(field))
                  if item.get(field) is not None else set())
        for value in values:
            keys.add(("episode", value))
    if item.get("task") is not None and item.get("variation") is not None:
        try:
            variation = str(int(item["variation"]))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{split} item has a non-integer variation") from exc
        keys.add(("task_variation", str(item["task"]), variation))
    if not keys:
        raise ValueError(f"{split} item is missing an episode id")
    return keys


def assert_disjoint_splits(named_items: Iterable[tuple[str, list[dict]]]) -> None:
    """Reject duplicate episodes within a split and aliases across data roles."""
    owners: dict[tuple[str, ...], str] = {}
    for name, items in named_items:
        seen: set[tuple[str, ...]] = set()
        for item in items:
            keys = episode_keys(item, name)
            duplicate = seen & keys
            if duplicate:
                raise ValueError(f"duplicate episode within {name}: {sorted(duplicate)}")
            overlap = keys & owners.keys()
            if overlap:
                other = owners[next(iter(overlap))]
                raise ValueError(
                    f"{name}/{other} episode overlap is forbidden: "
                    f"{sorted(overlap, key=str)[:5]}")
            seen.update(keys)
        for key in seen:
            owners[key] = name
