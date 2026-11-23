"""Materialize runnable SearchQA splits from the released ID manifest."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import tempfile
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

from evomoskill.data_integrity import items_sha256, load_items, safe_task_id
from evomoskill.library import atomic_write_json, fsync_directory
from evomoskill.release import release_root

PROJECT_ROOT = release_root()
SPLITS = ("train", "val", "test")
REQUIRED_FIELDS = ("question", "context", "answers")
# Verified through the public HF API at /api/datasets/lucadiliello/searchqa.
DEFAULT_SEARCHQA_REVISION = "c1a979068ba118d85467179b704031d113d689cc"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "manifests" / "searchqa",
        help="Directory containing train/val/test ID manifests.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.cwd() / "data" / "searchqa_split",
        help="Directory to write runnable train/val/test splits.",
    )
    parser.add_argument(
        "--dataset",
        default="lucadiliello/searchqa",
        help="Hugging Face dataset repository to load.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Full immutable Hugging Face dataset commit SHA (required for custom datasets).",
    )
    parser.add_argument(
        "--local-data-dir",
        type=Path,
        default=None,
        help="Directory with local SearchQA parquet shards (skips HF download).",
    )
    return parser.parse_args()


def _paths_overlap(left: Path, right: Path) -> bool:
    return left == right or left in right.parents or right in left.parents


def _validate_output_destination(output_dir: Path, *input_dirs: Path | None) -> None:
    if output_dir.is_symlink():
        raise ValueError("SearchQA output directory must not be a symbolic link")
    for input_dir in input_dirs:
        if input_dir is not None and any(
                _paths_overlap(candidate, input_dir.resolve())
                for candidate in (output_dir, output_dir.resolve())):
            raise ValueError(
                "SearchQA output directory must not equal or contain its inputs: "
                f"{output_dir} and {input_dir}")
    if output_dir.exists():
        if not output_dir.is_dir():
            raise FileExistsError(f"SearchQA output path is not a directory: {output_dir}")
        if any(output_dir.iterdir()):
            raise FileExistsError(
                "SearchQA output generations are immutable; choose a new or empty "
                f"directory instead of replacing {output_dir}")


def load_manifest_ids(manifest_dir: Path) -> dict[str, list[str]]:
    split_ids = {}
    owners: dict[str, str] = {}
    for split in SPLITS:
        items = load_items(str(manifest_dir), split)
        ids = [safe_task_id(item["id"]) for item in items]
        seen: set[str] = set()
        duplicates = []
        for item_id in ids:
            if item_id in seen and item_id not in duplicates:
                duplicates.append(item_id)
            seen.add(item_id)
        if duplicates:
            raise ValueError(
                f"duplicate IDs within SearchQA {split} manifest: {duplicates[:5]}")
        overlap = sorted(set(ids) & owners.keys())
        if overlap:
            raise ValueError(
                f"SearchQA split overlap between {split} and "
                f"{owners[overlap[0]]}: {overlap[:5]}")
        owners.update({item_id: split for item_id in ids})
        split_ids[split] = ids
    return split_ids


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parquet_sha256(shards_by_split: Mapping[str, list[Path]]) -> dict[str, str]:
    return {
        f"{split}/{path.name}": _sha256_file(path)
        for split, shards in shards_by_split.items() for path in shards
    }


def _publish_staging_directory(staging_dir: Path, output_dir: Path) -> None:
    """Publish a complete generation without displacing an existing one."""
    _validate_output_destination(output_dir)
    if output_dir.exists():
        output_dir.rmdir()
    os.replace(staging_dir, output_dir)
    fsync_directory(str(output_dir.parent))


def _iter_dataset_rows(dataset: Mapping[str, Iterable[dict]]) -> Iterable[dict]:
    for source_split in dataset.values():
        yield from source_split


def _normalize_row(row: dict) -> dict:
    try:
        key = str(row["key"])
    except KeyError as exc:
        raise ValueError("SearchQA source row is missing required field: key") from exc

    missing = [field for field in REQUIRED_FIELDS if field not in row]
    if missing:
        raise ValueError(f"SearchQA source row {key!r} is missing required fields: {', '.join(missing)}")

    return {
        "id": key,
        "question": row["question"],
        "context": row["context"],
        "answers": row["answers"],
    }


def materialize_searchqa_splits(
    manifest_dir: Path,
    output_dir: Path,
    dataset: Mapping[str, Iterable[dict]],
    *,
    dataset_name: str,
    source_revision: str | None = None,
    source_files: dict[str, str] | None = None,
    validate_sources: Callable[[], None] | None = None,
) -> dict[str, int]:
    """Write runnable SearchQA train/val/test splits from a source dataset."""
    manifest_dir = manifest_dir.resolve()
    output_dir = Path(os.path.abspath(os.path.expanduser(output_dir)))
    _validate_output_destination(output_dir, manifest_dir)
    split_ids = load_manifest_ids(manifest_dir)
    wanted_ids = {item_id for ids in split_ids.values() for item_id in ids}

    selected: dict[str, dict] = {}
    duplicate_ids: set[str] = set()
    for row in _iter_dataset_rows(dataset):
        key = str(row.get("key", ""))
        if key not in wanted_ids:
            continue
        if key in selected:
            duplicate_ids.add(key)
            continue
        selected[key] = _normalize_row(row)

    if duplicate_ids:
        preview = ", ".join(sorted(duplicate_ids)[:5])
        raise ValueError(f"SearchQA source dataset contains duplicate manifest IDs. First IDs: {preview}")

    missing = sorted(wanted_ids - selected.keys())
    if missing:
        preview = ", ".join(missing[:5])
        raise RuntimeError(f"SearchQA source dataset is missing {len(missing)} manifest IDs. First IDs: {preview}")
    if validate_sources is not None:
        validate_sources()

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
            prefix=f".{output_dir.name}.staging-", dir=output_dir.parent) as temp_dir:
        staging_dir = Path(temp_dir) / "output"
        staging_dir.mkdir()
        counts = {}
        split_hashes = {}
        for split, ids in split_ids.items():
            items = [selected[item_id] for item_id in ids]
            split_dir = staging_dir / split
            split_dir.mkdir()
            atomic_write_json(str(split_dir / "items.json"), items)
            counts[split] = len(items)
            split_hashes[split] = items_sha256(items)

        manifest = {
            "source_manifest_dir": str(manifest_dir),
            "source_dataset": dataset_name,
            "source_revision": source_revision,
            "source_files_sha256": source_files or {},
            "counts": counts,
            "split_sha256": split_hashes,
            "item_fields": ["id", *REQUIRED_FIELDS],
        }
        atomic_write_json(str(staging_dir / "split_manifest.json"), manifest)

        _publish_staging_directory(staging_dir, output_dir)

    return counts


def main() -> None:
    args = parse_args()
    output_dir = Path(os.path.abspath(os.path.expanduser(args.output_dir)))
    _validate_output_destination(
        output_dir, args.manifest_dir, args.local_data_dir)
    # Validate every rollout destination ID before importing or downloading a dataset.
    load_manifest_ids(args.manifest_dir)
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency 'datasets'. Install it with:\n"
            "  python -m pip install 'evomoskill[searchqa]'\n"
            "or:\n"
            "  python -m pip install datasets"
        ) from exc

    print(f"Loading {args.dataset}...")
    source_files = {}
    validate_sources = None
    if args.local_data_dir is not None:
        shards_by_split = {
            split: sorted(args.local_data_dir.glob(f"{split}-*.parquet"))
            for split in ("train", "validation", "test")
        }
        data_files = {
            split: [str(path) for path in shards]
            for split, shards in shards_by_split.items() if shards
        }
        if not data_files:
            raise SystemExit(f"No train-*, validation-* or test-* parquet shards under {args.local_data_dir}")
        print(f"Loading local parquet files: {data_files}")
        source_files = _parquet_sha256(shards_by_split)
        dataset = load_dataset(
            "parquet", data_files=data_files, download_mode="force_redownload")
        def validate_sources() -> None:
            current = _parquet_sha256(shards_by_split)
            changed = sorted(
                name for name, digest in source_files.items()
                if current.get(name) != digest
            )
            if changed:
                raise RuntimeError(
                    "Local SearchQA parquet files changed during materialization: "
                    + ", ".join(changed)
                )

        validate_sources()
        source_name = f"local:{args.local_data_dir.name}"
        source_revision = None
    else:
        revision = args.revision
        if revision is None and args.dataset == "lucadiliello/searchqa":
            revision = DEFAULT_SEARCHQA_REVISION
        if not revision or not re.fullmatch(r"[0-9a-fA-F]{40,64}", revision):
            raise SystemExit(
                "Remote SearchQA materialization requires --revision with the full "
                "immutable Hugging Face dataset commit SHA; branch names are not reproducible."
            )
        dataset = load_dataset(args.dataset, revision=revision)
        source_name = args.dataset
        source_revision = revision.lower()
    counts = materialize_searchqa_splits(
        args.manifest_dir,
        args.output_dir,
        dataset,
        dataset_name=source_name,
        source_revision=source_revision,
        source_files=source_files,
        validate_sources=validate_sources,
    )
    print(f"Wrote SearchQA splits to {args.output_dir.resolve()}: {counts}")


if __name__ == "__main__":
    main()
