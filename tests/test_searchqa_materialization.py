"""Offline regression tests for SearchQA split materialization."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "materialize_searchqa", ROOT / "scripts" / "materialize_searchqa.py"
)
materializer = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(materializer)

DEFAULT_IDS = {"train": ["train-1"], "val": ["val-1"], "test": ["test-1"]}


def _write_manifest(root: Path, split_ids: dict[str, list[str]] | None = None) -> None:
    for split, ids in (split_ids or DEFAULT_IDS).items():
        (root / split).mkdir(parents=True, exist_ok=True)
        (root / split / "items.json").write_text(
            json.dumps([{"id": item_id} for item_id in ids]), encoding="utf-8"
        )


def _rows(split_ids: dict[str, list[str]] | None = None, suffix: str = "") -> list[dict]:
    return [
        {
            "key": item_id,
            "question": f"question-{item_id}{suffix}",
            "context": f"context-{item_id}{suffix}",
            "answers": [f"answer-{item_id}{suffix}"],
        }
        for ids in (split_ids or DEFAULT_IDS).values()
        for item_id in ids
    ]


def _install_dataset_loader(monkeypatch: pytest.MonkeyPatch, loader) -> None:
    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=loader))


def _run_main(
    monkeypatch: pytest.MonkeyPatch,
    manifest_dir: Path,
    output_dir: Path,
    *extra_args: str,
) -> None:
    monkeypatch.setattr(sys, "argv", [
        "materialize_searchqa.py",
        "--manifest-dir", str(manifest_dir),
        "--output-dir", str(output_dir),
        *extra_args,
    ])
    materializer.main()


def _tree_contents(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*") if path.is_file()
    }


def test_remote_default_uses_verified_immutable_revision(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest"
    output = tmp_path / "output"
    _write_manifest(manifest)
    calls = []

    def load_dataset(name, *, revision):
        calls.append((name, revision))
        return {"train": _rows()}

    _install_dataset_loader(monkeypatch, load_dataset)
    _run_main(monkeypatch, manifest, output)

    assert materializer.DEFAULT_SEARCHQA_REVISION == (
        "c1a979068ba118d85467179b704031d113d689cc"
    )
    assert re.fullmatch(r"[0-9a-f]{40}", materializer.DEFAULT_SEARCHQA_REVISION)
    assert calls == [("lucadiliello/searchqa", materializer.DEFAULT_SEARCHQA_REVISION)]
    metadata = json.loads((output / "split_manifest.json").read_text(encoding="utf-8"))
    assert metadata["source_revision"] == materializer.DEFAULT_SEARCHQA_REVISION
    assert metadata["counts"] == {"train": 1, "val": 1, "test": 1}


def test_remote_explicit_full_sha_override_is_preserved(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest"
    output = tmp_path / "output"
    _write_manifest(manifest)
    calls = []
    override = "ABCDEF0123456789ABCDEF0123456789ABCDEF01"

    def load_dataset(name, *, revision):
        calls.append((name, revision))
        return {"train": _rows()}

    _install_dataset_loader(monkeypatch, load_dataset)
    _run_main(monkeypatch, manifest, output, "--revision", override)

    assert calls == [("lucadiliello/searchqa", override)]
    metadata = json.loads((output / "split_manifest.json").read_text(encoding="utf-8"))
    assert metadata["source_revision"] == override.lower()


@pytest.mark.parametrize("unsafe_id", [
    "", ".", "..", "../escape", "nested/id", r"nested\id", "/absolute", "nul\x00id",
])
def test_unsafe_manifest_ids_fail_before_dataset_loading(
    tmp_path, monkeypatch, unsafe_id
):
    manifest = tmp_path / "manifest"
    output = tmp_path / "output"
    _write_manifest(manifest, {**DEFAULT_IDS, "train": [unsafe_id]})
    calls = []

    def load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("dataset loading must not start for an unsafe ID")

    _install_dataset_loader(monkeypatch, load_dataset)
    with pytest.raises(ValueError, match="safe prediction path component"):
        _run_main(monkeypatch, manifest, output)

    assert not calls
    assert not output.exists()


def test_staging_write_failure_leaves_no_new_generation(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest"
    previous = tmp_path / "previous"
    output = tmp_path / "output"
    _write_manifest(manifest)
    materializer.materialize_searchqa_splits(
        manifest, previous, {"train": _rows()}, dataset_name="original"
    )
    before = _tree_contents(previous)
    real_write = materializer.atomic_write_json

    def fail_manifest_write(path, payload):
        if Path(path).name == "split_manifest.json":
            raise OSError("simulated staging write failure")
        return real_write(path, payload)

    monkeypatch.setattr(materializer, "atomic_write_json", fail_manifest_write)
    with pytest.raises(OSError, match="simulated staging write failure"):
        materializer.materialize_searchqa_splits(
            manifest, output, {"train": _rows(suffix="-new")}, dataset_name="replacement"
        )

    assert _tree_contents(previous) == before
    assert not output.exists()
    assert list(tmp_path.glob(".output.staging-*")) == []


def test_publication_failure_preserves_previous_and_leaves_no_new_generation(
    tmp_path, monkeypatch
):
    manifest = tmp_path / "manifest"
    previous = tmp_path / "previous"
    output = tmp_path / "output"
    _write_manifest(manifest)
    materializer.materialize_searchqa_splits(
        manifest, previous, {"train": _rows()}, dataset_name="original"
    )
    before = _tree_contents(previous)
    real_replace = materializer.os.replace

    def fail_new_generation_rename(source, destination):
        if Path(source).name == "output" and Path(destination) == output:
            raise OSError("simulated publication failure")
        return real_replace(source, destination)

    monkeypatch.setattr(materializer.os, "replace", fail_new_generation_rename)
    with pytest.raises(OSError, match="simulated publication failure"):
        materializer.materialize_searchqa_splits(
            manifest, output, {"train": _rows(suffix="-new")}, dataset_name="replacement"
        )

    assert _tree_contents(previous) == before
    assert not output.exists()
    assert list(tmp_path.glob(".output.staging-*")) == []


def test_nonempty_generation_is_immutable(tmp_path):
    manifest = tmp_path / "manifest"
    output = tmp_path / "output"
    _write_manifest(manifest)
    materializer.materialize_searchqa_splits(
        manifest, output, {"train": _rows()}, dataset_name="original"
    )
    stale = output / "train" / "stale.json"
    stale.write_text("stale", encoding="utf-8")
    before = _tree_contents(output)

    with pytest.raises(FileExistsError, match="generations are immutable"):
        materializer.materialize_searchqa_splits(
            manifest, output, {"train": _rows(suffix="-new")}, dataset_name="replacement"
        )

    assert _tree_contents(output) == before
    replacement = tmp_path / "replacement"
    materializer.materialize_searchqa_splits(
        manifest, replacement, {"train": _rows(suffix="-new")}, dataset_name="replacement"
    )
    metadata = json.loads((replacement / "split_manifest.json").read_text(encoding="utf-8"))
    assert metadata["source_dataset"] == "replacement"


def test_local_parquet_mutation_during_load_fails_and_preserves_output(
    tmp_path, monkeypatch
):
    manifest = tmp_path / "manifest"
    output = tmp_path / "output"
    local_data = tmp_path / "local"
    local_data.mkdir()
    _write_manifest(manifest)
    shard = local_data / "train-00000.parquet"
    shard.write_bytes(b"original parquet bytes")
    calls = []

    def load_dataset(name, *, data_files, download_mode):
        assert download_mode == "force_redownload"
        calls.append((name, data_files))
        shard.write_bytes(b"changed during load")
        return {"train": _rows()}

    _install_dataset_loader(monkeypatch, load_dataset)
    with pytest.raises(RuntimeError, match="parquet files changed during materialization"):
        _run_main(
            monkeypatch, manifest, output, "--local-data-dir", str(local_data)
        )

    assert len(calls) == 1
    assert calls[0][0] == "parquet"
    assert not output.exists()


def test_local_parquet_hashes_describe_verified_unchanged_input(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest"
    output = tmp_path / "output"
    local_data = tmp_path / "local"
    local_data.mkdir()
    _write_manifest(manifest)
    payload = b"stable parquet bytes"
    shard = local_data / "validation-00000.parquet"
    shard.write_bytes(payload)

    def load_dataset(name, *, data_files, download_mode):
        assert name == "parquet"
        assert download_mode == "force_redownload"
        assert data_files == {"validation": [str(shard)]}
        assert shard.read_bytes() == payload
        return {"validation": _rows()}

    _install_dataset_loader(monkeypatch, load_dataset)
    _run_main(monkeypatch, manifest, output, "--local-data-dir", str(local_data))

    metadata = json.loads((output / "split_manifest.json").read_text(encoding="utf-8"))
    assert metadata["source_files_sha256"] == {
        "validation/validation-00000.parquet": hashlib.sha256(payload).hexdigest()
    }
    assert metadata["source_revision"] is None


def test_local_parquet_mutation_during_lazy_consumption_fails_before_publication(
    tmp_path, monkeypatch
):
    manifest = tmp_path / "manifest"
    output = tmp_path / "output"
    local_data = tmp_path / "local"
    local_data.mkdir()
    _write_manifest(manifest)
    shard = local_data / "train-00000.parquet"
    shard.write_bytes(b"original")

    def load_dataset(name, *, data_files, download_mode):
        def rows():
            yield from _rows()
            shard.write_bytes(b"changed after load")
        return {"train": rows()}

    _install_dataset_loader(monkeypatch, load_dataset)
    with pytest.raises(RuntimeError, match="changed during materialization"):
        _run_main(monkeypatch, manifest, output, "--local-data-dir", str(local_data))
    assert not output.exists()


def test_input_output_overlap_and_unpinned_custom_dataset_fail_closed(
    tmp_path, monkeypatch
):
    manifest = tmp_path / "manifest"
    local_data = tmp_path / "local"
    local_data.mkdir()
    _write_manifest(manifest)
    calls = []
    _install_dataset_loader(monkeypatch, lambda *args, **kwargs: calls.append(args))
    with pytest.raises(ValueError, match="must not equal or contain"):
        _run_main(monkeypatch, manifest, local_data,
                  "--local-data-dir", str(local_data))
    with pytest.raises(ValueError, match="must not equal or contain"):
        materializer.materialize_searchqa_splits(
            manifest, manifest / "generated", {"train": _rows()},
            dataset_name="test")
    output_link = tmp_path / "output-link"
    output_link.symlink_to(tmp_path / "target", target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic link"):
        materializer.materialize_searchqa_splits(
            manifest, output_link, {"train": _rows()}, dataset_name="test")
    assert not (tmp_path / "target").exists()
    with pytest.raises(SystemExit, match="requires --revision"):
        _run_main(monkeypatch, manifest, tmp_path / "custom-output",
                  "--dataset", "example/custom")
    assert not calls


def test_source_manifest_integrity_is_checked_before_materialization(tmp_path):
    from evomoskill.data_integrity import items_sha256
    manifest = tmp_path / "manifest"
    _write_manifest(manifest)
    items = [{"id": "train-1"}]
    (manifest / "split_manifest.json").write_text(json.dumps({
        "counts": {"train": 2},
        "split_sha256": {"train": items_sha256(items)},
    }))
    with pytest.raises(ValueError, match="do not match split_manifest"):
        materializer.load_manifest_ids(manifest)
