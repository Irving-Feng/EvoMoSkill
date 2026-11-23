"""Generic integrity checks for a source checkout without bundled run assets."""
from __future__ import annotations

import importlib.util
import itertools
import json
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evomoskill import sb_v4  # noqa: E402
from evomoskill.config import EvoMoSkillConfig  # noqa: E402
from evomoskill.release import checkout_root  # noqa: E402


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"source_release_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestSourceRelease(unittest.TestCase):
    def test_checkout_root_does_not_require_checkpoints(self):
        root = checkout_root()
        self.assertEqual(root, ROOT)
        self.assertTrue((root / "configs" / "paper").is_dir())
        self.assertTrue((root / "data" / "manifests").is_dir())
        self.assertFalse((root / "ckpt").exists())
        self.assertFalse((root / "checkpoints").exists())

    def test_forbidden_source_assets_are_absent(self):
        forbidden = (
            "assets",
            "checkpoints",
            "ckpt",
            "configs/verified",
            "evomoskill/assets",
            "finished_skills",
            "intermediate_results",
            "result_summaries",
            "results",
        )
        for relative in forbidden:
            with self.subTest(path=relative):
                self.assertFalse((ROOT / relative).exists())

    def test_all_paper_yamls_parse_and_load(self):
        trainer = _load_script("train_evomoskill")
        for bench in ("alfworld", "scienceworld", "searchqa", "spreadsheetbench"):
            with self.subTest(bench=bench):
                path = ROOT / "configs" / "paper" / f"{bench}.yaml"
                with path.open(encoding="utf-8") as f:
                    values = yaml.safe_load(f)
                self.assertIsInstance(values, dict)
                cfg = EvoMoSkillConfig(skillopt_dir=str(ROOT))
                trainer._apply_yaml(str(path), cfg)
                self.assertEqual(cfg.bench, bench)
                if bench == "alfworld":
                    self.assertFalse(cfg.v14_search_priors)
                    self.assertEqual(cfg.v14_search_priors_path, "")
                if bench == "spreadsheetbench":
                    self.assertEqual(cfg.sb_seed_manual, "")
                    self.assertEqual(cfg.sb_template_bank, "")
                    self.assertFalse(cfg.sb_template_proposals)
                    self.assertFalse(cfg.sb_seed_playoff)
                    self.assertEqual(cfg.sb_seed_playoff_manual, "")

    def test_training_uses_optimizer_deployment_from_env_file(self):
        trainer = _load_script("train_evomoskill")
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "EVOMOSKILL_OPTIMIZER_MODEL=demo-teacher\n"
                "EVOMOSKILL_OPTIMIZER_BASE_URL=http://localhost:8001/v1\n"
            )
            stack.enter_context(mock.patch.dict(os.environ, {
                "EVOMOSKILL_ENV_FILE": str(env_path),
            }, clear=True))
            stack.enter_context(mock.patch.object(sys, "argv", [
                "evomoskill-train", "--config", str(ROOT / "configs/paper/alfworld.yaml"),
                "--out_root", tmp,
            ]))
            for name in ("set_target_backend", "set_optimizer_backend",
                         "set_target_deployment", "configure_qwen_chat"):
                stack.enter_context(mock.patch("skillopt.model." + name))
            deployment = stack.enter_context(mock.patch("skillopt.model.set_optimizer_deployment"))
            runtime = stack.enter_context(mock.patch("evomoskill.trainer.EvoMoSkillTrainer"))
            runtime.return_value.train.return_value = {}
            self.assertEqual(trainer.main(), 0)
            deployment.assert_called_once_with("demo-teacher")
            self.assertEqual(runtime.call_args.args[0].optimizer_model, "demo-teacher")

    def test_local_searchqa_materialization_reads_all_shards(self):
        materializer = _load_script("materialize_searchqa")
        with tempfile.TemporaryDirectory() as tmp:
            shards = [Path(tmp) / f"train-{i:05}.parquet" for i in range(2)]
            for shard in shards:
                shard.touch()
            datasets = mock.Mock()
            args = ["materialize", "--local-data-dir", tmp,
                    "--output-dir", str(Path(tmp).parent / "materialized")]
            with mock.patch.dict(sys.modules, {"datasets": datasets}), \
                    mock.patch.object(sys, "argv", args), \
                    mock.patch.object(materializer, "materialize_searchqa_splits"):
                materializer.main()
            datasets.load_dataset.assert_called_once_with(
                "parquet", data_files={"train": list(map(str, shards))},
                download_mode="force_redownload",
            )

    def test_manifest_episode_ids_are_unique_and_disjoint(self):
        manifest_root = ROOT / "data" / "manifests"
        benchmarks = sorted(p for p in manifest_root.iterdir() if p.is_dir())
        self.assertTrue(benchmarks)
        for benchmark in benchmarks:
            split_ids = {}
            for split in ("train", "val", "test"):
                path = benchmark / split / "items.json"
                if not path.is_file():
                    continue
                with path.open(encoding="utf-8") as f:
                    items = json.load(f)
                self.assertIsInstance(items, list)
                ids = [str(item["id"]) for item in items]
                with self.subTest(benchmark=benchmark.name, split=split):
                    self.assertEqual(len(ids), len(set(ids)))
                split_ids[split] = set(ids)
            for left, right in itertools.combinations(split_ids, 2):
                with self.subTest(benchmark=benchmark.name,
                                  splits=(left, right)):
                    self.assertTrue(split_ids[left].isdisjoint(split_ids[right]))

    def test_spreadsheet_output_root_rejects_nonempty_directory(self):
        evaluator = _load_script("eval_evomoskill")
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "predictions"
            output.mkdir()
            (output / "existing.xlsx").write_bytes(b"synthetic")
            with self.assertRaises(FileExistsError):
                evaluator._prepare_output_root("spreadsheetbench", str(output))
            empty = Path(tmp) / "empty"
            evaluator._prepare_output_root("spreadsheetbench", str(empty))
            self.assertTrue(empty.is_dir())

    def test_explicit_seed_and_template_paths_and_cold_start(self):
        primary_text = "# Synthetic seed\n\nReopen and verify saved workbooks.\n"
        alternate_text = "# Alternate synthetic seed\n\nValidate target cells.\n"
        templates = {"templates": [
            {"id": "T1", "skeleton": "ws.cell(row=r, column=c).value = value"},
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            primary = Path(tmp) / "primary.md"
            alternate = Path(tmp) / "alternate.md"
            bank = Path(tmp) / "templates.json"
            primary.write_text(primary_text, encoding="utf-8")
            alternate.write_text(alternate_text, encoding="utf-8")
            bank.write_text(json.dumps(templates), encoding="utf-8")
            cfg = EvoMoSkillConfig(
                sb_seed_manual=str(primary),
                sb_seed_playoff_manual=str(alternate),
                sb_template_bank=str(bank),
            )
            self.assertEqual(sb_v4.load_seed_manual(cfg), primary_text.strip())
            self.assertEqual(
                sb_v4.load_seed_manual(cfg, cfg.sb_seed_playoff_manual),
                alternate_text.strip(),
            )
            loaded_bank = sb_v4.load_template_bank(cfg.sb_template_bank)
            self.assertEqual([entry["id"] for entry in loaded_bank], ["T1"])

        cold = EvoMoSkillConfig()
        self.assertEqual(sb_v4.load_seed_manual(cold), "")
        self.assertEqual(sb_v4.load_template_bank(cold.sb_template_bank), [])

    def test_packaged_alfworld_holdout_supports_custom_splits(self):
        from evomoskill.trainer import EvoMoSkillTrainer

        with tempfile.TemporaryDirectory() as tmp:
            custom_split = Path(tmp) / "custom-split"
            cfg = EvoMoSkillConfig(
                skillopt_dir=str(ROOT),
                split_dir=str(custom_split),
                out_root=str(Path(tmp) / "out"),
                ood_probe=True,
                ood_probe_source="holdout_split",
            )
            trainer = EvoMoSkillTrainer(cfg, [], [])
            holdout = ROOT / "data/manifests/alfworld_skilldelta_holdout/test/items.json"
            expected = json.loads(holdout.read_text(encoding="utf-8"))
            self.assertEqual(len(trainer._ood_probe_pool), len(expected))

    def test_officeqa_custom_search_requires_an_explicit_url(self):
        import os

        from skillopt.envs.officeqa.tool_runtime import custom_search

        with mock.patch.dict(os.environ, {"OFFICEQA_CUSTOM_SEARCH_URL": ""}):
            with self.assertRaisesRegex(ValueError, "URL missing"):
                custom_search("synthetic query")


if __name__ == "__main__":
    unittest.main()
