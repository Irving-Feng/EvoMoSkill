# Command-line reference

Run these commands from the repository root after installation. Each command accepts `--help`. Training and evaluation call model services. You can check an installation or inspect a saved library offline.

## `evomoskill-train`

Train a library using a benchmark configuration and its training and validation data.

```bash
evomoskill-train --config configs/paper/searchqa.yaml \
  --split_dir data/searchqa_split --out_root outputs/searchqa-full
```

| Option | Meaning |
| --- | --- |
| `--config PATH` | Training YAML. Default is `configs/paper/alfworld.yaml` |
| `--bench NAME` | Override the benchmark named in YAML |
| `--out_root PATH` | Library and training output. Default is `outputs/<benchmark>_<timestamp>` |
| `--split_dir PATH` | Directory containing `train/items.json` and `val/items.json` |
| `--seen_split_dir PATH` | Optional seen-split root |
| `--skillopt_dir PATH` | Root for runtime resources and default data paths |
| `--alfworld_data PATH` | Root of the ALFWorld game files |
| `--smoke` | Apply reduced budgets and use up to 24 training items |
| `--num_epochs N`, `--batch_size N` | Epoch count and training batch size |
| `--workers N` | Environment workers for discovery rollouts |
| `--max_api_workers N` | Model-call concurrency. Also sets analyst workers |
| `--gate_tasks N`, `--anchor_tasks N` | Number of tasks per candidate check and number of anchor tasks |
| `--discovery_budget N`, `--q_channels N` | Discovery budget and candidate channel count |
| `--teacher_mode MODE`, `--router_mode MODE` | Teacher and routing modes |

A nonzero numeric override or nonempty mode takes precedence over its YAML or smoke setting. Explicit `--workers` and `--max_api_workers` also take precedence over the corresponding environment variables. If the trainer cannot load a validation split, it warns and samples a validation partition from training every epoch. Supply a readable `val/items.json` to use the fixed validation protocol. [Configuration precedence](../guide/configuration.md)

SearchQA defaults to `data/searchqa_split`. The other benchmarks use `data/manifests/<benchmark>`. For seen splits, ALFWorld and ScienceWorld use `data/manifests/alfworld_seen` and `data/manifests/scienceworld_seen`. [Data setup](../guide/data.md)

## `evomoskill-eval`

Evaluate the selected library on `test/items.json` and write the scores to a separate directory.

```bash
evomoskill-eval --bench searchqa --lib_dir outputs/searchqa-full \
  --load_run_config --unseen_split data/searchqa_split \
  --out_root outputs/searchqa-eval --max_steps 1 --max_tokens 16384
```

| Option | Meaning |
| --- | --- |
| `--bench NAME` | `alfworld` (default), `scienceworld`, `searchqa` or `spreadsheetbench` |
| `--lib_dir PATH` | Required directory containing the saved library |
| `--out_root PATH` | Output directory. Default is `outputs/eval_<library-name>`. SpreadsheetBench requires a new or empty directory |
| `--unseen_split PATH` | Root containing `test/items.json` |
| `--seen_split PATH`, `--skip_unseen` | Add a seen split, or evaluate the supplied seen split alone |
| `--target_model ID` | Student deployment. Overrides the configured student when explicit |
| `--target_base_url URL` | Student endpoint. Overrides the configured endpoint when explicit |
| `--load_run_config` | Restore supported inference, routing, decoding and data settings from `<lib_dir>/config.json` |
| `--conditions LIST` | Evaluation conditions. The library uses `evomoskill` by default |
| `--workers N`, `--history_length N` | Worker count (32) and student history window (2) |
| `--max_steps N`, `--max_tokens N` | Rollout step limit (50) and completion-token limit (16,384) |
| `--seed N`, `--eval_trials N` | Base seed (42) and repeat count (1) |
| `--limit N`, `--stride N` | Subsample for a short check. Striding precedes the item limit |
| `--sb_data_root PATH`, `--alfworld_data PATH` | Workbook root or ALFWorld game root |
| `--skillopt_dir PATH` | Runtime root for default data and adapter paths |
| `--dump_predictions PATH` | Write SearchQA questions, predictions, reference answers and per-item metrics as JSONL |

With `--load_run_config`, the evaluator restores supported model and endpoint settings, decoding and sampling options, the seed, data paths, rollout limits, routing and prompt-injection settings, and library-capacity settings. The file must exist and contain valid JSON. Explicit `--target_base_url`, `--target_model`, `--max_steps`, `--max_tokens`, `--seed`, `--history_length`, `--alfworld_data` and `--sb_data_root` values take precedence over saved values. SpreadsheetBench uses its saved or configured `sb_max_turns`; `--max_steps` does not set its turn limit.

Read `eval_summary.json` for a single trial. For multiple trials, use `eval_summary_trials.json` for aggregates and `eval_trials_detail.json` for individual trials.

## Shell wrappers

```bash
EVOMOSKILL_OUT_ROOT=outputs/searchqa-full bash scripts/run_benchmark.sh searchqa
EVOMOSKILL_OUT_ROOT=outputs/searchqa-eval \
  bash scripts/eval_frozen.sh searchqa outputs/searchqa-full --load_run_config
```

The training wrapper selects the benchmark's paper YAML. The evaluation wrapper sets the benchmark's step limit. Both forward additional CLI options. [Wrapper environment variables](environment.md#shell-wrapper-paths-and-budgets)

## `evomoskill-doctor`

```bash
evomoskill-doctor --benchmark searchqa --split-dir data/searchqa_split
```

Use `--benchmark` to check the benchmark's package availability and `--split-dir` to report the three split sizes. `--require-model-config` also checks for the required deployment variables in the process environment. `--json` prints a machine-readable report. A failed check gives a nonzero exit status.

## `evomoskill-inspect`

```bash
evomoskill-inspect outputs/searchqa-full --hashes
```

Pass a library directory containing `library.json` and `shared.md`. The text report includes active experts, routing hits and approximate token counts; `--json` also includes scope descriptions. `--hashes` adds SHA-256 digests for library and skill files.

## `evomoskill-materialize-searchqa`

```bash
evomoskill-materialize-searchqa --output-dir data/searchqa_split
```

| Option | Meaning |
| --- | --- |
| `--manifest-dir PATH` | ID manifests. Default is `data/manifests/searchqa` |
| `--output-dir PATH` | Destination. Default is `data/searchqa_split` |
| `--dataset NAME` | Hugging Face dataset. Default is `lucadiliello/searchqa` |
| `--revision SHA` | Full immutable Hugging Face dataset commit SHA. Required for custom datasets |
| `--local-data-dir PATH` | Read the source Parquet shards from disk |

The source rows need `key`, `question`, `context` and `answers`. The materializer checks the requested IDs for missing or duplicate matches, then writes each split's `items.json` and a `split_manifest.json`.
