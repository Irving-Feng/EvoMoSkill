# CLI reference

Install the package in an isolated Python 3.10+ environment to expose the console commands:

```bash
python -m pip install -e ".[dev]"
evomoskill-doctor
```

Commands can also be invoked through corresponding files in `scripts/`. Paths in examples are relative to the repository root. Training and evaluation make quota-consuming and potentially paid model calls unless explicitly described as offline.

## `evomoskill-train`

Cold-start a share skill, routed experts, and router scopes while keeping the student frozen. No initial library is required.

```bash
evomoskill-train \
  --config configs/paper/searchqa.yaml \
  --split_dir data/searchqa_split \
  --out_root outputs/searchqa_training
```

### Options

| Option | Default | Description |
|---|---|---|
| `--config PATH` | `configs/paper/alfworld.yaml` | Flat or nested YAML training configuration |
| `--skillopt_dir PATH` | Repository root | Runtime/data root; vendored adapters need no separate checkout |
| `--out_root PATH` | Generated | New run directory; otherwise `outputs/<benchmark>_<timestamp>` |
| `--split_dir PATH` | Benchmark-specific | Root containing `train/items.json` and normally `val/items.json` |
| `--seen_split_dir PATH` | Benchmark-specific | Seen-split root used by training machinery |
| `--alfworld_data PATH` | Environment/default | ALFWorld payload root |
| `--smoke` | Off | Apply reduced-budget presets and truncate training items to 24 |
| `--num_epochs N` | `0` | Nonzero value overrides YAML/smoke epochs |
| `--batch_size N` | `0` | Nonzero value overrides YAML/smoke batch size |
| `--workers N` | `0` | Environment-build/discovery worker count |
| `--max_api_workers N` | `0` | LLM API concurrency; also sets analyst workers |
| `--gate_tasks N` | `0` | Override `gate_tasks_per_candidate` |
| `--anchor_tasks N` | `0` | Override anchor-task count |
| `--discovery_budget N` | `0` | Override discovery budget |
| `--q_channels N` | `0` | Override candidate-channel setting |
| `--teacher_mode MODE` | Empty | Override teacher mode |
| `--router_mode MODE` | Empty | Override router mode |
| `--bench NAME` | Empty | `alfworld`, `scienceworld`, `searchqa`, or `spreadsheetbench`; otherwise use YAML |

Zero numeric values and empty strings mean “do not override,” except that `--smoke` first supplies its own values. Explicit CLI values then apply, followed by supported environment overrides for workers, student deployment, and student token cap.

One-epoch smoke example:

```bash
evomoskill-train \
  --config configs/quickstart/searchqa.yaml \
  --split_dir data/searchqa_split \
  --out_root outputs/searchqa_smoke \
  --smoke --num_epochs 1
```

### Default split roots

When not supplied, SearchQA uses `data/searchqa_split` for both split arguments. Other defaults are under the runtime root:

| Benchmark | `--split_dir` | `--seen_split_dir` |
|---|---|---|
| ALFWorld | `data/manifests/alfworld` | `data/manifests/alfworld_seen` |
| ScienceWorld | `data/manifests/scienceworld` | `data/manifests/scienceworld_seen` |
| SpreadsheetBench | `data/manifests/spreadsheetbench` | `data/manifests/spreadsheetbench` |

SpreadsheetBench defaults its workbook root to `data/spreadsheetbench` under the runtime root when unconfigured. External payloads must be obtained separately. Its optional `sb_seed_manual` and `sb_template_bank` YAML settings default to empty strings; set them only to explicit user-supplied file paths.

Training reads train and validation items. If validation loading fails or no validation file exists, it warns and falls back to a per-epoch random train partition; this is not equivalent to a fixed held-out validation protocol. Training writes a run `config.json` with the two API-key fields redacted when nonempty.

### Training wrappers

```bash
bash scripts/run_alfworld.sh
bash scripts/run_scienceworld.sh
bash scripts/run_searchqa.sh
bash scripts/run_spreadsheetbench.sh
```

The generic form is:

```bash
bash scripts/run_benchmark.sh <benchmark> [extra train options]
```

The wrapper selects `configs/paper/<benchmark>.yaml`. `EVOMOSKILL_CONFIG`, `EVOMOSKILL_SPLIT_DIR`, and `EVOMOSKILL_OUT_ROOT` override corresponding paths.

## `evomoskill-eval`

Evaluate an explicitly supplied, unchanged user library on `test/items.json`:

```bash
EVOMOSKILL_TARGET_MODEL=your-student-model \
evomoskill-eval \
  --bench searchqa \
  --lib_dir /path/to/your_library \
  --unseen_split data/searchqa_split \
  --out_root outputs/searchqa_evaluation \
  --conditions evomoskill \
  --eval_trials 1 \
  --max_steps 1 --max_tokens 16384
```

### Options

| Option | Default | Description |
|---|---|---|
| `--skillopt_dir PATH` | Repository root | Runtime/data root |
| `--lib_dir PATH` | **Required** | User library containing `library.json` |
| `--out_root PATH` | `outputs/eval_<library-name>` | Separate evaluation output directory; SpreadsheetBench requires fresh/empty |
| `--unseen_split PATH` | Benchmark-specific | Root containing `test/items.json` |
| `--seen_split PATH` | Empty | Optional additional diagnostic seen split |
| `--alfworld_data PATH` | Environment/default | ALFWorld payload root |
| `--conditions LIST` | `evomoskill` | Public user-library workflow uses `evomoskill` |
| `--workers N` | `32` | Evaluation worker count |
| `--max_steps N` | `50` | Environment rollout step cap |
| `--max_tokens N` | `16384` | Completion-token cap |
| `--seed N` | `42` | Base environment seed |
| `--history_length N` | `2` | Student memory window |
| `--skip_unseen` | Off | Run only a supplied seen split; diagnostic use only |
| `--eval_trials N` | `1` | Repeat with different environment seeds; values below one are clamped to one |
| `--target_model ID` | `EVOMOSKILL_TARGET_MODEL` | Student deployment ID; set it explicitly for your service |
| `--bench NAME` | `alfworld` | `alfworld`, `scienceworld`, `searchqa`, or `spreadsheetbench` |
| `--sb_data_root PATH` | Runtime default | SpreadsheetBench workbook root |
| `--limit N` | `0` | Keep only first N items after optional striding; diagnostic use only |
| `--stride N` | `1` | Select `items[::stride]`; diagnostic use only |
| `--load_run_config` | Off | Load supported router/injection subset from `<lib_dir>/config.json` |
| `--dump_predictions PATH` | Empty | Write per-item predictions and gold answers as JSONL; protect the output |

Default unseen roots are `data/searchqa_split` for SearchQA and `data/manifests/<benchmark>` for other benchmarks under the runtime root.

`--load_run_config` restores these keys when present: `vacuum_fallback`, `router_temperature`, `router_cache`, `router_mode`, `transform_adjective_guard`, `router_allow_abstain`, `router_min_confidence`, and `qa_section_inject`. Other training fields are not imported. The file must exist and contain valid JSON when this option is requested.

### Outputs and trials

Single-trial evaluation writes `eval_summary.json`. Multiple trials write `eval_summary_trials.json` and `eval_trials_detail.json`, with per-condition aggregates and per-task trial detail. Routing logs are JSONL; trial suffixes prevent overwrites.

SpreadsheetBench rejects a nonempty output root before model calls. Use a fresh path for every invocation; do not resume or mix workbook predictions from different runs. Each execution removes earlier prediction output before generated code and removes partial output after a nonzero exit or timeout.

`EVOMOSKILL_EVAL_PERTASK` enables per-item JSONL. `--dump_predictions` additionally includes questions, gold answers, predicted answers, exact match, and F1; protect these files and never send them to the teacher.

Before evaluation, active experts with zero routing hits and no direct A/B verification are retired **in memory**. `EVOMOSKILL_EVAL_SAVE_SWEEP=1` explicitly saves that mutation into the source library and should remain unset for final evaluation.

### User-library wrapper

```bash
EVOMOSKILL_TARGET_MODEL=your-student-model \
EVOMOSKILL_OUT_ROOT=outputs/my_evaluation \
EVOMOSKILL_SPLIT_DIR=data/searchqa_split \
  bash scripts/eval_frozen.sh searchqa /path/to/your_library
```

Usage is:

```bash
bash scripts/eval_frozen.sh <benchmark> <library-dir> [extra eval options]
```

The wrapper passes the explicit library directory to `evomoskill-eval` and forwards additional options. `EVOMOSKILL_TARGET_MODEL` and `EVOMOSKILL_OUT_ROOT` are optional overrides. Other supported controls include `EVOMOSKILL_WORKERS`, `EVOMOSKILL_EVAL_TRIALS`, `EVOMOSKILL_EVAL_MAX_TOKENS`, `EVOMOSKILL_SPLIT_DIR`, and `EVOMOSKILL_SB_DATA_ROOT`. Use a fresh SpreadsheetBench output root for every invocation.

## `evomoskill-doctor`

Check Python, dependencies, packaged resources, optional split counts, and model-variable presence. It never makes model calls.

```bash
evomoskill-doctor
evomoskill-doctor --benchmark searchqa --split-dir data/searchqa_split
evomoskill-doctor --require-model-config --json
```

| Option | Description |
|---|---|
| `--benchmark NAME` | Also check benchmark-specific imports |
| `--split-dir PATH` | Check readable `train/items.json`, `val/items.json`, and `test/items.json`, and report counts |
| `--require-model-config` | Require student base URL/model and optimizer base URL/model variables |
| `--json` | Emit a machine-readable report |

The command exits zero only when every requested check passes. Model-variable validation checks presence, not endpoint reachability or credential validity. It reads the process environment rather than loading `.env`.

## `evomoskill-inspect`

Load and summarize a user library without intentionally modifying it.

```bash
evomoskill-inspect /path/to/your_library
evomoskill-inspect /path/to/your_library --hashes
evomoskill-inspect /path/to/your_library --json
```

| Argument or option | Description |
|---|---|
| `lib_dir` | Required directory containing `library.json` and `shared.md` |
| `--json` | Emit machine-readable JSON |
| `--hashes` | Include SHA-256 for `library.json`, `shared.md`, `route_cards.json`, and routed Markdown bodies |

The report includes active expert count, share size and approximate tokens, expert status/version/scope/routing hits/gate accepts, and precedent families. Token counts are estimates, not provider tokenizer output.

## `evomoskill-materialize-searchqa`

Materialize runnable SearchQA train/validation/test payloads by joining included IDs to source rows.

```bash
python -m pip install -e ".[searchqa]"
evomoskill-materialize-searchqa --output-dir data/searchqa_split
```

Use local source parquet files instead:

```bash
evomoskill-materialize-searchqa \
  --local-data-dir /path/to/parquet \
  --output-dir data/searchqa_split
```

| Option | Default | Description |
|---|---|---|
| `--manifest-dir PATH` | `data/manifests/searchqa` | Included ID manifests in `train/`, `val/`, and `test/` |
| `--output-dir PATH` | `data/searchqa_split` | Destination for runnable splits |
| `--dataset NAME` | `lucadiliello/searchqa` | Hugging Face dataset repository |
| `--local-data-dir PATH` | Unset | Directory containing matching source parquet files; skips download |

Source rows must contain `key`, `question`, `context`, and `answers`. Duplicate or missing included IDs fail materialization rather than silently changing the split.

Output files are `train/items.json`, `val/items.json`, `test/items.json`, and `split_manifest.json`. Sizes are 400 train, 200 validation, and 1,400 test items. Only train and validation may participate in optimization and selection; test remains reserved for final evaluation.

## Test-protocol checklist

- Use train for rollouts, attribution, edits, scopes, and paired training gates.
- Use validation for held-out acceptance and all library selection.
- Keep the library and router configuration unchanged before test; write to a separate output root.
- Never use test tasks or answers for teacher calls, optimizer memory, scope changes, or candidate choice.
- Treat `--smoke`, `--limit`, `--stride`, and seen-only runs as diagnostics.
- Keep generated-code execution isolated and credentials out of commands, configs, libraries, and logs.
