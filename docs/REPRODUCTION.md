# Reproducing the training/evaluation pipeline

## What reproduction means here

This guide reproduces the **method workflow**: install the source, prepare your own endpoints and data, cold-start a new library, select it with validation evidence, and evaluate that explicitly supplied library.

It starts from empty library state and does not promise recovery of published numbers. This method-source release ships no trained artifacts or benchmark result claims. Your outputs depend on your model deployments, data revisions, runtime, stochastic decoding, and configuration.

## 1. Install and check the source

Requirements: Python 3.10 or later. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
evomoskill-doctor
```

An optional no-API interface check is:

```bash
python examples/build_toy_library.py --output outputs/toy_library --force
evomoskill-inspect outputs/toy_library --hashes
```

The toy library is created locally and validates only construction, serialization, loading, and prompt composition.

## 2. Configure model services

Training requires a frozen student endpoint and a teacher/optimizer endpoint. Evaluation requires the student and usually a router. Configure your own OpenAI-compatible services through environment variables or the repository's ignored `.env`:

```bash
cp .env.example .env
```

```dotenv
EVOMOSKILL_TARGET_BASE_URL=http://localhost:8000/v1
EVOMOSKILL_TARGET_API_KEY=
EVOMOSKILL_TARGET_MODEL=your-student-model

EVOMOSKILL_OPTIMIZER_BASE_URL=https://teacher.example.invalid/v1
EVOMOSKILL_OPTIMIZER_API_KEY=your-local-secret
EVOMOSKILL_OPTIMIZER_MODEL=your-teacher-model
EVOMOSKILL_EVAL_ROUTER_MODEL=your-router-model
```

Use actual deployment IDs exposed by your servers. Process-environment values take precedence over `.env`. No teacher candidate generation occurs during evaluation, but router calls can still incur cost.

For an environment-only presence check, export the variables in the current shell and run:

```bash
evomoskill-doctor --require-model-config --json
```

This does not test connectivity, credentials, or model behavior.

## 3. Prepare benchmark payloads

Split definitions are included; simulator files, source dataset rows, workbooks, model weights, credentials, and generated outputs are not. Use the included manifests without moving test tasks into optimization.

### ALFWorld

```bash
python -m pip install -e ".[alfworld]"
export ALFWORLD_DATA=/path/to/alfworld
```

The data root must contain the official `json_2.1.1` train/validation layout required by the adapter. The included manifest defines 90 train, 24 validation, and 134 unseen test tasks.

### ScienceWorld

```bash
python -m pip install -e ".[scienceworld]"
```

Provide a compatible simulator and Java runtime. The included manifest defines 60 train, 18 validation, and 149 test tasks. Training rejects exact train/validation episode overlap.

### SearchQA

```bash
python -m pip install -e ".[searchqa]"
evomoskill-materialize-searchqa --output-dir data/searchqa_split
```

This obtains `lucadiliello/searchqa` and writes 400 train, 200 validation, and 1,400 test items. For local parquet input:

```bash
evomoskill-materialize-searchqa \
  --local-data-dir /path/to/parquet \
  --output-dir data/searchqa_split
```

### SpreadsheetBench

Obtain the external workbook payload and optionally install recalculation support:

```bash
python -m pip install -e ".[spreadsheet]"
export EVOMOSKILL_SB_DATA_ROOT=/path/to/spreadsheetbench
```

The included manifests define 80 train, 40 validation, and 280 test tasks. Base installation includes `openpyxl`; workbook binaries remain external. Execute generated spreadsheet code only in a disposable, least-privilege environment.

SpreadsheetBench training starts empty by default. Optional user-owned inputs must be explicit paths in your local YAML:

```yaml
sb_seed_manual: /path/to/your_seed.md
sb_template_bank: /path/to/your_templates.json
```

Leave either or both as `""` when not needed. No built-in manuals or template assets are required.

## 4. Cold-start a new library

Use a fresh output directory. The trainer creates library state and optimizes it using train and validation items; it does not require an initial library directory.

For SearchQA with the protocol configuration:

```bash
evomoskill-train \
  --config configs/paper/searchqa.yaml \
  --split_dir data/searchqa_split \
  --out_root outputs/searchqa_training
```

For another benchmark, use the matching `configs/paper/<benchmark>.yaml` and supply its payload. The generic wrapper selects that file automatically:

```bash
EVOMOSKILL_OUT_ROOT=outputs/my_training \
EVOMOSKILL_SPLIT_DIR="$PWD/data/searchqa_split" \
  bash scripts/run_benchmark.sh searchqa
```

For a reduced execution check instead:

```bash
evomoskill-train \
  --config configs/quickstart/searchqa.yaml \
  --split_dir data/searchqa_split \
  --out_root outputs/searchqa_smoke \
  --smoke --num_epochs 1
```

A smoke run truncates optimization work and is not a full training protocol. Worker and candidate settings should be sized to your endpoint quotas, simulator capacity, time budget, and cost limit.

## 5. Select and inspect your library

Use validation evidence for every selection decision. Do not choose a library, router setting, decoding setting, or epoch by looking at test output.

Inspect the chosen directory without intentionally modifying it:

```bash
evomoskill-inspect /path/to/your_library --hashes
evomoskill-inspect /path/to/your_library --json
```

The directory must contain at least `library.json` and `shared.md`. A normal saved library also contains routing cards, expert Markdown/metadata, assignments, and optional cache/precedent state. Keep the directory unchanged during final evaluation and write evaluation output elsewhere.

## 6. Evaluate the selected library

The generic evaluator always takes your library through `--lib_dir`:

```bash
EVOMOSKILL_TARGET_MODEL=your-student-model \
evomoskill-eval \
  --bench searchqa \
  --lib_dir /path/to/your_library \
  --unseen_split data/searchqa_split \
  --out_root outputs/my_evaluation \
  --conditions evomoskill \
  --eval_trials 1 \
  --max_steps 1 --max_tokens 16384
```

If the library directory includes your sanitized training `config.json`, add `--load_run_config` when you want its supported router/injection subset restored. Without that option, evaluator defaults apply.

The user-library shell wrapper has this interface:

```bash
bash scripts/eval_frozen.sh <benchmark> <library-dir> [extra eval options]
```

Example with optional environment overrides:

```bash
EVOMOSKILL_TARGET_MODEL=your-student-model \
EVOMOSKILL_OUT_ROOT=outputs/my_wrapped_evaluation \
EVOMOSKILL_SPLIT_DIR="$PWD/data/searchqa_split" \
  bash scripts/eval_frozen.sh searchqa /path/to/your_library
```

Additional arguments are forwarded to `evomoskill-eval`. SpreadsheetBench requires a fresh or empty output root for every invocation. Leave `EVOMOSKILL_EVAL_SAVE_SWEEP` unset so the source library remains unchanged.

## 7. Interpret only your own run outputs

Single-trial evaluation writes `eval_summary.json`. Multiple trials write `eval_summary_trials.json` and `eval_trials_detail.json`. Routing logs are JSONL. Optional per-item and prediction outputs can contain sensitive task content and gold answers; protect them and never feed them back into optimization.

Metric definitions are benchmark-specific:

- ALFWorld: unseen task success.
- ScienceWorld: official task score, with hard completion also exposed by the evaluator.
- SearchQA: exact match, with token F1 also exposed.
- SpreadsheetBench: hard workbook accuracy.
- SkillLearnBench: binary verifier task success through its separate integration.

Do not substitute one metric for another or treat reduced `--limit`, `--stride`, smoke, or seen-only runs as full test evaluations. This documentation intentionally provides no expected scores.

## 8. Repeatability checklist

For your own run, record:

- configuration file and explicit CLI overrides;
- random seed and trial count;
- student, teacher, and router deployment IDs and serving versions;
- decoding and token limits;
- split manifest and source-data revisions;
- simulator, Java, workbook-tool, and dependency versions;
- library directory hashes after validation selection;
- evaluation command and separate output directory.

Keep train/validation/test access separated throughout. A repeated pipeline with different endpoints or environments is a new measurement, not guaranteed recovery of any earlier outcome.
