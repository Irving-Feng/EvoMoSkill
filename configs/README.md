# Configuration guide

The source release provides two configuration families. Both describe new training runs; neither contains or refers to trained artifacts.

## `paper/`: protocol settings

These files encode the written protocol: seed 42, batch size 32, five candidate perspectives, three paired trials, 16,384 output tokens, epoch counts `6/6/4/4`, and capacities `7/11/6/4` for ALFWorld, ScienceWorld, SearchQA, and SpreadsheetBench respectively.

Set your own student and teacher deployments through the environment:

```bash
cp .env.example .env
# Edit .env and replace all placeholders, then:
export EVOMOSKILL_TARGET_MODEL=your-student-model
export EVOMOSKILL_TARGET_BASE_URL=http://localhost:8000/v1
export EVOMOSKILL_OPTIMIZER_MODEL=your-teacher-model
export EVOMOSKILL_OPTIMIZER_BASE_URL=https://teacher.example.invalid/v1
export EVOMOSKILL_OPTIMIZER_API_KEY=your-local-secret
```

Train with an explicit split and new output directory:

```bash
evomoskill-train \
  --config configs/paper/searchqa.yaml \
  --split_dir /path/to/searchqa_split \
  --out_root outputs/my_run
```

The generic wrapper uses `paper/<benchmark>.yaml` by default:

```bash
bash scripts/run_benchmark.sh <alfworld|scienceworld|searchqa|spreadsheetbench> [extra train options]
```

`EVOMOSKILL_CONFIG`, `EVOMOSKILL_SPLIT_DIR`, and `EVOMOSKILL_OUT_ROOT` override wrapper paths. Protocol settings describe how to run the method; they do not predict or assert the result.

## `quickstart/`: reduced smoke settings

`quickstart/searchqa.yaml` reduces epochs, candidates, and concurrency. Use it with `--smoke --num_epochs 1` to check the pipeline:

```bash
evomoskill-train \
  --config configs/quickstart/searchqa.yaml \
  --split_dir /path/to/searchqa_split \
  --out_root outputs/my_smoke \
  --smoke --num_epochs 1
```

It is not a performance configuration.

## SpreadsheetBench optional user inputs

The cold-start defaults are empty:

```yaml
sb_seed_manual: ""
sb_template_bank: ""
```

You may provide your own UTF-8 Markdown seed procedure and JSON template bank with explicit paths:

```yaml
sb_seed_manual: /path/to/your_seed.md
sb_template_bank: /path/to/your_templates.json
```

A template bank has a top-level `templates` list. Entries require `id` and `skeleton`; `family`, `name`, and `when` are optional metadata. No built-in seed or template assets are required or shipped.

## Execution overrides

Useful CLI options include `--num_epochs`, `--batch_size`, `--workers`, `--max_api_workers`, `--gate_tasks`, `--anchor_tasks`, `--discovery_budget`, `--q_channels`, `--teacher_mode`, and `--router_mode`.

Supported environment variables for student deployment, teacher deployment, worker counts, and token limits are documented in [`docs/reference/environment.md`](../docs/reference/environment.md). Process-environment values take precedence over `.env`; selected training environment overrides also take precedence over YAML and CLI values.

All output directories are ignored by git. API-key fields are redacted before a run's `config.json` is written, but logs and other generated files require separate review.
