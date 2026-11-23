# Quick start

Complete the [installation](installation.md) first and run all commands from the repository root.

## Offline toy quick start — no model calls

This workflow needs **no API key, simulator, network dataset download, or model service**. It validates the library artifact interface; it is not benchmark training or evaluation.

```bash
python examples/build_toy_library.py --output outputs/toy_library --force
evomoskill-inspect outputs/toy_library --hashes
```

The example:

1. Creates one share skill and two routed experts in a new local output directory.
2. Saves the library under `outputs/toy_library`.
3. Reloads it through the public API.
4. Checks share-only and expert-specific composed contexts.

Expected output includes:

```text
Active experts: 2
No model calls were made.
```

`--force` replaces a previous toy-library run at the same output location. Omit it and choose another `--output` to preserve that run. Inspection is read-only.

For the combined offline source check and toy example:

```bash
bash scripts/smoke.sh
```

This runs the doctor and toy-library example. It does not invoke the online pipeline unless `--online` is explicitly supplied.

## Online SearchQA smoke — live services and potential charges

This separate, opt-in workflow exercises the training loop with reduced budgets. It requires network access, SearchQA data, an OpenAI-compatible student endpoint, and a teacher endpoint. **Model calls can incur charges. This is an execution smoke test, not a benchmark result reproduction.**

### 1. Configure your own endpoints

```bash
cp .env.example .env
```

Edit `.env` and replace these placeholders with your own service settings:

```dotenv
EVOMOSKILL_TARGET_BASE_URL=http://localhost:8000/v1
EVOMOSKILL_TARGET_API_KEY=
EVOMOSKILL_TARGET_MODEL=your-student-model

EVOMOSKILL_OPTIMIZER_BASE_URL=https://teacher.example.invalid/v1
EVOMOSKILL_OPTIMIZER_API_KEY=your-local-secret
EVOMOSKILL_OPTIMIZER_MODEL=your-teacher-model
```

The target is the frozen student; the optimizer supplies teacher and default router calls. Process-environment values override `.env`. Start with your provider's lowest suitable quota and keep the file uncommitted.

### 2. Materialize the SearchQA split

```bash
python -m pip install -e ".[searchqa]"
evomoskill-materialize-searchqa --output-dir data/searchqa_split
```

This obtains `lucadiliello/searchqa` and writes 400 train, 200 validation, and 1,400 test items. To use local parquet files instead:

```bash
evomoskill-materialize-searchqa \
  --local-data-dir /path/to/parquet \
  --output-dir data/searchqa_split
```

Materialization prepares all splits but does not change their permitted roles: train and validation guide optimization; test remains reserved for final evaluation.

### 3. Run the online smoke pipeline

```bash
bash scripts/smoke.sh --online
```

The script first repeats its offline checks, then launches SearchQA training with `configs/quickstart/searchqa.yaml`, `--smoke`, and one epoch. The run exercises student rollouts, teacher attribution, candidate edits, paired gates, validation, and library updates at reduced scale.

To invoke training directly with explicit paths:

```bash
evomoskill-train \
  --config configs/quickstart/searchqa.yaml \
  --split_dir data/searchqa_split \
  --out_root outputs/searchqa_smoke \
  --smoke --num_epochs 1
```

Do not interpret diagnostic output from a smoke, limited, or strided run as a benchmark result claim. To run the full protocol shape and then evaluate your new library, continue with the [pipeline guide](../REPRODUCTION.md).
