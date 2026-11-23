# Configuration

EvoMoSkill separates algorithmic settings, service configuration, data locations, and execution overrides. YAML should describe a training run; credentials and deployment-specific endpoints belong in the process environment or an ignored environment file.

For the complete variable reference, see [Environment variables](../reference/environment.md). For command options, see the [CLI reference](../reference/cli.md).

## Configuration families

| Family | Purpose | Appropriate use |
|---|---|---|
| `configs/paper/` | Written protocol hyperparameters | Cold-start training with the declared protocol shape on your own endpoints and data |
| `configs/quickstart/` | Reduced budgets and concurrency | Online pipeline smoke tests only |

Neither family supplies a trained library or implies a benchmark outcome. Use a new output directory for every independent training run.

### Protocol family

The `paper/` files encode seed 42, batch size 32, five candidate perspectives, three paired trials, 16,384 output tokens, epoch counts `6/6/4/4`, and expert capacities `7/11/6/4` for ALFWorld, ScienceWorld, SearchQA, and SpreadsheetBench respectively. Set student and teacher deployment IDs through the environment.

```bash
evomoskill-train \
  --config configs/paper/searchqa.yaml \
  --split_dir data/searchqa_split \
  --out_root outputs/searchqa_training
```

### Quickstart family

Use `quickstart/searchqa.yaml` with `--smoke --num_epochs 1` to exercise rollouts, attribution, candidate generation, gates, validation, and persistence at reduced scale:

```bash
evomoskill-train \
  --config configs/quickstart/searchqa.yaml \
  --split_dir data/searchqa_split \
  --out_root outputs/searchqa_smoke \
  --smoke --num_epochs 1
```

This is not a performance configuration.

## Precedence and loading order

Training applies settings in this order:

1. Construct `EvoMoSkillConfig` defaults.
2. Apply the YAML mapping to matching configuration fields.
3. Apply explicit path options such as `--out_root`, `--split_dir`, `--seen_split_dir`, and `--alfworld_data`.
4. If `--smoke` is present, apply its reduced-budget presets.
5. Apply remaining nonzero or nonempty CLI overrides; these override smoke presets.
6. Apply supported process-environment overrides for student model/base URL, worker counts, and student token cap.
7. Fill benchmark-specific split and payload defaults that remain unset.

The optimizer endpoint resolves from `EVOMOSKILL_OPTIMIZER_BASE_URL` (or `OPENAI_BASE_URL`) over YAML. The optimizer key follows the analogous order with `EVOMOSKILL_OPTIMIZER_API_KEY` and `OPENAI_API_KEY`. The student key comes from `EVOMOSKILL_TARGET_API_KEY` or YAML.

Before resolution, training and evaluation load the repository-local `.env`, or the file selected by `EVOMOSKILL_ENV_FILE`, using `setdefault` semantics. An existing process-environment value always wins; empty file assignments are ignored; ancestor directories are not searched.

Evaluation has explicit CLI defaults and does not import a training YAML wholesale. If your user library directory contains a sanitized `config.json`, `--load_run_config` can restore its supported routing/injection subset. A requested but missing or invalid file stops evaluation rather than silently reverting to defaults.

## YAML structure

Flat and nested mappings are accepted. Nested mappings are traversed recursively, and leaf keys are applied to matching `EvoMoSkillConfig` attributes. Values are converted using the current field type; list fields accept YAML lists or comma-separated scalars. Start from a shipped configuration rather than inventing key names: keys that do not match configuration attributes are not applied.

For a local variant, copy a protocol YAML to an ignored working location and edit that copy. Keep secrets and private paths out of committed configuration.

## Services and deployments

Copy the template, then edit it locally:

```bash
cp .env.example .env
```

Use your actual deployment IDs:

```dotenv
EVOMOSKILL_TARGET_BASE_URL=http://localhost:8000/v1
EVOMOSKILL_TARGET_API_KEY=
EVOMOSKILL_TARGET_MODEL=your-student-model
EVOMOSKILL_TARGET_MAX_TOKENS=16384

EVOMOSKILL_OPTIMIZER_BASE_URL=https://teacher.example.invalid/v1
EVOMOSKILL_OPTIMIZER_API_KEY=your-local-secret
EVOMOSKILL_OPTIMIZER_MODEL=your-teacher-model
EVOMOSKILL_EVAL_ROUTER_MODEL=your-router-model
```

The target is the frozen student. The optimizer supplies teacher calls and the default router role. `EVOMOSKILL_EVAL_ROUTER_MODEL` can select a separate evaluation router deployment. Record actual deployment and serving versions with your own run when repeatability matters.

## SpreadsheetBench optional inputs

Cold start uses empty values for both optional input paths:

```yaml
sb_seed_manual: ""
sb_template_bank: ""
```

To supply your own starting procedure or template bank, set explicit filesystem paths in your local YAML:

```yaml
sb_seed_manual: /path/to/your_seed.md
sb_template_bank: /path/to/your_templates.json
```

The seed file is UTF-8 Markdown. A template bank is JSON with a `templates` list; each usable entry contains an `id` and `skeleton`, with optional `family`, `name`, and `when` fields:

```json
{
  "templates": [
    {
      "id": "your-template-id",
      "family": "your-task-family",
      "name": "Your template name",
      "when": "When this procedure shape applies",
      "skeleton": "# your user-supplied procedure skeleton"
    }
  ]
}
```

Review user-supplied text and code before use. Neither option is required, and no built-in seed manual or template bank is part of this source release.

## Data and output locations

SearchQA must first be materialized from the included ID manifests:

```bash
python -m pip install -e ".[searchqa]"
evomoskill-materialize-searchqa --output-dir data/searchqa_split
```

For local parquet input:

```bash
evomoskill-materialize-searchqa \
  --local-data-dir /path/to/parquet \
  --output-dir data/searchqa_split
```

For other benchmarks, install the required adapter and provide its external payload. Common locations can be set with `--split_dir`, `--alfworld_data`, `--sb_data_root`, or documented environment equivalents. Always train into a new output directory, not into the library you intend to evaluate.

Training writes a sanitized `config.json` in the run directory. Nonempty `target_api_key` and `optimizer_api_key` values are replaced with `***REDACTED***` before serialization. This targeted redaction does not make arbitrary logs, trajectories, prediction dumps, endpoints, or free-form metadata safe to publish.

## Train, validation, and test discipline

| Split | Permitted role |
|---|---|
| Train | Student rollouts, failure attribution, candidate generation, scope updates, and paired training gates |
| Validation (`val`) | Held-out candidate acceptance and all library selection |
| Test | Final evaluation of an unchanged, already selected library |

Never send test tasks or answers to the teacher, use them to revise skills or scopes, or select a library because of its test output. Preparing test payloads in advance does not authorize inspecting them for optimization.

Before final evaluation, keep the complete library and relevant router settings unchanged, record local hashes if desired, and write results to a separate output directory. The evaluator's pre-evaluation zero-hit retirement is in memory by default; leave `EVOMOSKILL_EVAL_SAVE_SWEEP` unset.

`--smoke`, `--limit`, and `--stride` are execution diagnostics. An optional seen-split evaluation is also diagnostic and cannot substitute for final test evaluation.

## Secret-handling checklist

- Keep `.env` ignored and uncommitted; prefer a secret manager or injected process environment in automation.
- Never place real keys in YAML, examples, command arguments, issue reports, library Markdown, trajectories, or committed `config.json` files.
- Use separate least-privilege student and teacher credentials, restrictive quotas, and rotation.
- Treat private endpoint names and filesystem paths as sensitive metadata even after API keys are redacted.
- Review outputs before sharing; prediction dumps can contain gold answers and source-location metadata.
- Set `OPENAI_BASE_URL` and `OPENAI_API_KEY` deliberately because they are optimizer-role fallbacks.
- Run generated-code benchmarks in a disposable, least-privilege container or VM without sensitive mounted credentials.
