# Configure a training run

Choose the benchmark and training budgets in YAML. Use the environment to connect the student and optimizer to model services. For a one-off change, the training CLI accepts overrides such as `--num_epochs` and `--batch_size`.

## Modify a configuration

For example, make a local SearchQA variant, then train for two epochs. Run from the repository root after preparing the SearchQA data.

```bash
mkdir -p configs/local
cp configs/paper/searchqa.yaml configs/local/searchqa.yaml
evomoskill-train --config configs/local/searchqa.yaml \
  --split_dir data/searchqa_split --out_root outputs/searchqa-two-epochs \
  --num_epochs 2
```

Edit `kmax` to change the active expert limit, `batch_size` to change the number of training tasks per batch, or `gate_trials_k` to change the number of trials in paired comparisons. The trainer matches YAML leaf keys to fields on `EvoMoSkillConfig`. Check the run's `config.json` to confirm the values it used.

## Resolve conflicting settings

1. The trainer starts with configuration defaults and applies the YAML.
2. Explicit CLI paths select the data and output directories. `--smoke` sets smaller budgets. Other nonempty CLI overrides then take precedence over those presets.
3. Supported environment overrides take precedence for the deployments, training worker counts and student token limit. The process environment takes precedence over values in `.env`. Set `EVOMOSKILL_ENV_FILE` to read a different file.

For example, if `EVOMOSKILL_WORKERS=8` is set in your shell or `.env`, `--workers 2` still resolves to eight environment workers. Change the variable itself to lower concurrency. `EVOMOSKILL_API_WORKERS` controls concurrency for model requests. [Environment variables](../reference/environment.md)

The evaluator takes its own CLI options. With `--load_run_config`, it also reads the supported routing and prompt-injection fields from `<library-directory>/config.json`. Specify the evaluation step and token limits separately. [Evaluation options](../reference/cli.md#evomoskill-eval)

## Supply starting instructions for SpreadsheetBench

The default configuration starts with empty `sb_seed_manual` and `sb_template_bank` paths. To start from an existing procedure or a set of templates, set the corresponding path in your local YAML.

```yaml
sb_seed_manual: /path/to/procedure.md
sb_template_bank: /path/to/templates.json
```

The manual is UTF-8 Markdown. The JSON bank contains a `templates` list. Each entry needs an `id` and `skeleton` and can also specify `family`, `name` and `when`. Enable `sb_template_proposals` to let the optimizer propose edits from the bank.
