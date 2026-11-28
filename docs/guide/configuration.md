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
3. Supported environment overrides configure the deployments and student token limit. Training worker variables supply values only when the corresponding CLI worker option is omitted. The process environment takes precedence over values in `.env`. Set `EVOMOSKILL_ENV_FILE` to read a different file.

For example, with `EVOMOSKILL_WORKERS=8`, `--workers 2` resolves to two environment workers; omit `--workers` to use eight. Likewise, explicit `--max_api_workers` takes precedence over the API and analyst worker variables. [Environment variables](../reference/environment.md)

The evaluator takes its own CLI options. With `--load_run_config`, it restores supported model and endpoint settings, decoding and sampling options, the seed, data paths, rollout limits, routing and prompt-injection settings, and library-capacity settings from `<library-directory>/config.json`. Explicit evaluation CLI options such as `--target_base_url`, `--target_model`, `--max_steps`, `--max_tokens`, `--seed` and `--history_length` take precedence over the saved values. [Evaluation options](../reference/cli.md#evomoskill-eval)

## Supply starting instructions for SpreadsheetBench

The default configuration starts with empty `sb_seed_manual` and `sb_template_bank` paths. To start from an existing procedure or a set of templates, set the corresponding path in your local YAML.

```yaml
sb_seed_manual: /path/to/procedure.md
sb_template_bank: /path/to/templates.json
```

The manual is UTF-8 Markdown. The JSON bank contains a `templates` list. Each entry needs an `id` and `skeleton` and can also specify `family`, `name` and `when`. Enable `sb_template_proposals` to let the optimizer propose edits from the bank.
