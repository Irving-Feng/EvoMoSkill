# Train and evaluate with the paper configurations

This workflow trains an ALFWorld skill library and evaluates it in unseen households. Run the commands from the repository root with your model endpoints configured and `ALFWORLD_DATA` pointing to the downloaded games. [ALFWorld quick start](guide/quickstart.md)

## 1. Train on the full split

```bash
evomoskill-train --config configs/paper/alfworld.yaml \
  --split_dir data/manifests/alfworld --out_root outputs/alfworld-full
```

Choose a new output directory. The trainer draws from 90 training games, proposes changes to the instructions and uses 24 held-out validation games to check candidate edits. The paper configuration sets six epochs and allows up to seven experts. [Protocol settings](METHOD.md#protocol-settings)

## 2. Select the library

Use validation performance to choose among runs or settings. Keep the selected run directory together. `library.json` stores the skill state, `shared.md` and `routed/` expose the instructions, and `config.json` records the training settings. To record which library you selected, inspect it with hashes.

```bash
evomoskill-inspect outputs/alfworld-full --hashes
```

## 3. Evaluate in unseen households

```bash
evomoskill-eval --bench alfworld --lib_dir outputs/alfworld-full \
  --load_run_config --unseen_split data/manifests/alfworld \
  --out_root outputs/alfworld-eval --max_steps 50 --max_tokens 16384
```

`--unseen_split` takes the root containing `test/items.json`. The evaluator runs the selected library on the 134 games listed there. `--load_run_config` reads the supported routing and prompt-injection settings from the selected run's `config.json`. Use a separate output directory and leave `EVOMOSKILL_EVAL_SAVE_SWEEP` unset to preserve that library.

The default one-trial run writes `outputs/alfworld-eval/eval_summary.json`. Read `hard_acc` for the fraction of tasks completed. With `--eval_trials` greater than one, read `eval_summary_trials.json` for aggregates and `eval_trials_detail.json` for individual trials.

## Use SearchQA for text-only tasks

After [preparing the questions](guide/data.md#searchqa), train on the SearchQA split and evaluate the library you selected using validation questions. The wrappers select the benchmark's paper YAML and its single-step evaluation budget.

```bash
EVOMOSKILL_OUT_ROOT=outputs/searchqa-full bash scripts/run_benchmark.sh searchqa
EVOMOSKILL_OUT_ROOT=outputs/searchqa-eval \
  bash scripts/eval_frozen.sh searchqa outputs/searchqa-full --load_run_config
```

The evaluator reports exact match against accepted answers and token F1 for partial overlap. ScienceWorld reports the official simulator score. SpreadsheetBench uses hard accuracy on the specified workbook cells. [Benchmark data](guide/data.md)

For comparisons across runs, record the split IDs, data revision, model deployments, decoding parameters and trial count alongside the library hashes. SkillLearnBench uses Docker and a separate driver. [SkillLearnBench walkthrough](https://github.com/Irving-Feng/EvoMoSkill/blob/main/benchmarks/SkillLearnBench/README.md)
