# Trajectory and Skill Evaluation Guide

These commands evaluate only the config or generated skill root explicitly selected by the caller. They do not discover or evaluate every config.

## Environment

LLM judge scripts read API keys from the benchmark or evaluation `.env` file, or from exported environment variables. Configure the provider required by the selected script and judge model.

Run commands from the `SkillLearnBench` directory.

## Trajectory evaluation

Select one task and one config:

```bash
python evaluation/trajectory/run_trajectory_eval.py \
  --task-id user-task \
  --config evomoskill-generated \
  --model gpt-5-mini
```

By default, trials are read from `output/evaluation_log/<config>/<task>/` and reports are written under `output/evaluation_reports/<config>/<task>/`. Use `--trials-root` and `--results-root` to select different roots.

The runner uses user-provided oracle diagnostics in `eval_keypoints/<task>/<subtask>/`. A raw `claude-code.txt` or converted `claude-code.dataclaw.jsonl` source is required when cached compact trajectories or key points must be generated. `--force-refresh-reference` explicitly regenerates those cached diagnostics.

Use the internal `no_skill` config only when its trajectory directory is explicitly selected; it does not have skill files for skill-quality metrics.

## Skill evaluation for one config

Evaluate one generated config with the batch runner:

```bash
python evaluation/skill/run_all_eval.py \
  --config evomoskill-generated \
  --tasks user-task
```

The config must exist under `output/skill_generation_results/<config>/<task>/`. Reference key points are generated only from the explicitly configured oracle trajectory for each task query.

Individual skill metrics require one explicit generated root:

```bash
python evaluation/skill/metrics/compute_safety.py \
  --task-id user-task \
  --generated-root output/skill_generation_results/evomoskill-generated/user-task

python evaluation/skill/metrics/compute_executability.py \
  --task-id user-task \
  --generated-root output/skill_generation_results/evomoskill-generated/user-task

python evaluation/skill/metrics/compute_coverage.py \
  --task-id user-task \
  --generated-root output/skill_generation_results/evomoskill-generated/user-task \
  --key-points-path tasks/user-task/reference/skill-key-points.generated.json
```

For a flat task, adjust the task and generated-root paths to match its actual layout. Each command evaluates only the supplied root.

## Standalone helper selection

`generate_key_points.py` requires `--trajectory`; it never infers a reference-skill config. `generate_oracle_keypoints.py` requires either `--oracle-trajectory` or `--config`. The standalone skill-invocation metric requires both `--trajectory` and `--config`.
