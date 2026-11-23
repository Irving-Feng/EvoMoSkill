# Inspect agent trajectories and generated skills

The task verifier tells you whether an agent solved a problem. Trajectory evaluation compares the agent's actions with an oracle trace to show which steps it covered and in what order. Skill evaluation examines the instructions themselves for coverage, executability and safety.

## Prepare the references

Start in `benchmarks/SkillLearnBench/` after completing the weighted GDP example. The commands below assume you used the upstream checkout from the [benchmark walkthrough](../../README.md).

```bash
git -C ../../tmp/skilllearnbench sparse-checkout add eval_keypoints
cp -R ../../tmp/skilllearnbench/eval_keypoints .
student=claude-sonnet-4-6
task=weighted-gdp-calculation
config="evomoskill-$student"
```

Match the oracle and trial by instance ID. For example, the reference for test instance 5 belongs in `eval_keypoints/weighted-gdp-calculation/weighted-gdp-calculation-5/`. The trajectory runner reads `claude-code.dataclaw.jsonl` or converts `claude-code.txt` with `dataclaw`. The skill batch runner also needs a raw Claude or Codex reference log for each instance it scores. Export the judge provider's credentials in the shell, such as `OPENAI_API_KEY` for an OpenAI judge.

## Compare execution traces

```bash
python evaluation/trajectory/run_trajectory_eval.py \
  --task-id "$task" --config "$config" --model gpt-5-mini \
  --trials-root "output/evaluation_log_v2_$student" \
  --results-root output/evaluation_reports
```

Pass the directory **above** `$config` as `--trials-root`. The runner discovers the tested instances beneath `<config>/<task>/`. Open `output/evaluation_reports/<config>/<task>/<instance>/trajectory_evaluation.json` for an instance's judge output. If you replace the oracle trace, pass `--force-refresh-reference` to rebuild its cached reference.

## Assess the skill text

```bash
python evaluation/skill/run_all_eval.py --config "$config" --tasks "$task"
```

This reads the family's skills from `output/skill_generation_results/<config>/<task>/` and evaluates them against the task instances with reference logs. Open `key_points.metrics.json` for coverage, `executability.metrics.json` for procedural detail and `safety.metrics.json` for safety under `output/evaluation_reports/<config>/<task>/`. Check the batch summary for skipped or failed steps if a file is missing.
