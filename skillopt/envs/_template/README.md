# Build a SkillOpt environment adapter

An adapter turns benchmark examples into episodes a student can attempt and scores the resulting actions. Use this scaffold to implement the data loader and rollout for a new task.

1. Copy this directory to `skillopt/envs/<benchmark>/`. Rename `loader_template.py` to `dataloader.py` and `env_template.py` to `adapter.py`. Give the classes benchmark-specific names and update the loader import in `adapter.py`.
2. Implement `_normalize_item` in the loader. Give each example a stable ID and map its task input and reference fields. The template reads JSON or JSONL split files.
3. Implement `rollout` in the adapter. Build the task input, run the student with its skill instructions and use the benchmark's scorer. Return each example's `id`, binary `hard` score and numeric `soft` score. Override the inherited reflection behavior if the task requires different feedback.
4. Exercise the adapter with a small synthetic split. Check that the IDs survive loading and that both a successful attempt and a failed attempt receive the expected scores.

The [loader](loader_template.py), [adapter](env_template.py) and [example configuration](config_template.yaml) illustrate the SkillOpt interface. To expose a new benchmark through the EvoMoSkill CLI, wire its split paths, rollout and metric into the [training entry point](../../../scripts/train_evomoskill.py), [rollout dispatch](../../../evomoskill/rollout.py) and [evaluator](../../../scripts/eval_evomoskill.py). The [data guide](../../../docs/guide/data.md) describes the layouts used by the existing adapters.
