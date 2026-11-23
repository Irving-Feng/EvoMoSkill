# SkillLearnBench integration

This directory contains the EvoMoSkill SkillLearnBench method plugin, generation/evaluation drivers, and a deterministic task-scoped split. It is an optional integration for running the method with your own task payload, Docker environment, model services, and credentials.

No trained skills, finished task assets, or benchmark result claims are shipped. The general EvoMoSkill training and evaluation workflow for ALFWorld, ScienceWorld, SearchQA, and SpreadsheetBench is documented in [the pipeline guide](../../docs/REPRODUCTION.md); SkillLearnBench uses the separate commands below.

## Integration layout

- `baselines/evomoskill/method.py`: SkillLearnBench method plugin implementing student attempts, verifier feedback, teacher diagnosis, candidate skills, and gated acceptance.
- `baselines/evomoskill/method.toml`: integration training default, `max_rounds = 2`.
- `generate_skills.py`: Docker-based skill-generation entry point.
- `evaluate_skills.py`: Docker-based evaluation entry point with per-trial verifier records and optional skill/trajectory metrics.
- `drive_full_split.py`: resumable task-by-task generation/evaluation over `split_full.json`.
- `split_full.json`: deterministic task/instance split.
- `core/`, `agents/`, and `evaluation/`: vendored runtime and metric support.
- `slb_env.sh`: environment wrapper used by the full-split driver; configure services without committing credentials.

The plugin writes task-family `SKILL.md` files through the SkillLearnBench runtime. This benchmark-specific format differs from the core `library.json` + `shared.md` + routed-expert directory used by the other integrations.

The external task payload, Docker images, agent CLI installation, oracle/reference assets, model services, and credentials are not vendored. A compatible task payload with instance IDs named in `split_full.json` is required.

Configure the direct OpenAI-compatible teacher path with `OPENAI_BASE_URL` and `OPENAI_API_KEY`; `EVOMOSKILL_TARGET_MODEL` can override the deployment ID sent to that service. Use placeholder `your-student-model` and `your-teacher-model` values in shared documentation, never real credentials.

Docker executes model-generated code and shell actions. Use disposable least-privilege containers or VMs with no sensitive mounted credentials, and apply network and resource limits appropriate to the tasks.

## Deterministic full split

`split_full.json` is named `skilllearnbench_full_split_v1` and defines **19 tasks / 95 instances**:

| Split | Instances | Purpose |
|---|---:|---|
| Train | 51 | Student attempts, diagnosis, candidate generation, and training gates |
| Validation | 18 | Declared held-out instances |
| Test | 26 | Final evaluation of generated skills only |

Splitting is task-scoped: sibling instances remain in their declared roles rather than being randomly reassigned.

| Task's available instances | Train | Validation | Test | Number of tasks |
|---|---:|---:|---:|---:|
| 6 | 1–3 | 4 | 5–6 | 7 |
| 5 | 1–3 | 4 | 5 | 9 |
| 3 | 1 | 2 | 3 | 2 |
| 2 | 1 | none | 2 | 1 |

Instance 1 is always training/seen. `python-scala-translation` is the two-instance task with no validation instance. `github-repo-analytics` is excluded because its external credential and orchestration requirements differ from the other included tasks.

The full-split driver schedules generation over training instances and evaluation over test instances. It does **not** implement a separate validation/checkpoint-selection phase for the 18 declared validation instances. If your workflow requires validation-based selection, add that phase explicitly and do not use test instances for the decision.

## New generation and evaluation

From the repository root, enter this directory before running the driver. Pass `--methods evomoskill` explicitly and supply your own model deployment ID.

```bash
cd benchmarks/SkillLearnBench
python3 drive_full_split.py \
  --model your-student-model \
  --methods evomoskill \
  --phase all \
  --max-steps 100 \
  --workers 1
```

`--phase all` performs generation followed by evaluation, one task at a time. The integration's `method.toml` sets two training rounds. The driver evaluates only the test instance range declared for each task and defaults to one evaluation repeat per instance.

Useful driver options:

- `--phase gen`, `--phase eval`, or `--phase interleave` for separate or interleaved stages;
- `--tasks <comma-separated-task-ids>` for a deliberate subset or smoke check;
- `--fresh` to regenerate rather than accept pre-existing local skill trees;
- `--workers` for parallel instances and `--max-steps` for the agent turn cap.

Subset, smoke, or incomplete-coverage runs are execution checks. Resume markers and existing outputs can skip work; inspect coverage rather than equating process exit with complete test coverage.

### What the driver evaluates

For a task with test range `N-M`, the driver invokes the equivalent of:

```bash
python3 evaluate_skills.py weighted-gdp-calculation \
  --subtask-range 5-6 \
  --skill-path output/skill_generation_results/evomoskill-your-student-model \
  --model your-student-model \
  --max-steps 100 \
  --max-workers 1 \
  --build-workers 1 \
  --trials-dir output/evaluation_log_v2_your-student-model
```

Other tasks receive their corresponding task ID and declared test range. Generated skills are written under `output/skill_generation_results/evomoskill-<model>/<task>/`. Evaluation trials are written under `output/evaluation_log_v2_<model>/`. Logs and resume markers are under `output/full_split_runs/`. These are local generated outputs, not source assets.

The driver retries missing or incomplete-looking trials once. It checks for a result, nontrivial agent logs, and terminal API errors before counting coverage. Quarantined incomplete trials must not be counted as completed attempts.

## Task-success metric

The evaluation runner executes the task verifier and reads its integer reward. `reward == 1` is a pass; other recorded values are failures for binary task success. The per-trial `result.json` stores `reward`, `passed`, agent/verifier status, and model/configuration metadata.

A complete aggregate must account for the 26 declared test instances without using train/validation instances or incomplete trials. Optional trajectory and skill-quality metrics are separate from binary task success and must not be substituted for it.

## Data discipline and safety

- Generate skills from training instances only.
- Use validation instances for any explicit selection phase you add.
- Keep test instances, verifier feedback, and answers out of teacher diagnosis and skill edits.
- Review generated `SKILL.md` files and logs before sharing; they can contain prompts, environment details, or private task content.
- Protect credentials and payload licenses, and isolate every generated-code execution environment.
