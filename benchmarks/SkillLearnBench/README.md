# Evolve a skill on SkillLearnBench

SkillLearnBench groups related tasks into families. EvoMoSkill learns Markdown instructions from the training instances of one family, then gives those instructions to an agent solving new instances. In this walkthrough you will train on weighted GDP calculations and use the benchmark's verifier to score the agent on two held-out problems.

## 1. Set up a task

Start in the EvoMoSkill repository with your Python environment active and Docker running. The integration reads task instructions, Dockerfiles and verifiers from the upstream `tasks/` directory. The following commands install the host dependencies for the Claude student used below and copy the tasks into the location the driver reads. [SkillLearnBench source](https://github.com/cxcscmu/SkillLearnBench)

```bash
mkdir -p tmp
git clone --depth 1 --filter=blob:none --sparse https://github.com/cxcscmu/SkillLearnBench.git tmp/skilllearnbench
git -C tmp/skilllearnbench sparse-checkout set tasks
cd benchmarks/SkillLearnBench
cp -R ../../tmp/skilllearnbench/tasks .
python -m pip install anthropic openai rich tomli dataclaw json-repair
docker info
```

For the first instance, check that `tasks/weighted-gdp-calculation/weighted-gdp-calculation-1/` contains `instruction.md`, `environment/Dockerfile` and `tests/test.sh`. Run the remaining commands from this directory.

## 2. Connect the student and teacher

The student uses Claude Code inside Docker. Set `ANTHROPIC_API_KEY` in your shell or the EvoMoSkill repository's `.env`. The teacher runs on the host and drafts skill edits. Set `EVOMOSKILL_OPTIMIZER_BASE_URL` and `EVOMOSKILL_OPTIMIZER_API_KEY` for its OpenAI-compatible service. For this plugin, `EVOMOSKILL_TEACHER_MODEL` selects the teacher deployment. Replace the example IDs with deployments available to your account.

```bash
export EVOMOSKILL_TEACHER_MODEL=your-teacher-model
student=claude-sonnet-4-6
task=weighted-gdp-calculation
```

## 3. Generate skills and test them

Preview the generation job. Look for one planned run naming your task, method and student.

```bash
python generate_skills.py --tasks "$task" --methods evomoskill --models "$student" --dry-run
```

Start the driver to generate the skills and evaluate them.

```bash
python drive_full_split.py --model "$student" --methods evomoskill \
  --tasks "$task" --phase all --workers 1
```

For this family, instances 1–3 are training problems. The student attempts them in Docker. When it fails, the teacher reads the trajectory and verifier feedback and proposes a skill. By default, the first candidate initializes the library. Later candidates must solve the failed instance and, when available, pass a check on a previously solved training instance. The plugin makes two passes over the training instances by default. [Method settings](baselines/evomoskill/method.toml)

The driver gives the generated skills to the student on test instances 5 and 6. Instance 4 is reserved for validation. Open a `SKILL.md` to read the instructions and a trial's `result.json` to check its `reward` and `passed` fields. A reward of 1 marks a pass.

```bash
config="evomoskill-$student"
find "output/skill_generation_results/$config/$task" -name SKILL.md
find "output/evaluation_log_v2_$student/$config/$task" -name result.json
```

Look for a completed trial for **each** test instance. If a trial is missing or has an incomplete agent log, the driver retries once. Check `output/full_split_runs/<model>/` for the task log and its `done/` markers. Rerun the same command to retry incomplete work.

## Run the full split

Omit `--tasks` to run all 19 families. With `--phase all` the driver generates skills for all selected families, then evaluates them. Use `--phase interleave` to finish both stages for each family before starting the next one. Use `--phase gen` or `--phase eval` to run a single stage.

```bash
python drive_full_split.py --model "$student" --methods evomoskill \
  --phase interleave --workers 1
```

The split assigns 51 instances to training, 18 to validation and 26 to testing. The driver uses the training and test partitions. If you compare training settings, evaluate those choices on the validation instances before running the test phase. [Instance assignments](split_full.json) · [Trajectory and skill diagnostics](evaluation/trajectory/RUN_GUIDE.md)
