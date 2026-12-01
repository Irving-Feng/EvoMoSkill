<div align="center">

# EvoMoSkill

**Evolving a Mixture-of-Skills for LLM Agents**

[![arXiv](https://img.shields.io/badge/arXiv-2611.35621-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.35621)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![MIT license](https://img.shields.io/badge/License-MIT-287D66)](LICENSE)

[Paper](https://arxiv.org/abs/2611.35621) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Run a benchmark](#run-a-benchmark)

</div>

EvoMoSkill learns **which instructions an agent should follow and when they apply**. Every task gets a shared skill. A router can add one specialist's procedure when the task calls for it. During training, the student model stays frozen while an optimizer uses failed attempts to revise the Markdown instructions and their routing scopes.

![The single search rule finds the apple but misses the cup. For each task, ⊕ joins the shared skill with the selected expert's instructions, helping the agent find both objects.](docs/figures/evomoskill-motivation.png)

## Quick start

Train your first library on **ALFWorld**. The student reads a description of a room and issues text commands to carry out a household task. The optimizer studies its attempts and edits the instructions it will receive on the next task. You need Python 3.10 or later and access to OpenAI-compatible chat services for the student and optimizer. The two roles can share an endpoint.

### 1. Install EvoMoSkill

```bash
git clone https://github.com/Irving-Feng/EvoMoSkill.git
cd EvoMoSkill
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[alfworld]"
evomoskill-doctor
```

Look for `EvoMoSkill doctor: OK`. To explore what a library looks like before connecting models, try the [offline library example](docs/guide/installation.md#try-the-library-interface-offline).

### 2. Connect the student and optimizer

```bash
cp .env.example .env
```

Edit these entries in `.env`. Use each service's API base URL and model deployment ID. Fill in its API key if authentication is required.

```dotenv
# Student that acts in the simulated household
EVOMOSKILL_TARGET_BASE_URL=http://localhost:8000/v1
EVOMOSKILL_TARGET_MODEL=your-student-model
EVOMOSKILL_TARGET_API_KEY=

# Optimizer that routes tasks, diagnoses failures and drafts skill edits
EVOMOSKILL_OPTIMIZER_BASE_URL=https://your-service.example/v1
EVOMOSKILL_OPTIMIZER_MODEL=your-optimizer-model
EVOMOSKILL_OPTIMIZER_API_KEY=
```

### 3. Download the games and check the split

```bash
export ALFWORLD_DATA="$PWD/data/alfworld"
alfworld-download --data-dir "$ALFWORLD_DATA"
evomoskill-doctor --benchmark alfworld --split-dir data/manifests/alfworld
```

The download supplies the games. The manifest selects **90 training, 24 validation and 134 unseen test games**. If you already have the data, point `ALFWORLD_DATA` at the directory containing `json_2.1.1/` and `logic/` and skip the download. The doctor reports split counts. To check the simulator before making model calls, [open one game](docs/guide/data.md#open-one-alfworld-game).

### 4. Evolve a library and read its instructions

```bash
evomoskill-train --config configs/paper/alfworld.yaml \
  --split_dir data/manifests/alfworld --out_root outputs/alfworld-first \
  --smoke --num_epochs 1
evomoskill-inspect outputs/alfworld-first
```

Choose a new output directory for each independent run. This command limits training to one epoch and at most 24 training games. Open `outputs/alfworld-first/shared.md` to read the instructions available in every game. For each active expert, `route_cards.json` describes when to use it, and `routed/<id>.md` contains its procedure. If the inspector reports zero active experts, the agent uses the shared skill alone.

## How it works

![EvoMoSkill framework showing task routing, credit assignment, paired evaluation, optimizer memory and the expert lifecycle](docs/figures/evomoskill-overview.png)

A poor answer can have different causes. The student might follow the right expert and miss a step, or it might follow an expert whose procedure belongs to a different task. **Credit-Assigned Gradient Descent (CreAGD)** uses the trajectory and active instructions to decide which edit to try.

1. **Locate the failure.** Assign feedback to the shared instructions, an expert's procedure or its routing scope.
2. **Propose a change.** Repair the relevant text, narrow or expand a scope, or draft a new expert for an uncovered family.
3. **Test the change.** Run the current and proposed instructions on the same affected tasks. Check gains and regressions across repeated trials and on validation tasks before accepting a revision.

[Method and protocol settings](docs/METHOD.md)

## Run a benchmark

For a full ALFWorld run, use the same prepared games and a fresh directory. The paper configuration trains for six epochs. Use validation performance to choose among runs or settings, then evaluate the selected run on the unseen test games.

```bash
evomoskill-train --config configs/paper/alfworld.yaml \
  --split_dir data/manifests/alfworld --out_root outputs/alfworld-full

evomoskill-eval --bench alfworld --lib_dir outputs/alfworld-full \
  --load_run_config --unseen_split data/manifests/alfworld \
  --out_root outputs/alfworld-eval --max_steps 50 --max_tokens 16384
```

Read `outputs/alfworld-eval/eval_summary.json` for the single-trial task success rate in `unseen.evomoskill.hard_acc`. [Training and evaluation guide](docs/REPRODUCTION.md)

| Benchmark | What to prepare |
| --- | --- |
| [SearchQA](docs/REPRODUCTION.md#use-searchqa-for-text-only-tasks) | Questions, contexts and accepted answers from the public dataset |
| [ScienceWorld](docs/guide/data.md#scienceworld) | Simulator and Java runtime |
| [SpreadsheetBench](docs/guide/data.md#spreadsheetbench) | Workbooks and an isolated environment for generated Python |
| [SkillLearnBench](benchmarks/SkillLearnBench/README.md) | Docker, task files and the benchmark's student and teacher services |

[Library format](docs/guide/library.md) · [CLI reference](docs/reference/cli.md) · [Environment variables](docs/reference/environment.md)

## Paper and citation

**EvoMoSkill: Evolving a Mixture-of-Skills for LLM Agents**

Kehua Feng, Yuqi Tang, Qiang Zhang, Keyan Ding, and Huajun Chen

arXiv:2611.35621 (cs.CL), 2026 · [Abstract](https://arxiv.org/abs/2611.35621) · [PDF](https://arxiv.org/pdf/2611.35621)

If you use EvoMoSkill in your research, please cite the paper:

```bibtex
@misc{feng2026evomoskillevolvingmixtureofskillsllm,
  title={EvoMoSkill: Evolving a Mixture-of-Skills for LLM Agents},
  author={Kehua Feng and Yuqi Tang and Qiang Zhang and Keyan Ding and Huajun Chen},
  year={2026},
  eprint={2611.35621},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2611.35621},
}
```

EvoMoSkill uses the [MIT License](LICENSE). The vendored SkillOpt runtime retains its [Microsoft MIT license](skillopt/LICENSE); the vendored SkillRL ALFWorld files retain their [Apache-2.0 license](skillopt/envs/alfworld/vendor/LICENSE). See [NOTICE](NOTICE) for attribution.
