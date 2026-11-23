<div align="center">

![A single search rule helps the agent find the apple but miss the cup. Routing to different experts lets the agent complete both tasks.](docs/figures/evomoskill-motivation.png)

# EvoMoSkill

**Evolving a Mixture-of-Skills for LLM Agents**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![MIT license](https://img.shields.io/badge/License-MIT-287D66)](LICENSE)

[Quick start](#quick-start) · [How it works](#how-it-works) · [Reproduce the protocol](#reproduce-the-protocol)

</div>

EvoMoSkill learns **which instructions an agent should follow, and when**. Every task gets a shared skill. A router can add one expert when the task calls for a specialized procedure. The student model stays frozen. What changes during training is a library of readable Markdown skills and the descriptions that tell the router when to use them.

## Quick start

Train your first library on **SearchQA**. Its text-only tasks let you try skill evolution without setting up a simulator. You need Python 3.10 or later and two OpenAI-compatible chat deployments (student and optimizer). The training and evaluation steps make model calls.

### 1. Install and check the CLI

```bash
git clone https://github.com/Irving-Feng/EvoMoSkill.git
cd EvoMoSkill
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[searchqa]"
evomoskill-doctor
```

Look for `EvoMoSkill doctor: OK`. To try the library interface before connecting a model, run this offline example. It constructs a small synthetic library and shows how shared and expert instructions fit together.

```bash
python examples/build_toy_library.py --output outputs/toy_library
evomoskill-inspect outputs/toy_library
```

### 2. Connect the student and optimizer

```bash
cp .env.example .env
```

Edit the following entries in `.env`. Use the base URL and deployment ID exposed by each service. Supply a key when the service requires authentication. The two roles may share an endpoint.

| Role | Base URL | Model ID | API key |
| --- | --- | --- | --- |
| Student executes tasks | `EVOMOSKILL_TARGET_BASE_URL` | `EVOMOSKILL_TARGET_MODEL` | `EVOMOSKILL_TARGET_API_KEY` |
| Optimizer diagnoses failures, drafts edits and routes tasks | `EVOMOSKILL_OPTIMIZER_BASE_URL` | `EVOMOSKILL_OPTIMIZER_MODEL` | `EVOMOSKILL_OPTIMIZER_API_KEY` |

### 3. Prepare the SearchQA splits

```bash
evomoskill-materialize-searchqa --output-dir data/searchqa_split
evomoskill-doctor --benchmark searchqa --split-dir data/searchqa_split
```

The first command joins the repository’s split IDs to the public SearchQA questions, contexts and answers. The second should find **400 training, 200 validation and 1,400 test items**. If you already have the source Parquet shards, add `--local-data-dir /path/to/shards` to the first command.

### 4. Evolve a library and inspect it

```bash
evomoskill-train --config configs/quickstart/searchqa.yaml \
  --split_dir data/searchqa_split --out_root outputs/searchqa-first \
  --smoke --num_epochs 1
evomoskill-inspect outputs/searchqa-first
```

Use a fresh output directory for a cold start. The trainer runs the student on training questions, diagnoses failures and tests proposed edits. Open `outputs/searchqa-first/shared.md` to read the shared skill. Accepted experts appear under `routed/`, with their scopes in `route_cards.json`. A short run can finish with zero accepted experts. The directory containing `library.json` is the library you can reload.

## How it works

![EvoMoSkill framework showing task routing, credit assignment, paired evaluation, optimizer memory and the expert lifecycle](docs/figures/evomoskill-overview.png)

A failed task can expose a missing step in an expert or a suitable expert that the router never selected. **Credit-Assigned Gradient Descent (CreAGD)** uses the execution trace to decide where an edit belongs.

1. **Assign feedback.** The optimizer examines the task, trajectory and active instructions. It identifies a shared rule, an expert procedure or a routing scope that could explain the failure.
2. **Draft a targeted edit.** It can revise a rule, propose an expert for an uncovered family or adjust when an existing expert applies. Earlier drafts and their outcomes guide later proposals.
3. **Compare on the affected tasks.** The candidate and current library face the same tasks. Shared edits have a wider evaluation scope than family-specific edits. Repeated comparisons, regression checks and held-out validation guide acceptance.

[Read the method and protocol settings →](docs/METHOD.md)

## Reproduce the protocol

For a full SearchQA run, use the paper configuration and a new directory. Use validation to select the library before evaluating on the test split.

```bash
evomoskill-train --config configs/paper/searchqa.yaml \
  --split_dir data/searchqa_split --out_root outputs/searchqa-full

evomoskill-eval --bench searchqa --lib_dir outputs/searchqa-full \
  --load_run_config --unseen_split data/searchqa_split \
  --out_root outputs/searchqa-eval --max_steps 1 --max_tokens 16384
```

The default single-trial evaluation writes `outputs/searchqa-eval/eval_summary.json`. Store each run under `outputs/` to keep generated skills, trajectories and metrics local.

| Run another benchmark | What to prepare |
| --- | --- |
| [ALFWorld](configs/paper/alfworld.yaml) | The simulator and official game files |
| [ScienceWorld](configs/paper/scienceworld.yaml) | The simulator and a Java runtime |
| [SpreadsheetBench](configs/paper/spreadsheetbench.yaml) | The benchmark workbooks and an isolated environment for generated Python |
| [SkillLearnBench](benchmarks/SkillLearnBench/README.md) | Docker and the external task payload, using the separate integration |

[Data preparation](docs/guide/data.md) · [Training and evaluation](docs/REPRODUCTION.md) · [Library format](docs/guide/library.md) · [CLI reference](docs/reference/cli.md)

EvoMoSkill is released under the [MIT License](LICENSE). The vendored SkillOpt runtime retains its [Microsoft MIT license](skillopt/LICENSE). Third-party attribution is listed in [NOTICE](NOTICE).
