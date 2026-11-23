# Installation

## Requirements

- Python 3.10 or newer
- An isolated virtual environment
- Benchmark-specific simulators, datasets, or workbooks only for workflows that need them
- Your own OpenAI-compatible model endpoints only for online training or evaluation

Run these commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The editable installation provides the `evomoskill-*` command-line tools. Base dependencies include `openpyxl` for SpreadsheetBench execution; optional workbook recalculation requires the `spreadsheet` extra.

## Optional dependencies

Install only the extras required by your workflow:

```bash
python -m pip install -e ".[searchqa]"       # SearchQA data materialization
python -m pip install -e ".[alfworld]"       # ALFWorld simulator
python -m pip install -e ".[scienceworld]"   # ScienceWorld + Java helper
python -m pip install -e ".[spreadsheet]"    # Optional workbook recalculation
python -m pip install -e ".[docs]"           # Documentation toolchain
```

The `dev` extra installs pytest, Ruff, and the build frontend. Installing a benchmark extra does not supply its external data payload; see the [data guide](data.md).

## Verify the installation offline

```bash
evomoskill-doctor
bash scripts/smoke.sh
```

The doctor checks Python, dependencies, packaged prompts, and runtime adapters. The smoke script runs the doctor and builds/reloads the toy library. Neither makes model calls.

To check a materialized split without contacting a model service:

```bash
evomoskill-doctor --benchmark searchqa --split-dir data/searchqa_split
```

The doctor can also check that model variables are present in the current process environment. It does not load `.env` itself or test endpoint reachability:

```bash
evomoskill-doctor --require-model-config --json
```

## Configure live services only when needed

Offline installation and diagnostics need no API key. For online training or evaluation, create a local environment file:

```bash
cp .env.example .env
```

Replace the placeholders with your own OpenAI-compatible student and teacher deployments:

```dotenv
EVOMOSKILL_TARGET_BASE_URL=http://localhost:8000/v1
EVOMOSKILL_TARGET_API_KEY=
EVOMOSKILL_TARGET_MODEL=your-student-model

EVOMOSKILL_OPTIMIZER_BASE_URL=https://teacher.example.invalid/v1
EVOMOSKILL_OPTIMIZER_API_KEY=your-local-secret
EVOMOSKILL_OPTIMIZER_MODEL=your-teacher-model
```

Process-environment values take precedence over `.env`. Training and evaluation read only this repository's `.env`, or the file named by `EVOMOSKILL_ENV_FILE`; they do not search ancestor directories. Persisted training configurations redact both API-key fields, but other logs and outputs are not generally sanitized.

Never commit `.env`, credentials, generated outputs, or private user libraries. Live calls can incur provider charges. Continue with the [offline and online quick starts](quickstart.md).
