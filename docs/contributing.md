# Contributing

Contributions should preserve EvoMoSkill's central invariants: the student LLM remains frozen, benchmark scorers remain unchanged, and test data is reserved for final evaluation of an unchanged user-selected library.

## Set up a development environment

Follow the [installation guide](guide/installation.md), including the development extra:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Use focused, reproducible changes. Update documentation and tests when behavior, commands, configuration, or library formats change.

## Run offline checks

Run commands from the repository root.

### Lint

```bash
python -m ruff check . --exclude build --select E9,F63,F7,F82
```

This is the substantive-error gate for syntax errors, invalid comparisons, undefined names, and related correctness issues. Do not run repository-wide automatic fixes across vendored modules. New or rewritten standalone modules should additionally pass configured `E`, `F`, `I`, and `W` rules.

### Focused hermetic tests

```bash
python -m pytest -q
```

The default pytest configuration excludes tests marked `integration` or `live`. Run those only when you have explicitly supplied their external dependencies.

### Installation and offline workflow

```bash
evomoskill-doctor
bash scripts/smoke.sh
```

The doctor checks installation, packaged prompts, and adapters without model calls. The smoke script runs the doctor and offline toy example.

## Keep online runs explicit

The following command is **not** an offline check:

```bash
bash scripts/smoke.sh --online
```

It performs offline checks and then starts reduced SearchQA training using live student and teacher services. It can download data and incur provider charges. Use your own endpoints and quotas, and never make it a prerequisite for an ordinary offline or documentation-only contribution.

Smoke, `--limit`, and `--stride` runs validate execution only. Do not describe them as full training, final evaluation, or reproduction of a benchmark outcome.

## Protect data and evaluation integrity

- Use training tasks for rollouts, attribution, candidate generation, and paired training gates.
- Use validation tasks for held-out candidate checks and all library selection.
- Use test tasks only for final evaluation of the selected, unchanged library.
- Never send test tasks or answers to the teacher, use them for scope updates or optimizer memory, or select a library on test output.
- Keep diagnostics, full training, and final evaluation clearly distinguished.
- Record your own configuration and environment details without publishing credentials or machine-specific paths.

## Security and generated files

Never commit `.env`, API keys, endpoint credentials, generated outputs, private data, benchmark payloads, or user-trained libraries. Use placeholders in examples. Benchmark adapters that execute generated code or shell actions should run only in a disposable, least-privilege environment without sensitive mounted credentials.

## Documentation policy

Public documentation is method-source documentation. Do not add trained skill assets, checkpoint references, benchmark scores, intermediate outcomes, narratives about particular runs, or comparisons against other methods. Model names in examples should be placeholders such as `your-student-model` and `your-teacher-model`. Evaluation examples must use an explicit user library path through `--lib_dir` or the generic wrapper's `<library-dir>` argument.

## Before submitting

- Keep the change scoped and explain its observable behavior.
- Run relevant offline checks; state any checks not run.
- Add or update hermetic regression tests for code changes when practical.
- Verify documented commands and paths match current CLIs.
- Do not include secrets, local absolute paths, private data, generated skill assets, or unsupported performance claims.
- Preserve third-party licenses and attribution.
