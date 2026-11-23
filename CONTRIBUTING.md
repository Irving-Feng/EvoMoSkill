# Contributing to EvoMoSkill

Thank you for improving EvoMoSkill. Keep changes scoped, tested, and free of private infrastructure, generated data, and trained artifacts.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Run focused checks from the repository root:

```bash
PYTHONPATH=. python -m pytest -q tests/test_library.py
python -m compileall evomoskill scripts tests
python -m ruff check . --exclude build --select E9,F63,F7,F82
```

The focused hermetic adapter/configuration suite is:

```bash
python -m pytest -q
```

Also check installation and the offline toy workflow:

```bash
evomoskill-doctor
bash scripts/smoke.sh
```

The default pytest configuration excludes tests marked `integration` or `live`. Run those only with explicitly supplied external dependencies; they are not required for ordinary offline changes.

## Contribution guidelines

- Preserve the train/validation/test boundary. Test tasks must never be used for skill proposals, routing updates, candidate selection, or library selection.
- Keep the student frozen. Skill optimization should change documents, routing scopes, and optimizer state rather than model weights.
- Preserve paired candidate/incumbent evaluation and regression checks when changing the optimizer.
- Add deterministic offline tests for bug fixes and new behavior. Tests requiring credentials, hosted models, external data, or simulators must be optional and skipped by default.
- Use type hints and concise docstrings for public APIs. Follow surrounding code style and keep benchmark-specific logic behind the benchmark dispatch layer.
- Do not commit `.env`, credentials, internal endpoints, machine-specific paths, generated datasets, rollout logs, workbook outputs, user-trained libraries, or large run directories.
- Update configuration, CLI, and pipeline documentation whenever behavior or defaults change.
- Keep the documentation free of benchmark outcome claims and comparisons against other methods. Describe generic protocol and usage instead.
- Preserve third-party licenses and attribution, including the vendored SkillOpt runtime license.

## Online checks are explicit

The following command is **not** an offline check:

```bash
bash scripts/smoke.sh --online
```

It performs offline checks and then starts reduced SearchQA training using live student and teacher services. It can download data and incur provider charges. Use your own endpoints and quotas; never make this command a prerequisite for an offline or documentation-only contribution.

Smoke, `--limit`, and `--stride` runs validate execution only. Do not describe them as full training, final evaluation, or reproduction of a benchmark outcome.

## Before submitting

- Keep the change scoped and explain observable behavior.
- Run relevant offline checks and state any checks not run.
- Add or update hermetic regression tests for code changes when practical.
- Verify documented commands and paths match current CLIs.
- Use placeholder deployment IDs such as `your-student-model` and `your-teacher-model` in examples.
- Do not include secrets, local absolute paths, private data, generated skill assets, or unsupported performance claims.

## Security reports

Do not disclose vulnerabilities or leaked credentials in a public issue. See [SECURITY.md](SECURITY.md).
