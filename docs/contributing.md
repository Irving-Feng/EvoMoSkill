# Check a change locally

Run these commands from the repository root in an active virtual environment. Install `python -m pip install -e ".[dev]"` for code changes or `python -m pip install -e ".[docs]"` for the documentation site.

## Test the affected behavior

```bash
python -m pytest -q tests/test_library.py
python -m pytest -q
python -m ruff check . --exclude build --select E9,F63,F7,F82
```

The first command exercises library state, persistence and prompt composition. The second runs the default offline suite, including the benchmark adapters and configuration checks. Cases marked `integration` or `live` need external data, simulators or model services.

For changes to packaging or the CLI, run `evomoskill-doctor`. For an end-to-end check of the library format, run `bash scripts/smoke.sh`. The script builds and reloads a toy library in `outputs/toy_library/`.

## Preview a documentation change

```bash
python -m mkdocs build --strict
python -m mkdocs serve
```

Open the local address printed by MkDocs. Follow the edited instructions from the directory specified on the page and check that the example produces the file or behavior the reader is looking for.

## Change training or evaluation

Use synthetic tasks for offline regression tests. For optimizer changes, exercise both candidate acceptance and rejection and compare the candidate and current library on the same tasks. Keep the split roles explicit in new adapters. Training generates proposals, validation guides selection and the test split scores the selected library.
