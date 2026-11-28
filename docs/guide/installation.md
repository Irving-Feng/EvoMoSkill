# Install EvoMoSkill

Use Python 3.10 or later. Clone the repository and activate a virtual environment so that the commands below use the same Python and packages.

```bash
git clone https://github.com/Irving-Feng/EvoMoSkill.git
cd EvoMoSkill
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[alfworld]"
evomoskill-doctor
```

The `alfworld` extra installs the simulator for the household-task quick start. Look for `EvoMoSkill doctor: OK` to confirm that Python can load the core modules checked by the doctor and that the packaged prompts are present.

## Choose dependencies for another workflow

Install extras in the same environment. For example, `python -m pip install -e ".[searchqa]"` adds the SearchQA dataset reader. Use `python -m pip install -e .` for library inspection alone.

| Extra | What it adds |
| --- | --- |
| `alfworld` | ALFWorld simulator and configuration dependencies |
| `searchqa` | Dataset reader for preparing SearchQA questions |
| `scienceworld` | ScienceWorld simulator and a Java runtime helper |
| `spreadsheet` | Optional formula recalculation for SpreadsheetBench workbooks |
| `dev` | pytest, Ruff and the package build tool |
| `docs` | MkDocs and the Material theme |

Simulator files and workbooks have benchmark-specific setup steps. [Prepare benchmark data](data.md)

## Try the library interface offline

```bash
python examples/build_toy_library.py --output outputs/toy_library
evomoskill-inspect outputs/toy_library --hashes
```

The example builds one shared skill and two experts. It reloads them and checks the text an agent would receive with and without an expert. Open `outputs/toy_library/shared.md` and compare it with one of the Markdown files under `routed/`. To learn instructions from tasks, continue with the [ALFWorld quick start](quickstart.md).
