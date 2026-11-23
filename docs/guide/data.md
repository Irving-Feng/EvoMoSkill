# Prepare benchmark data

Prepare only the benchmark you plan to run. The split root identifies the tasks used for training, validation and testing. ALFWorld and SpreadsheetBench also need the files those tasks refer to. Run the commands from the repository root.

## ALFWorld

EvoMoSkill reads the training, validation and unseen game IDs from `data/manifests/alfworld/`. The simulator reads the game files from `ALFWORLD_DATA`. Run the downloader once, or point `ALFWORLD_DATA` at an existing installation containing `json_2.1.1/` and `logic/`. [Official ALFWorld downloader](https://github.com/alfworld/alfworld/blob/master/scripts/alfworld-download)

```bash
python -m pip install -e ".[alfworld]"
export ALFWORLD_DATA="$PWD/data/alfworld"
alfworld-download --data-dir "$ALFWORLD_DATA"
evomoskill-doctor --benchmark alfworld --split-dir data/manifests/alfworld
```

Expect 90 training, 24 validation and 134 unseen test items. The game paths in the manifests are relative to `ALFWORLD_DATA`. The official download also provides reference trajectories beside each game.

### Open one ALFWorld game

To check that the simulator can start a game, open the first training item and print its initial observation. This works before you configure a model.

```bash
python - <<'PY'
import json
import os
from pathlib import Path

import textworld

manifest = Path("data/manifests/alfworld/train/items.json")
first_game = json.loads(manifest.read_text())[0]["gamefile"]
game = textworld.start(str(Path(os.environ["ALFWORLD_DATA"]) / first_game))
try:
    print(game.reset().feedback)
finally:
    game.close()
PY
```

## SearchQA

```bash
python -m pip install -e ".[searchqa]"
evomoskill-materialize-searchqa --output-dir data/searchqa_split
evomoskill-doctor --benchmark searchqa --split-dir data/searchqa_split
```

The materializer looks up each manifest ID in the source dataset and writes `train/items.json`, `val/items.json` and `test/items.json`. Each row contains an ID, question, context and accepted answers. Expect 400, 200 and 1,400 rows respectively. [SearchQA source dataset](https://huggingface.co/datasets/lucadiliello/searchqa)

If you already have the source Parquet shards for train, validation and test, add `--local-data-dir /path/to/parquet` to the materializer command. To verify the packaged routing-family labels against the materialized question text, run `python scripts/build_searchqa_families.py --check`.

## ScienceWorld

```bash
python -m pip install -e ".[scienceworld]"
evomoskill-doctor --benchmark scienceworld --split-dir data/manifests/scienceworld
```

The manifest names the task and variation to load for each episode. The simulator needs Java. The extra installs `jdk4py`, and the adapter can also use a system Java installation.

## SpreadsheetBench

Download the benchmark workbooks and place their `spreadsheet/` directory under `data/spreadsheetbench/`. Each task ID should have its own directory containing the input workbook and matching answer workbook. The manifest supplies the instruction, sheet and cells to score. [SpreadsheetBench dataset](https://huggingface.co/datasets/KAKA22/SpreadsheetBench) · [Upstream benchmark](https://github.com/RUCKBReasoning/SpreadsheetBench)

```text
data/spreadsheetbench/spreadsheet/<task-id>/
```

For a different location, set `sb_data_root` in the training YAML and pass `--sb_data_root` to `evomoskill-eval`. Both point to the parent of `spreadsheet/`. The base package installs `openpyxl`. To enable optional formula recalculation, install `python -m pip install -e ".[spreadsheet]"`. Run workbook tasks in an isolated environment because the agent executes generated Python.

## Check the split

The doctor reads the three split files and reports their counts. For SpreadsheetBench, for example, run `evomoskill-doctor --benchmark spreadsheetbench --split-dir data/manifests/spreadsheetbench`. The first rollout is where the adapter opens a particular game or workbook. [Manifest counts and file layout](https://github.com/Irving-Feng/EvoMoSkill/blob/main/data/README.md)
