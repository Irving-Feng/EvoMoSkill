# Data Preparation

EvoMoSkill ships split manifests but not bulk benchmark payloads. Dataset rows, simulator files, workbooks, model weights, credentials, and generated outputs remain external. No trained artifacts or benchmark result claims are included.

## Split layout and sizes

```text
data/
├── manifests/
│   ├── alfworld/          # train 90, val 24, test 134 (unseen)
│   ├── alfworld_seen/     # optional seen evaluation
│   ├── scienceworld/      # train 60, val 18, test 149
│   ├── scienceworld_seen/ # optional seen evaluation
│   ├── searchqa/          # ID-only manifests: 400 / 200 / 1,400
│   └── spreadsheetbench/  # train 80, val 40, test 280
├── searchqa_split/        # generated materialization (ignored)
├── spreadsheetbench/  # external workbooks (ignored)
└── alfworld/              # optional local ALFWORLD_DATA location (ignored)
```

Default CLI paths refer to these directories. `--split_dir` and `--unseen_split` can point to another materialization of the same manifests.

## SearchQA

Install the data extra and materialize the included IDs:

```bash
python -m pip install -e ".[searchqa]"
evomoskill-materialize-searchqa --output-dir data/searchqa_split
```

This downloads `lucadiliello/searchqa` and writes:

```text
data/searchqa_split/{train,val,test}/items.json
```

Each item has `id`, `question`, `context`, and `answers`. To avoid a network dataset download, supply previously obtained local parquet files:

```bash
evomoskill-materialize-searchqa \
  --local-data-dir /path/to/parquet \
  --output-dir data/searchqa_split
```

Deterministic family labels use question text only, never gold answers. Rebuild or verify the packaged family map with:

```bash
python scripts/build_searchqa_families.py
python scripts/build_searchqa_families.py --check
```

## ALFWorld

Install the simulator and obtain the official TextWorld game data:

```bash
python -m pip install -e ".[alfworld]"
export ALFWORLD_DATA=/path/to/alfworld
```

The directory must contain `json_2.1.1/train`, `json_2.1.1/valid_seen`, and `json_2.1.1/valid_unseen`. Manifest `gamefile` values are relative to this root. Teacher reference trajectories, when configured, are read from official sibling `traj_data.json` files.

## ScienceWorld

Install simulator and Java runtime dependencies:

```bash
python -m pip install -e ".[scienceworld]"
```

Split items contain task name, variation, family, and split. The runtime creates one simulator environment per item. A compatible system Java installation also works; `jdk4py` is used when available. Training rejects exact train/validation episode overlap.

## SpreadsheetBench

Obtain the external workbook payload and follow its official usage terms. Preserve this layout:

```text
data/spreadsheetbench/
└── spreadsheet/
    └── <task-id>/
        ├── ..._input.xlsx / ..._init.xlsx / initial.xlsx
        └── ..._answer.xlsx / ..._golden.xlsx / golden.xlsx
```

Pass another root with `--sb_data_root` or `EVOMOSKILL_SB_DATA_ROOT` when needed. Manifests retain instructions, instruction type, answer sheet, and answer positions required by the scoring adapter; workbook binaries remain external. Generated code executes locally, so use an isolated environment.

Base installation includes `openpyxl`. Optional recalculation support is available with:

```bash
python -m pip install -e ".[spreadsheet]"
```

## Train/validation/test discipline

- `train`: student execution, failure attribution, candidate generation, scope updates, and paired training gates.
- `val`: held-out candidate checks and all library selection.
- `test`: final evaluation of the selected, unchanged library only.
- Test tasks and answers must not be supplied to the teacher, used in routing-scope updates or optimizer memory, or used to choose a library.
- Reduced `--limit`, `--stride`, or `--smoke` runs are pipeline checks, not benchmark outcome demonstrations.

## Verify without model calls

```bash
python scripts/doctor.py --benchmark searchqa --split-dir data/searchqa_split
python scripts/doctor.py --benchmark alfworld --split-dir data/manifests/alfworld
python scripts/doctor.py --benchmark scienceworld --split-dir data/manifests/scienceworld
python scripts/doctor.py --benchmark spreadsheetbench --split-dir data/manifests/spreadsheetbench
```

A successful doctor check validates installation and readable split files; it does not contact model endpoints or execute benchmark tasks.
