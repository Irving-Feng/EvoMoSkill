# Benchmark splits

Each directory under `manifests/` fixes the task IDs for one benchmark. The trainer reads `train/items.json` for skill updates and `val/items.json` for held-out checks. The evaluator reads `test/items.json` from the split root you pass to `--unseen_split`.

| Manifest | Train | Validation | Test | What the IDs identify |
| --- | ---: | ---: | ---: | --- |
| [ALFWorld](manifests/alfworld) | 90 | 24 | 134 | Games with paths relative to `ALFWORLD_DATA` |
| [ScienceWorld](manifests/scienceworld) | 60 | 18 | 149 | Simulator task and variation pairs |
| [SearchQA](manifests/searchqa) | 400 | 200 | 1,400 | Questions to join to the SearchQA dataset |
| [SpreadsheetBench](manifests/spreadsheetbench) | 80 | 40 | 280 | Workbook tasks and the cells used for scoring |

For the ALFWorld quick start, set `ALFWORLD_DATA` to the game installation directory and pass `data/manifests/alfworld` as the split root. The doctor reports the number of games selected for each phase.

```bash
evomoskill-doctor --benchmark alfworld --split-dir data/manifests/alfworld
```

For SearchQA, materialize the question text, contexts and answers before training. Run these commands from the repository root.

```bash
evomoskill-materialize-searchqa --output-dir data/searchqa_split
evomoskill-doctor --benchmark searchqa --split-dir data/searchqa_split
```

ScienceWorld and SpreadsheetBench also read their splits directly from `data/manifests/<benchmark>`. The `alfworld_seen` and `scienceworld_seen` directories support an additional evaluation on seen environments. [Benchmark setup and data sources](../docs/guide/data.md)
