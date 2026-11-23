# Choose a training configuration

For a first ALFWorld library, apply the training CLI's reduced-budget preset to [paper/alfworld.yaml](paper/alfworld.yaml). After preparing the games and model endpoints, run one epoch from the repository root.

```bash
evomoskill-train --config configs/paper/alfworld.yaml \
  --split_dir data/manifests/alfworld --out_root outputs/alfworld-first \
  --smoke --num_epochs 1
```

For a short text-only run, [quickstart/searchqa.yaml](quickstart/searchqa.yaml) supplies the SearchQA settings. Use the materialized `data/searchqa_split` as its split root. [First ALFWorld run](../docs/guide/quickstart.md) · [SearchQA setup](../docs/guide/data.md#searchqa)

For the full protocol, choose the YAML for your benchmark. `kmax` limits how many active experts the library can hold.

| Configuration | Epochs | `kmax` |
| --- | ---: | ---: |
| [ALFWorld](paper/alfworld.yaml) | 6 | 7 |
| [ScienceWorld](paper/scienceworld.yaml) | 6 | 11 |
| [SearchQA](paper/searchqa.yaml) | 4 | 6 |
| [SpreadsheetBench](paper/spreadsheetbench.yaml) | 4 | 4 |

To try a variant, copy a YAML into `configs/local/` and pass its path to `--config`. Set service URLs and deployment IDs in `.env`. The training directory's `config.json` records the resolved settings. [Configuration precedence and optional inputs](../docs/guide/configuration.md) · [Full training and evaluation commands](../docs/REPRODUCTION.md)
