# Train your first ALFWorld skill library

In ALFWorld, the student receives a household goal, reads a room description and issues text commands. After training attempts, EvoMoSkill examines failures and tests changes to the instructions that guide the student. This walkthrough trains for one epoch, then shows you where to find those instructions.

## 1. Install the simulator and get the games

From the repository root in an active Python 3.10+ virtual environment, install the ALFWorld extra and download the game files. [Installation](installation.md)

```bash
python -m pip install -e ".[alfworld]"
export ALFWORLD_DATA="$PWD/data/alfworld"
alfworld-download --data-dir "$ALFWORLD_DATA"
evomoskill-doctor --benchmark alfworld --split-dir data/manifests/alfworld
```

If you already have the games, set `ALFWORLD_DATA` to their root and skip the download. It should contain `json_2.1.1/` and `logic/`. The doctor should report **90 training, 24 validation and 134 unseen test games**. You can also [open one game](data.md#open-one-alfworld-game) to verify that the simulator can read the data.

## 2. Connect the student and optimizer

```bash
cp .env.example .env
```

In `.env`, set `EVOMOSKILL_TARGET_BASE_URL` and `EVOMOSKILL_TARGET_MODEL` to the endpoint and deployment ID for the student. Set `EVOMOSKILL_OPTIMIZER_BASE_URL` and `EVOMOSKILL_OPTIMIZER_MODEL` for the model that diagnoses failures, drafts edits and routes tasks. Both roles use OpenAI-compatible chat endpoints and can share a service. Fill in each role's `_API_KEY` if the service requires one.

## 3. Train for one epoch

```bash
evomoskill-train --config configs/paper/alfworld.yaml \
  --split_dir data/manifests/alfworld --out_root outputs/alfworld-first \
  --smoke --num_epochs 1
```

Choose a new directory for each independent run. `--smoke` limits the training pool to 24 games and reduces the work per batch. The trainer still calls both models and may replay games to compare a proposed edit with the current instructions. The 24 validation games are available for held-out checks.

## 4. Read the skills

```bash
evomoskill-inspect outputs/alfworld-first
```

Open `shared.md` in the run directory for the instructions the student receives in every game. For each active expert, `route_cards.json` describes which goals it serves and `routed/<id>.md` contains its procedure. A short run can finish with the shared skill alone.

To train on the full split and score the selected library in unseen environments, follow [Train and evaluate](../REPRODUCTION.md).
