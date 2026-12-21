# AGENTS.md — orientation for coding agents

Audio-based doorbell detection: a pattern-matching detector on a Raspberry Pi, a
DVC-managed ML pipeline that trains a log-mel CNN, and ESP32-S3 firmware that runs
the quantized int8 model on-device. **Read `README.md` first** (architecture,
parameters, stage list) and **`CLAUDE.md`** (working notes and gotchas) before
changing anything. This file only carries what an agent needs to avoid expensive
mistakes on day one.

## Environment

- Python is managed with **uv** — always run Python via `uv run`, never bare `python`.
- `ffmpeg`/`ffprobe` must be installed on any host running the pipeline.
- Credentials live in the git-ignored `.env` (Label Studio, S3/Garage, MLflow).
  Load them before any dvc command: `set -a; source .env; set +a`.
  Never commit `.env` or print its values.
- **This dev machine has 8 GB RAM and no GPU. Do not run full training here** —
  an STFT run took it down once. Full runs belong on the Jetson AGX Orin:
  `ops/agx/agx.sh deploy && ops/agx/agx.sh start` (see "Training on the AGX" in
  `CLAUDE.md`). `deploy` only fast-forwards over SSH: **never amend or rebase
  commits the AGX may already have.**
- Label Studio, the S3 store and MLflow are self-hosted on the LAN. If they are
  unreachable from where you are, stages that need them (`fetch_labeled_data`,
  `download_audio`, MLflow logging) will fail — that is environmental, not a bug.

## Commands

```bash
set -a; source .env; set +a     # credentials first
uv run dvc repro                # run whatever is stale (labels NOT re-fetched)
uv run dvc repro --dry          # show what would run, change nothing
uv run dvc status               # what is stale and why
PYTHONPATH=./src:. uv run pytest tests/
./src/inspect_dataset.sh        # browse chunks by prediction outcome (Spotlight)
```

## Gotchas that have cost real time (details in CLAUDE.md)

- **Never `dvc repro -f` without `-s`.** It forces the whole upstream chain
  including `fetch_labeled_data`, which fails when Label Studio is unreachable.
  To re-run just training: `uv run dvc repro -f -s train_model quantize_model evaluate_quantized`.
- **Always `dvc exp run --temp` for variant sweeps.** A plain `dvc exp run`
  rewrites `params.yaml` in the workspace, stages the rewrite into git, and
  leaves HEAD detached. `-S key=value` overrides; `-S +key=value` adds a new key.
- **`feature_extraction.features_dir` must be distinct per geometry.** A stamped
  `feature_config.json` makes the pipeline refuse mismatched arrays — do not
  work around that guard, give each variant its own directory.
- **`select_chunks` runs before `extract_features` and takes no feature params.**
  Anything that changes *which* chunks exist belongs there; everything downstream
  reuses its cache.
- **`val_f1_score` (± `_std`) on the training run is the only honest
  generalization estimate.** `insample_full_*`, `float_insample_*` and
  `int8_insample_*` are fit checks or float-vs-int8 deltas, never performance
  claims. The shipped model is refit on 100% of the data and has no holdout.
- **Per-chunk error analysis goes through `data/predictions/oof_predictions.csv`**
  (out-of-fold, cannot be recomputed after the fact) and `src/provenance.py`
  (the single definition of where a chunk came from). Join through it; do not
  re-pick manifest columns.
- **After a retrain, re-mine hard negatives by hand** (`src/mine_hard_negatives.py`,
  command in its docstring) and commit `mining/external_scores.csv`. It is
  deliberately not a DVC stage (it would be a dependency cycle) and defaults to
  off (`hard_negatives.share: 0`).
- **The ESP32 firmware does not read the root `.env`.** `firmware/esp32-sense/`
  has its own README and `.env.esp32`; WiFi/MQTT/S3 credentials are compiled into
  the binary at build time, so changing storage means rebuilding and reflashing.
  Read the firmware README before touching anything there.
- **Training metrics live in MLflow** (experiment `doorbell-detector`), not in
  `dvc metrics`. Run names are `<head>-<feature_type>@<commit>`; the int8 child
  run carries `-int8`.

## Layout

| Path | What it is |
|------|------------|
| `src/` | DVC pipeline stages and shared helpers |
| `dvc.yaml`, `params.yaml` | pipeline definition and all tunable parameters |
| `data_collection/` | what runs on the Pi (detector, collector, systemd units) |
| `firmware/esp32-sense/` | ESP32-S3 firmware (own README, own `.env.esp32`) |
| `ops/agx/` | scripts for training on the Jetson AGX |
| `tests/` | unit tests for the pipeline scripts |
| `mining/external_scores.csv` | mined hard-negative scores, committed to git |
| `CLAUDE.md` | detailed working notes and gotchas — keep reading it |
