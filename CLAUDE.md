# Doorbell Detector — Project Guide

## What This Is

Audio-based doorbell detection system running on a Raspberry Pi. The project has two
main modes: an ML-based collector (`data_collection/data_collector.py`) and a
pattern-matching detector (`data_collection/detector.py`), deployed as a systemd
service. Alongside the Pi scripts lives a DVC-managed ML pipeline (`src/`, `dvc.yaml`)
that pulls labels from Label Studio and raw audio from a self-hosted MinIO S3 bucket,
trains a small log-mel CNN, and exports an int8 TFLite model sized for an ESP32-S3.
`firmware/esp32-sense/` is that ESP32-S3 firmware (PlatformIO): MQTT-triggered PDM
recording to SD, on-device int8 inference, SigV4 upload to S3, OTA. See
"ESP32 Firmware" below.
The XGBoost head is still selectable (`training.head`) but is now the baseline, not
the default. README.md is the human-facing counterpart to this file: it carries the
full parameter reference and the per-stage command list.

## ML Data Pipeline (DVC)

`uv run dvc repro` runs the full chain:
`fetch_labeled_data` (Label Studio CSV export) → `convert_labeled_data` →
`download_audio` (S3) → `extract_data_quality` / `augmentation` (SNR-mixed synthetic
`front_doorbell` samples) → `select_chunks` (chunking + balancing) →
`extract_features` → `draw_data` (slicing) → `train_model` (MLflow) →
`quantize_model` (int8 TFLite) → `evaluate_quantized` (gate + MLflow).

- **A feature/model variant is a parameter, not a branch.** `feature_extraction.type`
  picks an entry in `src/features.py` (`mfcc`, `logmel`, `stft`, `yamnet`) which owns
  both the transform and the matching chunk slicer; `training.head` picks `cnn` or
  `xgboost`. Sweep with `dvc exp run -S`, not by forking dvc.yaml. Historic branches
  (`cnn-mfcc`, `cnn-spectrogram`, `yamnet-features`, `stft-spectrogram-features`,
  `cnn-logmel`, `esp32-logmel`) each hard-coded one combination; they are superseded.
- **`balanced_data.h5` holds one contiguous float32 array, nothing else.** Chunks used
  to be a pandas object column of per-row arrays, which PyTables pickled into bytes that
  differed run to run over identical data — so `draw_data` always looked changed to DVC
  and `train_model` could never be skipped (~20 min per `dvc repro`, permanently). It is
  now written with h5py and is byte-reproducible; `tests/dataset_test.py` asserts that.
  The chunk metadata is deliberately **not** duplicated into it: `chunk_manifest.csv`
  carries it row-for-row in the same order, and `src/dataset.py` enforces that the two
  agree on length.
- **`select_chunks` is deliberately feature-independent.** It decides which chunks make
  up the dataset and in what order, writes `data/chunk_manifest.csv`, and takes no
  `feature_extraction` param — so every variant trains on exactly the same chunks and
  reuses this stage's cache. `extract_features` is downstream of it and touches only
  the files the manifest references (1205 of 2801, and the difference is ~500 MB on the
  STFT variant). Anything that changes *which* chunks exist belongs in this stage.
- **All real background is used; external pools only fill up** to `inbalance_ratio`.
  `hard_negatives.share` of the fill comes from the top of `mining/external_scores.csv`
  (max `max_windows_per_file` each), the rest is random. The table is written by
  `src/mine_hard_negatives.py` and **committed to git, deliberately not a DVC stage**:
  it needs `models/trained`, which is downstream of `select_chunks`, so it would be a
  cycle. Re-mine by hand after a retrain. **Off by default (`share: 0`)**: on 2026-12-16,
  `0.5` vs `0` on otherwise identical data gave 20 vs 9 of 224 own background clips with
  a false alarm and 5.1% vs 3.5% missed mixes (held out, one run each). Using all real
  background is what helped. Harder negatives make the CV folds harder, so
  `val_f1_score` is not comparable across a re-mine or a `share` change; compare the OOF
  tables on the chunks both runs share.
- **`feature_extraction.features_dir` must be distinct per geometry.**
  `extract_features.py` stamps a `feature_config.json` into the directory and
  `draw_data.py` refuses to slice arrays whose stamp disagrees with `params.yaml`. This
  is the guard for the failure that produced `data/logmel_data.esp32bak`: two branches
  wrote different geometry (13 bands @ hop 512 vs 40 @ hop 320) into one directory name.
- **Hyperparameters are per head** (`model.cnn`, `model.xgboost`). A flat block
  meant XGBoost silently received the CNN's `learning_rate: 0.001` plus
  `dropout`/`epochs` as unknown kwargs and barely trained. Whether a representation
  needs log-compression before normalization is likewise a `FeatureSpec` property
  (`needs_log_compression`, true only for `stft`), not a params flag to remember.
- **Quantization is two stages, deliberately.** `quantize_model` builds the int8
  graph; `evaluate_quantized` scores it and decides whether it ships, so the thing
  that gates the model is not the same code path that produced it. Both run for every
  variant, so candidates are ranked post-quantization rather than on float32; non-`cnn`
  heads write `SKIPPED.json` markers instead.
- **The calibration subset is a tracked artifact** (`data/calibration/`, a DVC output).
  Post-training quantization fits activation ranges to whatever chunks it is shown, so
  that choice is part of the model: same weights + same calibration chunks reproduce
  the same graph. It is drawn from the *training* fold only — calibrating on validation
  chunks would tune the ranges to the data the next stage scores against — and the
  saved `row_index` values are dataset-global, so they join straight back to
  `chunk_manifest.csv` (`calibration_manifest.csv` is the human-readable view).
- **`evaluate_quantized` logs its own MLflow run**, a child of the training run named
  with an `-int8` suffix (e.g. `cnn-logmel@0219987-int8`, tagged `stage=quantized`).
  Runs from before `src/tracking.py` used `-quantized` and, earlier, `tflite-int8-*`;
  those live in the `doorbell-detector-legacy` experiment. It carries the calibration `.npz` + `.csv` as artifacts and its
  md5 as a param, so a quantized model in MLflow can be matched to a DVC-tracked
  calibration set. `quantization.max_f1_drop` fails the stage on collapse.
- **The quantized run measures a delta, not quality**, and is tagged
  `metric_scope: in-sample float-vs-int8 delta` to say so. The verdict is recorded as
  a `gate` tag and a `gate_passed` metric, and a breach ends the run as **FAILED** (the
  raise happens inside the mlflow run context) — so the evidence outlives the dead
  pipeline instead of only existing as a non-zero exit code. `quantization.on_failure`
  switches between `fail` (default; stops the pipeline so a bad model cannot be pushed
  and flashed) and `warn` (advisory, for deliberate exploration). Note the gate protects
  the pipeline, not the filesystem: on failure the `.tflite` is still on disk.
- **Every quantized run logs `diagnostics/`** — `disagreements.csv` (chunks where float
  and int8 predict differently, joined to recording/offset/label) and
  `worst_score_deviations.csv` (top 20 by |float-int8|). Aggregates say a regression
  happened; these say where. Both are written even on a passing run, so their absence
  always means the stage did not get that far. Comparing two versions of one
  model needs no held-out data, so it scores **all** chunks — which is the point.
  Measured on a single 183-chunk fold, `max_score_deviation` read 0.0078; across all
  1770 it is **0.0868**, an ~11x larger perturbation that the small fold simply could
  not see. `f1_drop` saturates and can even go slightly negative (int8 flipping one
  borderline sample the right way); `max_score_deviation` is the metric that moves
  first, and 0.0868 against a 0.5 decision threshold is the real margin to watch.

- **Storage layout:** bucket `doorbell-detector` on an S3-compatible store (MinIO
  `192.168.178.126:9000` until 2026-11-25, now Garage `192.168.178.185:3900`, region
  `garage`; `.dvc/config` already points at Garage) — `raw/` (audio, Label Studio
  source storage), `annotations/` (Label Studio target-storage sync, backup only),
  `dvc/` (DVC remote, configured in `.dvc/config`).
- **Credentials** live in the git-ignored `.env` (the ESP32 has its own, see below): `LABEL_STUDIO_URL`,
  `LABEL_STUDIO_API_KEY`, `AWS_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID`,
  `AWS_SECRET_ACCESS_KEY`, `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`,
  `MLFLOW_TRACKING_PASSWORD`. Source it before `dvc repro`/`dvc push`.
- **Experiment tracking:** `train_xgboost.py` logs params/metrics/model/confusion-matrix
  to MLflow (experiment `doorbell-detector`) at `MLFLOW_TRACKING_URI` — a self-hosted
  server (`https://mlflow.saadeh.dev`), not managed from this repo. `dvc metrics
  show`/`dvc plots diff` no longer cover training metrics; check the MLflow UI instead.
- **`src/tracking.py` is the single definition of run identity**, imported by both
  trainers and `evaluate_quantized`. Runs are named `<head>-<feature_type>@<commit>`
  (e.g. `cnn-logmel@2cb39e1`, the int8 child `…-int8`), **not** by branch. Branch was
  the previous naming field and it is the one that breaks: `git rev-parse --abbrev-ref
  HEAD` returns the literal string `"HEAD"` inside the detached worktree `dvc exp run
  --temp` uses, so the entire feature/head sweep logged as `cnn-mfcc-HEAD` with no
  recoverable commit. The commit does not need capturing — MLflow already records it
  as `mlflow.source.git.commit` on every run. `git_ref` falls back to
  `detached@<DVC_EXP_BASELINE_REV>`, and `dvc_exp` carries `DVC_EXP_NAME`, which DVC
  exports into the stage environment.
- **Tags carry the comparison axes, params carry the settings.** The MLflow UI can
  group and filter by tag but not by param, so `feature_type`, `head`, `stage`
  (`train`/`quantized`) and `dataset_md5` are tags. `dataset_md5` is the md5 DVC
  records for `balanced_data.h5`, so a run traces to an exact `dvc pull`-able dataset —
  and because both stages now tag it, a model and its int8 counterpart can be joined.
  A `+dirty` suffix on the run name marks a run whose tracked source did not match its
  commit. `dvc.lock` and `models/quantized_metrics.json` are always excluded from that
  check, since the `dvc repro` running the stage rewrites them and would otherwise mark
  every run dirty. Under `dvc exp run`,
  `params.yaml` is excluded too: `-S` applies overrides by rewriting it, and DVC records
  that rewrite in the experiment. Without that second exclusion every swept variant of
  the first clean sweep came out `+dirty` with nothing actually uncommitted.
- **Per-fold metrics are steps, not key prefixes.** `mlflow.log_metrics(…, step=fold)`
  under `byfold_*`. The old `fold{i}_<metric>` prefix minted a new metric key per fold —
  40 of them at five folds — and each became a permanent column in the cross-run
  comparison table, to hold a number only meaningful inside its own run. Likewise the
  eight `dq_raw_*`/`dq_balanced_*` metrics were dropped: they describe the *dataset*, are
  identical for a given `dataset_md5`, and the same JSON is already logged as an
  artifact by the same function. Net effect ~80 metric keys per run → ~40, of which ~15
  are the summary axis you actually rank variants on.
- **The quantized run is a child of the training run.** `train_model` writes its run id
  to `models/trained/mlflow_run.json` — inside an existing DVC output of that stage and
  a dependency of both downstream stages, so the handoff travels the dependency graph
  and needed no `dvc.yaml` change. `evaluate_quantized` reads it and passes
  `parent_run_id`. A missing file is not an error: the run logs top-level, as before.
- **The int8 graph is registered** as `doorbell-detector-int8`. This is what makes
  "which run produced the `.tflite` on the device" a lookup rather than an md5 hunt.
  `@champion` moves only when the gate passes **and** the run is a plain `dvc repro`
  with clean tracked source and params, never a `dvc exp run` variant (`tracking.promotes_champion`).
  The gate alone is not enough: it measures quantization damage, not quality, so on the
  first clean sweep every passing variant took the alias in turn and it ended on stft
  (0.8888) instead of logmel (0.9931). Every version is still registered, with a
  `promoted` tag; to ship a variant, commit its params or set the alias by hand.
- **Label Studio auth** is a JWT personal access token: `fetch_data.sh` exchanges it
  via `/api/token/refresh` for a Bearer token (legacy `Token` header returns 401).
- **Incrementality:** `data/audio` is a `persist: true` output — unchanged labels skip
  the download stage entirely; changed labels download only missing files and prune
  removed ones. Labels are only re-fetched explicitly:
  `uv run dvc repro -f fetch_labeled_data && uv run dvc repro`.
- **Labeling convention:** bell events get span labels (e.g. `front_doorbell`);
  tag-only annotations (doorslam, voice, silence, …) have an empty `label` column in
  the export and become full-file `background` rows in the converter. The end time is
  filled with the real file duration in `select_chunks.py`.
- `convert_labeled_data.py` normalizes any Label Studio audio reference (plain
  `s3://`, presigned URL, resolver path) to canonical `s3://bucket/key` so presigned
  URL churn never dirties the pipeline.
- `features.py::_load_mono_int16_scale` downmixes to mono — stereo uploads would
  silently double the frame rate and break chunking. Audio is kept at int16 amplitude
  scale (not [-1, 1]); normalization happens globally at training time.
- Requires `ffmpeg`/`ffprobe` on the host (pydub `mediainfo`).
- **Augmentation (`augment_data.py`):** grows the minority `front_doorbell` class by
  mixing real doorbell chunks (signal) with real background chunks (noise) via simple
  addition at each `augmentation.snrs_db` target SNR (`params.yaml`; `flat_doorbell` is
  excluded — too little raw data to seed it). Each signal chunk is paired with
  `pairs_per_signal_chunk` random noise chunks per SNR; the noise is circularly
  time-shifted and each mix gets ±`gain_jitter_db` uniform loudness jitter. Rows carry
  `split_group` = source file of the signal chunk (leakage guard, see training note
  below). Output rows carry `end = (chunk_size +
  1) / 1000`, 1ms past the real chunk length; this is a deliberate metadata trick so
  `select_chunks.py`'s sliding-window loop emits exactly one `chunk_start=0` window per
  augmented file, reusing the real-annotation chunking path unmodified.
- `fixed_rate_slice` in `features.py` slices chunks using a **fixed**
  `sample_rate/hop_length` frame rate, not `array.shape[1] / file_duration`. The latter
  is biased by librosa's constant `+1` frame-count offset — negligible for long real
  files (always rounded to the same width) but dominant for exactly `chunk_size`-long
  augmented clips (rounded to a different width), which broke `np.vstack` in
  `train_xgboost.py` once augmented and real chunks were trained together. `yamnet` is
  the exception: it mean-pools the covering frames instead, because a 2s augmented clip
  yields 3 embedding frames where a 2s slice of a long file yields 4. That pooling
  removes the time axis, so `yamnet` only works with the `xgboost` head —
  `train_model.py` enforces it.
- **Train/val split is group-aware and cross-validated** (`src/splits.py`):
  `StratifiedGroupKFold` grouped by `split_group` (source recording; augmented rows
  inherit their signal chunk's source file). A plain random chunk split leaks
  near-duplicate overlapping windows and SNR variants across the split and inflates
  validation metrics. `training.test_size` maps to the fold fraction (1/n_splits).
- **Both heads train every fold** and report the mean. Scoring only the first fold is
  what made every feature variant look like val F1 1.0000: the folds are wildly uneven
  (183 / 288 / 503 / 338 / 458 chunks on the current dataset) because group sizes vary,
  and fold 0 is the smallest and easiest. The same log-mel model that scores 1.0000 on
  fold 0 scores **0.9931 ± 0.0095, worst fold 0.9742** across all five. MLflow gets the
  mean under the plain name (`val_f1_score`) plus `_std` / `_min` companions and
  per-fold `byfold_*` metrics, one key each, stepped by fold. `training.n_eval_folds: null` means all folds; set it
  to 1 for a fast iteration loop, at the old credibility.
- **The shipped model is a final refit on 100% of the chunks**, trained after the CV
  loop. CV establishes what a model built this way scores; the refit is the deliverable
  and gets the ~20% of chunks every CV model held out. It has no validation split, so
  `EarlyStopping` cannot run — it trains for the mean epoch at which the folds'
  `val_loss` bottomed out (`final_fit_epochs`, logged), the only unbiased epoch estimate
  available. Its in-sample metrics are logged as `insample_full_*`: a did-it-fit check,
  never a performance claim.
- **Consequence: nothing after `train_model` can measure accuracy honestly.** The
  generalization estimate is `val_f1_score` (± `_std`) on the training run, full stop.
  If you ever need a held-out number for the shipped model, carve out a fixed holdout
  before CV — do not read one out of the quantization stage.
- **The folds' held-out predictions survive the run** as `data/predictions/oof_predictions.csv`
  (`src/oof.py`, a DVC out of `train_model`, also an MLflow artifact under
  `predictions/`). It is the *only* honest per-chunk record the pipeline produces:
  every score comes from the fold model that did not train on that chunk, whereas
  the shipped refit has seen everything, so its errors are memorization failures.
  It cannot be recomputed after the fact — the fold models are gone. Columns are
  `outcome` (TP/TN/FP/FN), `y_score`, `margin` (distance from the 0.5 threshold),
  `fold`, plus the provenance from `src/provenance.py`. Coverage is complete only
  when `training.n_eval_folds` is null; `oof_coverage` in MLflow records what it was.
- **`src/provenance.py` is the single definition of "where a chunk came from"** —
  annotation id, file, ms offsets, label, split_group, snr_db, noise_pool, keyed by
  the dataset-global `row_index`. Both the OOF table and `evaluate_quantized`'s
  `diagnostics/` use it, so a chunk is described identically wherever it turns up.
  Anything new that reports per-chunk numbers should join through it rather than
  re-picking manifest columns.
- **`src/inspect_dataset.py` + `src/inspect_dataset.sh` browse the dataset by
  outcome** in Renumics Spotlight: filterable table, audio player, spectrogram,
  optional CNN-embedding similarity map (`--embeddings`). Deliberately **not** a DVC
  stage — it reads pipeline outputs and builds `data/spotlight/`, a git-ignored,
  untracked cache (one wav per chunk, ~110 MB) that can be deleted at any time.
  `prepare` cuts the wavs, `show` serves them; the wrapper runs both.
- **`src/lineage.py` traces chunks to recordings and rolls errors up to them.**
  `python src/lineage.py report` joins the OOF table, the manifest and
  `data/lineage/augmentation_lineage.csv` into `data/lineage_report/` (git-ignored):
  `index.html` (FP-prone recordings, FN-prone recordings, doorbell files whose mixes get
  missed by SNR, noise files that break mixes, every error chunk), plus
  `recording_profile.csv` (one row per file across its three roles: own chunks, signal
  source, noise source) and `chunk_lineage.csv`. `lineage.py trace <row_index|annotation_id>`
  prints one chunk's chain. The lineage CSV is an `augmentation` output because only that
  stage knows which noise file/offset/roll/gain went into each mix; it is a *separate*
  file so recording it cannot change the chunks. Its paths live in `src/lineage_paths.py`,
  **not** `paths.py`: `paths.py` is a dep of the training stages, so touching it
  invalidates the ~90 min `train_model` cache. Synthetic errors are charged to the
  signal recording and the noise file, never the `aug_*.wav`.
- **`src/label_issues.py` runs cleanlab confident learning on the OOF table**
  (manual: `docs/label-issues.md`). It needs no retraining because OOF scores are
  already out-of-sample. It writes `label_issues.html` and CSVs into `data/lineage_report/`.
  Augmented mixes are `front_doorbell` by construction, so a flag there means the mix is
  hard or the *source* doorbell span is weak. It is rolled up to the source recording
  and span via `lineage.py`. On the 2026-11-28 data: 99 flags, 87 on mixes, most from
  `doorbell_detection_20261112_155249` / `_20261119_152635`, and all 10 chunks of the
  lone `garden_doorbell` recording.
- **Spotlight is what dragged `librosa` to 0.11 and `pyarrow` to 24** (plus
  `dill` down to <0.3.9, which HuggingFace `datasets` requires). Bumping a
  feature-extraction dependency under a cached dataset is a silent-corruption risk,
  so it was **measured, not assumed**: log-mel, MFCC and STFT features are
  **bit-identical** between librosa 0.10.2.post1 and 0.11.0 at this project's
  parameters (verified on a real recording, md5 of the float32 array). Nothing in
  `data/features/` was invalidated. Re-run that comparison before the next librosa
  bump rather than trusting it to keep holding.
- **Spotlight gotcha:** it builds a Category's value list by sorting the column's
  uniques, so a single `None` beside the strings raises
  `TypeError: '<' not supported` from inside the server process, far from the cause.
  `name_the_gaps()` fills those with `n/a` before the parquet is written — `noise_pool`
  is empty for non-pool chunks, and under `--all-chunks` every prediction column is
  empty for chunks no fold held out.

## ESP32 Firmware (`firmware/esp32-sense/`)

Has its own README (setup, serial log, OTA, rollback); the non-obvious parts:

- **It does not read the root `.env` or `AWS_*`.** `build.sh`/`ota.sh` source only
  `firmware/esp32-sense/.env.esp32` (git-ignored; template `.env.esp32.example`).
  `platformio.ini` turns its `ESP32_*` vars into `-D` flags, so WiFi, MQTT and S3
  credentials are **compiled into the binary**. Changing the bucket/endpoint/keys
  means rebuilding and reflashing. `ESP32_MINIO_BUCKET` is `bucket[/prefix]`
  (`doorbell-detector/raw`), the endpoint is `host:port` with no scheme.
- **Moving S3 providers needs a two-sided OTA.** The *running* board fetches its next
  image with the credentials of the *old* build, so the new image must be built with
  the new `.env.esp32` but uploaded to the **old** store. `ota.sh` can't do that (it
  uses one `.env.esp32` for both). Do it by hand: `./build.sh run -e
  seeed_xiao_esp32s3`, then run `tools/ota_publish.py` with `ESP32_MINIO_ENDPOINT/
  ACCESS_KEY/SECRET_KEY/REGION` exported from the old store (endpoint without
  `http://`, region `us-east-1` for MinIO) and `ESP32_FW_VERSION` set. Done once on
  2026-11-25 (MinIO → Garage, `3faf2df` → `681dde9`).
- **Watch `doorbell/<ESP32_DEVICE_ID>/status`** (retained) for OTA progress; it is the
  only visibility off USB. The first attempt of that OTA ended at `rebooting` with no
  follow-up until a power cycle (back on the old image, no `rolled-back` message);
  the identical retry succeeded. A silent status is not proof the image is bad.
- Version is `git describe --always --dirty`; `ota.sh` refuses `-dirty` unless
  `--allow-dirty`. Untracked files do not make a tree dirty.
- Model + frontend constants come from `src/prepare_esp32_model.py` (log-mel only,
  `n_mels=40 n_fft=512 hop=320`; unsupported configs fail before writing) into
  `lib/doorbell_model/`. The board self-tests inference against host vectors at boot
  and refuses to detect if parity or arena/latency checks fail.
- Host tests: `./build.sh test -e native` (sigv4, detection logic).

## Training on the AGX (`ops/agx/`)

Full training runs belong on the Jetson AGX Orin (`ssh agx`, 61 GB RAM, CUDA), not on
the dev machine: it has 8 GB and no GPU, and an STFT run took it down on 2026-11-30.

```
ops/agx/agx.sh deploy   # push HEAD to the AGX, sync deps and .env (commit first)
ops/agx/agx.sh start    # refetch labels, log-mel baseline, then mfcc, stft, yamnet
ops/agx/agx.sh start champion  # or: only the champion model, no variants (/agx-train champion)
ops/agx/agx.sh status   # stages, fold scores, last log lines
ops/agx/agx.sh progress # computed summary: step/stage, fold/epoch, gate scoreboard, ETA
ops/agx/agx.sh fetch    # merge the AGX's dvc.lock commit, get experiments, dvc pull
```

- The repo is at `/mnt/data/projects/doorbell-detector` (NVMe; the root disk is small),
  the log at `/mnt/data/projects/doorbell-pipeline.log`. `start` runs detached, so it
  survives disconnects. On 2026-12-04 (14106 chunks) it took about 5 h: baseline 64 min,
  mfcc 43 min, stft 2 h 39 min, yamnet 6 min.
- `deploy` goes straight over SSH, not through GitHub, and only fast-forwards: do not
  amend or rebase commits the AGX already has.
- **Two Keras backends.** TensorFlow has no GPU wheels for ARM, so `train_model.py`
  trains on JAX (`select_backend`; override with `TRAIN_KERAS_BACKEND`, e.g. `torch`).
  JAX needs numpy ≥ 2.2, which is why the stack is on numpy 2 / TF 2.20; that bump was
  parity-checked (features bit-identical on the AGX, int8 predictions bit-identical),
  see `docs/agx-training-speed.md`.
  `quantize_model` and `evaluate_quantized` need TensorFlow for TFLite.
  `~/.keras/keras.json` on the AGX defaults to torch, so anything run there by hand needs
  `KERAS_BACKEND=tensorflow` exported, as `pipeline.sh` does.
- Load trained models with `compile=False`: a saved optimizer from another backend
  cannot be loaded without that backend.
- `uv` installs the CUDA 13 builds of jax (and torch) on ARM Linux, CPU builds elsewhere.
- `dvc push` covers the workspace only. Variant outputs stay in the AGX's DVC cache; their
  refs come back with `fetch` (`dvc exp list -A`) and their models are in MLflow.
- A fresh AGX needs `sudo apt install ffmpeg portaudio19-dev`.
- **Keras-on-torch was CPU-bound** there (one core at 100%, GPU ~20%); JAX made log-mel
  `train_model` 48 → 15 min. The speed-up plan, measurements and its progress live in
  `docs/agx-training-speed.md`; `ops/agx/bench_train.py` re-measures.
  `TRAIN_FOLD_WORKERS=N` trains the CV folds in N processes (env, not a param, so
  it never invalidates the cache); `pipeline.sh` uses 5 for log-mel/mfcc and 1 for
  stft. Fold scores move ±0.01 between *serial* runs too (XLA GPU nondeterminism).
  `-S +model.cnn.precision=mixed_bfloat16` trains in bf16 (stft: 2x per epoch, F1
  unchanged; `pipeline.sh` uses it for stft). It is deliberately not in params.yaml:
  a default under `model` would invalidate every cached `train_model`.
  `pipeline.sh` writes per-stage `=== … STAGE` timestamps and a tegrastats log
  (`/mnt/data/projects/doorbell-tegrastats.log`).

## GSD Workflow

This project uses [Get Shit Done](https://github.com/amjadsaadeh/gsd) for structured
planning and execution.

**Status:** v1.0 milestone complete — all 3 phases shipped 2026-06-25. Post-milestone
hardening (MQTT trigger fixes, audio drop fixes, template auto-trim) has continued
directly on `detector.py` outside the phase structure.
**Planning docs:** `.planning/`

### Workflow commands

```
/gsd-progress          # Check status, start next milestone
/gsd-new-milestone     # Scope v2 work (see Deferred Items in .planning/STATE.md)
```

### Phases (all complete)

1. **Script Foundation** — CLI, audio device setup, template loading, error handling
2. **Detection & Notification** — Cross-correlation loop, threshold/cooldown, MQTT publish
3. **Data Collection** — `--save` flag, ring buffer clips, timestamped WAV output

v2 deferred items (not yet scoped): multiple template files, FFT frequency-domain
matching, GPIO button trigger, Prometheus metrics/health endpoint.

## Codebase Notes

- Audio constants: 16 kHz, mono, int16 — never change without updating all scripts
- Device name `seeed-2mic-voicecard` is hardcoded in data_collector.py; detector.py has a `--device-name` override
- MQTT password is passed as a CLI arg (visible in `/proc/<pid>/cmdline`) — known limitation, not a bug to fix here
- `ssl.PROTOCOL_TLS` is deprecated in Python 3.12+ — present in both scripts, carry forward as-is
- `src/deploy.sh` references the old path `src/data_collector.py` (file moved) — broken, out of scope for this work
- Oversized templates are auto-trimmed to their most energetic window (see `0b3163a`)
- Cross-correlation is slow enough to drop audio in saved clips if not handled carefully (see `c8c2788`)
- Root `requirements.txt` was removed — `pyproject.toml`/`uv.lock` is the single source
  of pipeline dependencies (`data_collection/requirements.txt` remains for the Pi)
- All 182 tests pass; run with `PYTHONPATH=./src:. uv run pytest tests/`

## Key Files

| File | Purpose |
|------|---------|
| `data_collection/data_collector.py` | Existing collector: ML + MQTT + GPIO triggers |
| `data_collection/detector.py` | Pattern-matching detector: cross-correlation, MQTT notify, `--save` clip capture |
| `data_collection/systemd/doorbell-detector.service` | systemd unit for running detector.py on the Pi |
| `data_collection/systemd/doorbell-detector.env` | Env file consumed by the systemd unit (MQTT creds, buffer/threshold config) |
| `data_collection/requirements.txt` | Pi runtime dependencies |
| `dvc.yaml` / `dvc.lock` | ML pipeline stage definitions and lock state |
| `src/fetch_data.sh` | Label Studio CSV export (JWT token exchange) |
| `src/convert_labeled_data.py` | Export → annotation-per-row CSV; URI normalization; tag-only → background |
| `src/download_audio.py` | Incremental S3 audio download (boto3) with pruning |
| `src/augment_data.py` | SNR-mixed synthetic `front_doorbell` samples (signal+noise addition) |
| `src/select_chunks.py` | Chunking + background balancing → `chunk_manifest.csv` (feature-independent) |
| `src/mine_hard_negatives.py` | Scores external noise windows with the trained model → `mining/external_scores.csv` (git) |
| `src/features.py` | Feature registry: transform + chunk slicer per `feature_extraction.type` |
| `src/extract_features.py` | Driver: extracts the configured type for manifest-referenced files only |
| `src/draw_data.py` | Slices features onto the manifest → `balanced_data.h5` |
| `src/dataset.py` | Reads/writes `balanced_data.h5`; the byte-reproducible container |
| `src/train_model.py` | Head dispatcher (`training.head`) + feature/head compatibility check |
| `src/train_cnn.py` | Small keyword-spotting CNN, MLflow tracking |
| `src/train_xgboost.py` | XGBoost head, MLflow tracking, shared metric/quality helpers |
| `src/tracking.py` | Run identity: naming, the tag vocabulary, train→quantize handoff, registry |
| `src/splits.py` | Group-aware CV folds + fold-metric aggregation, shared by both heads |
| `src/oof.py` | Held-out per-chunk predictions collected across the CV folds |
| `src/provenance.py` | Where a chunk came from: the manifest join every per-chunk diagnostic uses |
| `src/inspect_dataset.py` | Spotlight inspector: prepare (project env) + show (isolated env) |
| `src/lineage.py`, `src/lineage_paths.py` | Chunk → recording lineage; per-recording FP/FN profile report (`data/lineage_report/`) |
| `src/label_issues.py` | cleanlab label-issue candidates from the OOF table (manual: `docs/label-issues.md`) |
| `src/inspect_dataset.sh` | Runs both halves in order — the entry point |
| `src/noise_pool.py`, `src/fetch_noise_*.py` | ESC-50 / DEMAND noise pools for augmentation |
| `src/prepare_esp32_model.py` | Writes the model + librosa-exact frontend tables into the firmware |
| `firmware/esp32-sense/` | ESP32-S3 firmware (`build.sh`, `ota.sh`, `tools/ota_publish.py`, `.env.esp32`) |
| `src/tflite_utils.py` | Pure TFLite helpers (wrap, convert, interpret, C array) |
| `src/quantize_model.py` | int8 conversion + the DVC-tracked calibration set |
| `src/evaluate_quantized.py` | float-vs-int8 delta, the gate, and its diagnostics |
| `src/paths.py` | Canonical artifact locations shared by the stage scripts |
| `ops/agx/` | Runs the pipeline on the Jetson AGX (`agx.sh` here, `pipeline.sh` there) |
| `params.yaml` | ML pipeline parameters (not used by detector) |
| `.env` | Git-ignored credentials for Label Studio + MinIO + MLflow |
| `.planning/REQUIREMENTS.md` | 15 v1 requirements with REQ-IDs |
| `.planning/ROADMAP.md` | 3-phase roadmap (all complete) |
| `.planning/STATE.md` | Milestone status and deferred v2 items |

## Commands

This project uses uv for dependency and venv management, so use `uv` to run python
commands.

```
set -a; source .env; set +a       # load credentials first
uv run dvc repro                  # run/refresh the pipeline (labels NOT re-fetched)
uv run dvc repro -f fetch_labeled_data && uv run dvc repro   # refresh labels too
uv run dvc push                   # push data/model versions to MinIO
PYTHONPATH=./src:. uv run pytest tests/
./src/inspect_dataset.sh          # browse chunks by prediction outcome (Spotlight)
```

Feature/model variants (`select_chunks` and everything above it stays cached):

Always use `--temp`: a plain `dvc exp run` executes in the workspace, where it
rewrites `params.yaml`, stages that rewrite into the git index, and leaves HEAD
detached. `--temp` runs in a throwaway worktree and touches none of it.

`-S key=value` overrides an existing param; `-S +key=value` **adds** one that
isn't in params.yaml yet (e.g. `n_mfcc`, which only the mfcc type reads).

```
# log-mel, the committed default — no overrides needed
uv run dvc repro

uv run dvc exp run --temp -S feature_extraction.type=mfcc \
  -S feature_extraction.features_dir=./data/features/mfcc-40c-320hop \
  -S +feature_extraction.n_mfcc=40    # '+' — n_mfcc is not in params.yaml

uv run dvc exp run --temp -S feature_extraction.type=stft \
  -S feature_extraction.features_dir=./data/features/stft-256fft-128hop \
  -S feature_extraction.n_fft=256 -S feature_extraction.hop_length=128
  # log-compression is automatic: features.py declares it for stft

uv run dvc exp run --temp -S feature_extraction.type=yamnet \
  -S feature_extraction.features_dir=./data/features/yamnet \
  -S training.head=xgboost            # yamnet pools the time axis; cnn is rejected

uv run dvc exp show                   # compare; full metrics are in MLflow
```
