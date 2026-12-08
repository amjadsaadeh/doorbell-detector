# AGX training speed

Goal: cut the wall-clock time of a full pipeline run on the Jetson AGX Orin
(`ops/agx/agx.sh start`), chiefly by making better use of the GPU.
This file is both the plan and its progress log; update the status column and
the log at the bottom as phases land.

Branch: `perf/agx-training-speed` (from `feat/agx-training`).

## Status

| Phase | What | Status |
|---|---|---|
| 0 | Instrumentation: stage timestamps, tegrastats log, timing metrics in MLflow | **done** (2026-12-05), not yet exercised by a full AGX run |
| 2A | Spike: Keras on the JAX backend | **done** (2026-12-05) |
| 2 | Remove Keras-on-torch overhead | **done** (2026-12-05): option 1 taken, numpy-2 stack + JAX is the default training backend. log-mel `train_model` 48 → 15 min on the AGX |
| – | Full `agx.sh start` run under JAX | **done** (2026-12-05): ~5 h → ~1 h 50 min equivalent, see below |
| 1 | CV folds in parallel processes | **done** (2026-12-05): `TRAIN_FOLD_WORKERS`, 5 for log-mel/mfcc (CV loop 1.3–1.45×), stft stays serial (no gain, 39 GB RAM) |
| 3 | Accuracy-affecting speedups (batch size, patience, bf16) | bf16 **done** (2026-12-05) for stft: `train_model` 69 → 42 min, F1 unchanged within noise. Batch size/patience open |
| 4 | Scheduling (variants concurrently, `jetson_clocks`) | open |

## Baseline (run of 2026-12-04, 14106 chunks, MAXN)

Total about 5 h. **Training epochs are ~77% of it** (3.8 h):

| Variant | Epochs (5 folds + refit) | Epoch time | Training total |
|---|---|---|---|
| logmel (baseline) | 175 | ~17 s (46 ms/step) | 48 min of 64 |
| mfcc | 151 | ~13 s (36 ms/step) | 33 min of 43 |
| stft | 258 | ~34 s (95 ms/step) | 2 h 28 min of 2 h 39 |
| yamnet (xgboost) | – | – | 6 min |

During log-mel training **one CPU core sits at 100% and the GPU (GR3D) averages
~20%**. The network is tiny (40×100 input, batch 32), so a step is dominated
by per-op Python dispatch in Keras-on-torch, not by GPU work.

## Measurements

`ops/agx/bench_train.py` reproduces these. Epoch over 11000 chunks (≈ one
fold's training portion), steady state (first, compiling epoch excluded):

| Setup | logmel 40×100 | stft 129×250 |
|---|---|---|
| Keras/torch, bs 32 (**today**) | 15.4 s | 34.5 s |
| Keras/torch, bs 256 | 4.2 s | 29.8 s |
| Keras/torch, `jit_compile=True` | 24.6 s (slower) | – |
| Keras/**jax**, bs 32 | **3.2 s** | **15.1 s** (GPU 99%) |
| Keras/jax, bs 256 | 1.7 s (GPU ~70%) | 14.4 s |
| Plain PyTorch, data on GPU, bs 32 | 3.8 s | 11.7 s |
| Plain PyTorch + `torch.compile(reduce-overhead)`, bs 32 | 1.7 s | – |
| 5 Keras/torch processes at once, bs 32 | 28 s each → **2.75×** aggregate | – |

Keras/jax numbers include a 2500-chunk validation pass per epoch, as the real
training has; the plain-torch ones do not. JAX's first epoch per new model
costs 12–15 s of XLA compilation (logmel) and up to ~80 s (stft, bs 256): ~6
models per variant, so it is minutes, not the hours saved.

## Plan

### Phase 0: instrumentation (done)

- `pipeline.sh` prints `=== <time> STAGE '<name>':` before each dvc stage, so
  per-stage durations can be read off the log (they could not, which is why
  the non-training ~1.2 h is still unattributed).
- `pipeline.sh` runs `tegrastats` every 5 s into
  `/mnt/data/projects/doorbell-tegrastats.log`; `agx.sh status` shows the
  last sample (RAM, per-core CPU, GR3D).
- `train_cnn.py` logs `epoch_seconds` (per epoch, fold 0), `byfold_fit_seconds`
  / `byfold_epochs` (step = fold), and `cv_seconds`, `cv_epochs`,
  `seconds_per_epoch`, `final_fit_seconds`. `seconds_per_epoch` is the number
  to compare across speed changes: it does not move with early-stopping length.
- `build_model` moved to `src/cnn_model.py` (re-exported by `train_cnn.py`) so
  the architecture can be built in a keras-only environment, which the JAX
  benchmark needs.

### Phase 1: CV folds in parallel processes

The folds are independent; only the refit needs their `best_epochs`. One
process per fold, seed `random_state + fold` as now; parent gathers metrics
and OOF predictions, then refits. No hyperparameter changes, so `val_f1_score`
must match a serial run up to GPU nondeterminism. Worker count as a param
(e.g. `training.fold_workers`) so the 8 GB dev box keeps 1. Expected ~2.5× on
logmel/mfcc; smaller on stft once Phase 2 makes it GPU-bound.

### Phase 2: remove the Keras-on-torch overhead

- **2A, Keras on JAX** (spike done, see findings). Keras code, the saved
  `.keras` model and the TF quantization stages unchanged; `select_backend`
  picks `jax`. ~5× logmel, ~2.3× stft at the same batch size.
- **2B, plain-PyTorch training loop**, weights copied into the Keras
  `build_model` graph for saving (OIHW → HWIO, separable = depthwise +
  pointwise, BN running stats), guarded by a torch-vs-keras output parity test.
  Similar speed to 2A, no dependency change, but two copies of the
  architecture to keep in sync.

### Phase 3: speedups that change the model (each via `dvc exp run --temp`, judged on CV F1)

- Batch size 128–256 with a scaled learning rate.
- Early-stopping patience 10 → 5 (~a third of each fold's epochs are the
  patience tail after the best epoch).
- bf16 mixed precision for stft, which becomes GPU-bound.

### Phase 4: scheduling

- Once logmel/mfcc are cheap, stft is the critical path: run mfcc and yamnet
  concurrently with it (`dvc exp run --queue` + `dvc queue start -j 2`); check
  that queued experiments sharing the `select_chunks` cache don't race.
- `sudo jetson_clocks` to pin GPU/EMC clocks (the busy CPU core is already at
  its 2.2 GHz max, so expect little).

Target: ~5 h → ~1.5–2 h before any Phase 3 change.

## Phase 2A spike: Keras on JAX — findings

**Works on the Orin.** `jax[cuda13]` 0.12.1 has aarch64 wheels; in a separate
venv (`/mnt/data/projects/jax-spike/.venv`: keras 3.15.0, jax 0.12.1, h5py,
numpy) `jax.devices()` is `[CudaDevice(id=0)]` with no extra setup. No
unified-memory trouble at default XLA preallocation
(`XLA_PYTHON_CLIENT_PREALLOCATE=false` made no difference).

**Fast.** See the table: logmel 15.4 s → 3.2 s per epoch (4.8×), stft 34.5 s →
15.1 s (2.3×) with the GPU pinned at 99%, i.e. stft becomes genuinely
compute-bound. Larger batches no longer help stft at all.

**The artifact is backend-neutral.** A model trained under JAX, saved as
`.keras` and loaded in the project venv with `KERAS_BACKEND=tensorflow`
(`compile=False`, as quantization does) predicts within 4.8e-7 of the JAX
model. `quantize_model`/`evaluate_quantized` need no change.

**Blocker: it cannot be installed into the project environment as-is.**
jaxlib ≥ 0.7.2 (the first with CUDA 13) requires numpy ≥ 2.0 (≥ 2.2 for 0.12)
and ml_dtypes ≥ 0.5; the project pins numpy 1.26.4. Relaxing pins one at a
time in a scratch copy of `pyproject.toml`, `uv lock` resolves only after:

| Change | Why |
|---|---|
| numpy 1.26.4 → 2.x (resolver picks 2.5.5) | jax |
| scipy 1.14.1 → ≥ 1.15 (1.18.1) | jax ≥ 0.11 |
| numba 0.60 / llvmlite 0.43 → 0.68 / unpinned | numba 0.60 caps numpy < 2.1 (librosa needs numba) |
| numexpr 2.10.2 → unpinned | numpy 2 |
| tensorflow ≥ 2.18.1 → ≥ 2.19 (2.22.0) | TF 2.18 caps numpy < 2.1 |
| drop `label-studio-sdk==1.0.7` | caps numpy < 2; only used by the orphan `make_background.py` |

That is a feature-extraction-stack bump, so per CLAUDE.md it has to be
**measured, not assumed**: log-mel/MFCC/STFT bit-identity under the new
numpy/scipy/numba (as was done for librosa 0.11), and a TFLite parity check
under TF 2.22 — including that the converter's op versions still load in the
ESP32's TFLite Micro.

### Decision: option 1 (2026-12-05)

1. **Bump the stack** (above) and add jax for aarch64. **← chosen** One environment, most
   work up front, plus the parity checks. Brings numpy 2 everywhere, which is
   overdue anyway.
2. **A separate training-only venv on the AGX** for the `train_model` stage
   (training reads the already-extracted `balanced_data.h5`, so feature
   extraction stays on the pinned stack). Smaller blast radius, but
   `train_cnn.py` also imports mlflow/sklearn/pandas/librosa (via
   `features.py`), so the venv is not tiny, and dvc would run one stage under a
   different interpreter.
3. **Skip JAX, do 2B** (plain-torch loop). No dependency change; more code and
   a parity test to maintain.

## Phase 2: numpy-2 bump + JAX — verification

Shipped as a minimal bump (`50b2d18`): numpy 2.2.6 (the floor for jax 0.12),
scipy 1.15.3, numba 0.61.2 / llvmlite 0.44.0, tensorflow 2.20.0 (the first
without a numpy < 2.2 cap), label-studio-sdk dropped, `jax==0.12.1` everywhere
plus `jax[cuda13]` on linux/aarch64. Pins were kept as low as resolves rather
than the 2.5/2.22 the unconstrained resolver picked. `select_backend` defaults to
`jax` (`TRAIN_KERAS_BACKEND=torch` still works) and turns off XLA's 75% GPU
memory preallocation, which on the Jetson is system RAM.

**Parity, measured with the old and new environment on the same machine**
(three recordings: a short doorbell clip, the longest file, the bell template;
md5 of the float32 arrays; the int8 graph rebuilt from the same trained model
and calibration chunks):

| | AGX (where the pipeline extracts) | dev box (x86) |
|---|---|---|
| logmel, mfcc | **bit-identical** | differ in the last float32 bit (max rel 1e-7 logmel, 5e-3 on near-zero mfcc coefficients) |
| stft, yamnet | **bit-identical** | **bit-identical** |
| int8 TFLite ops + op versions | identical | identical |
| int8 TFLite predictions (500 calibration chunks) | bit-identical | bit-identical |
| TFLite bytes | 26976 → 26904 (TF 2.20 converter metadata) | same |
| `frontend_tables.h` (ESP32) | – | regenerates unchanged |

The x86 difference is numpy 2's bundled OpenBLAS in the mel projection: the
mel filterbank and the STFT power spectrum are bit-identical, `fb.dot(S)` is
not. Features have only ever been extracted on the AGX for training, where
nothing moved, so `data/features/` is not invalidated. (x86 and the AGX
already disagreed with each other in the last bit before the bump.)

TF 2.20 warns that `tf.lite.Interpreter` is deprecated in favour of
`ai_edge_litert`; it still works, but the next TF bump likely needs that swap.

**Accuracy: log-mel retrained on JAX, same dataset as the 2026-12-04 torch run**
(`c950f10`, MLflow `cnn-logmel@6903183`):

| | torch (2026-12-04) | JAX (2026-12-05) |
|---|---|---|
| fold 0 / 1 / 2 / 3 / 4 val F1 | 0.9825 / 0.9610 / 0.9187 / 0.9802 / 0.9844 | 0.9858 / 0.9641 / 0.9427 / 0.9799 / 0.9897 |
| `val_f1_score` | 0.9654 ± 0.0248 | **0.9724 ± 0.0172** |
| worst fold | 0.9187 | 0.9427 |
| `final_fit_epochs` | 21 | 29 |
| int8 `f1_drop` | 0.0012 | 0.0003 |
| int8 `max_score_deviation` | 0.156 | 0.225 |
| epochs / epoch time / ms per step | 175 / 16.6 s / 46 | 226 / 3.6 s / 10 |
| `train_model` stage | ~48 min | **15 min** |

Not a bit-reproduction (different RNG streams and kernels), and one seed is
not enough to call JAX *better*, but nothing regressed: every fold within
noise or above. JAX ran more epochs (later best epochs), so the per-epoch
speed-up (4.6×) is larger than the stage speed-up (3.2×).
`max_score_deviation` rose (0.156 → 0.225, against the 0.5 threshold); it is
observational and `f1_drop`/agreement improved, but watch it on the next runs.

## Full run under JAX (2026-12-05)

`agx.sh start` at `f1310f7`. Labels came back unchanged (refetch: 4 s), so the
baseline stages were all cached and the log-mel numbers are the ones from the
check above; mfcc, stft and yamnet ran on the same dataset as the 2026-12-04
torch run. yamnet/xgboost reproduced its 2026-12-04 scores exactly
(0.9215 ± 0.0209, every fold identical), which confirms the dataset and the
yamnet features did not move under the numpy-2 bump.

| Variant | torch 2026-12-04: val F1 | JAX: val F1 | torch: `train_model` | JAX: `train_model` | JAX epochs / s per epoch / ms per step |
|---|---|---|---|---|---|
| logmel | 0.9654 ± 0.0248 (worst 0.9187) | 0.9724 ± 0.0172 (worst 0.9427) | ~48 min | 15.2 min | 226 / 3.6 / 10 |
| mfcc | 0.9678 ± 0.0149 (worst 0.9391) | 0.9633 ± 0.0196 (worst 0.9263) | ~33 min | 12.3 min | 181 / 3.6 / 10 |
| stft | 0.9748 ± 0.0292 (worst 0.9171) | 0.9786 ± 0.0170 (worst 0.9456) | ~2 h 28 min | 69.5 min | 213 / 16.8 / 46 |
| yamnet (xgb) | 0.9215 ± 0.0209 | 0.9215 ± 0.0209 | – | 3.5 min | – |

Whole variants: mfcc 43 → 14 min, stft 2 h 39 → 73 min, yamnet 6 → 4 min;
`dvc push` 10 min → 10 s (little new). A full run with an uncached baseline
would now be roughly 1 h 50 min (plus any data-prep stages new labels trigger),
against ~5 h.

mfcc is the one variant that came out lower (−0.0045 mean, all within one std;
two folds up, three down). Single seed each, so treat the F1 differences in
both directions as noise until a second seed says otherwise.

int8 quantization (all gates passed): logmel `f1_drop` 0.0003 /
`max_score_deviation` 0.225; stft 0.0062 / 0.327; **mfcc 0.0029 / 0.506**,
i.e. at least one chunk moved by more than the 0.5 decision threshold under
int8. Not shipped (the ESP32 runs log-mel), but it is the largest deviation
recorded so far.

Utilisation during training (tegrastats, 5 s samples): mfcc GR3D avg 50%,
busiest CPU core avg 64%; stft GR3D avg **82%**, busiest core 59%. The
one-core-at-100% pattern is gone; stft is now GPU-bound and is ~65% of the run.

### What that means for the remaining phases

- **stft is the critical path** (73 of ~110 min). Batch size does not help it
  (measured), parallel folds would contend for a GPU that is already at 82%.
  The levers left are bf16 mixed precision (Phase 3) and running mfcc/yamnet
  concurrently with it (Phase 4, would hide ~18 min).
- **Phase 1 (parallel folds)** now targets only logmel+mfcc (~28 min), with the
  GPU at ~50% — maybe 1.5×, i.e. ~10 min. Low priority. (Done: ~1.3–1.45× on
  the CV loop, see below.)

## Phase 1: parallel folds — results (2026-12-05)

Branch `perf/agx-parallel-folds` (stacked on `perf/agx-training-speed`).
`TRAIN_FOLD_WORKERS=N` (env, default 1) trains the CV folds in N spawned
processes. Each worker reloads `balanced_data.h5` itself, never touches
MLflow, and returns its fold's scores, OOF predictions and best epoch; the
parent logs them in fold order and does the refit, exactly as before. It is an
env var rather than a param on purpose: worker count must not invalidate the
`train_model` cache. The flip side is that DVC cannot tell a 1-worker run from
a 5-worker one, so forcing a comparison rerun needs a no-op override
(`-S training.n_eval_folds=5`), not `-f` (which reruns the whole chain).

All runs on the AGX, JAX backend, same dataset:

| Run | workers | cv_seconds | CV epochs | s/epoch (per fold) | GPU mean | peak RAM | val F1 |
|---|---|---|---|---|---|---|---|
| log-mel `6903183` | 1 | 775 | 197 | 3.73 | ~50% | – | 0.9724 ± 0.0172 |
| log-mel `a19e13d` forced | 1 | 645 | 159 | 3.76 | – | – | 0.9644 ± 0.0254 |
| log-mel `a19e13d` | 5 | **534** | 187 | 9.88 | 66% | 18.6 GB | 0.9730 ± 0.0142 |
| stft `f1310f7` | 1 | 3598 | 186 | 16.55 | 82% | – | 0.9786 |
| stft `a19e13d` | 5 | 3621 | 204 | 71.8 | 88% | **39 GB** | 0.9784 ± 0.0235 |

- **log-mel/mfcc: ~1.3–1.45× on the CV loop.** Epoch throughput is 1.9×
  (5 × 3.75 s vs 9.88 s), but the wall time is bound by the slowest fold and
  every worker pays its own interpreter start, data load and XLA compile
  (~2 min with the GPU at 0%). At equal epoch counts (187) serial would take
  ~700 s, against 534 s. Saves ~2–4 min per variant.
- **stft: no gain.** Five folds share a GPU that was already at 82%; aggregate
  throughput barely moves (14.4 vs 16.6 s/epoch) and peak RAM goes to 39 of
  61 GB. stft stays serial.
- **Results are not bit-identical, and neither are two serial runs.** The
  same commit run serially twice gave fold 2 = 0.9427 and 0.9152, and the
  early-stopping epoch counts differ (197 vs 159). XLA on the GPU is not
  deterministic at this level, so the parallel run's 0.9730 is inside the
  serial run-to-run spread; the worker count itself changes nothing (the
  unit test asserts serial == parallel on CPU). Note the consequence for
  comparing variants: a ±0.01 move in `val_f1_score` between two runs is noise.

**Decision:** `pipeline.sh` sets `TRAIN_FOLD_WORKERS=5` for the log-mel
baseline and mfcc, and 1 for stft. Net effect on a full run: ~5 min, out of ~1 h 50.
The remaining time is stft (73 min); see Phase 3 (bf16) and Phase 4.

## Phase 3: bf16 mixed precision for stft — results (2026-12-05)

Branch `perf/agx-bf16` (stacked on `perf/agx-parallel-folds`).
`-S +model.cnn.precision=mixed_bfloat16` trains with bf16 compute and float32
weights. The key is deliberately absent from `params.yaml`: `model` is a
`train_model` param dependency as a whole, so adding a default there would
invalidate every cached variant. The output Dense is pinned to float32, and
both the fold models and the refit are copied to an all-float32 model before
predicting and saving (lossless, the variables are float32 already). So the
OOF scores, the metrics and `quantize_model` all see the same float32 graph
as before.

Microbenchmark (`bench_train.py keras --backend jax --precision …`, bs 32):

| Shape | float32 | mixed_bfloat16 |
|---|---|---|
| stft 129x250 | 15.5 s/epoch | **7.2 s/epoch** (2.1×; warm-up 33 → 56 s) |
| log-mel 40x100 | 3.69 s/epoch | 3.56 s/epoch (no gain) |

Full stft variant on the AGX (`cnn-stft@c27cff9` vs `cnn-stft@f1310f7`, both serial):

| | float32 | bf16 |
|---|---|---|
| s/epoch | 16.55 | **8.40** |
| cv_seconds (epochs) | 3598 (186) | **2168** (216) |
| final_fit_seconds (epochs) | 520 (27) | 306 (33) |
| `train_model` run | 69 min | **42 min** |
| GPU mean / peak RAM | 82% / – | 67% / 22.5 GB |
| val F1 | 0.9786 ± 0.0170 (worst 0.9456) | 0.9775 ± 0.0241 (worst 0.9300) |
| int8 f1_drop / max_score_deviation | 0.0062 / 0.327 | 0.0014 / 0.193 |

- **2× per epoch, 1.65× on the stage.** Early stopping ran 16% more epochs this
  time; with the run-to-run spread measured in Phase 1 that is noise, not a bf16
  effect.
- **Accuracy unchanged within noise.** The 0.001 drop in mean F1 and the worse
  fold 2 (0.9300 vs 0.9456) are inside the spread of two identical float32
  runs (log-mel: 0.9724 vs 0.9644, fold 2 0.9427 vs 0.9152).
- **Quantization is no worse**, if anything better (max deviation 0.33 → 0.19).
- **log-mel/mfcc stay float32.** No speed gain there, and the log-mel model is
  the one that ships.

**Decision:** `pipeline.sh` trains stft with `mixed_bfloat16`. A full run drops
from ~1 h 50 to ~1 h 20. The GPU is now at 67% during stft, so 2–3 parallel
folds for stft might pay off again (5 did not in float32, at 39 GB RAM).

## Progress log

- **2026-12-05 (late night)**: Phase 3 bf16 for stft done on `perf/agx-bf16`
  (`c27cff9`): stft `train_model` 69 → 42 min, val F1 0.9786 → 0.9775 (noise),
  int8 gate passed. Enabled for stft in `pipeline.sh`. Logs:
  `/mnt/data/projects/doorbell-bf16.log`, `doorbell-bf16-tegra.log`.

- **2026-12-05 (night)**: Phase 1 done on `perf/agx-parallel-folds` (`a19e13d`):
  1.3–1.45× on the log-mel/mfcc CV loop, nothing on stft; enabled for
  log-mel/mfcc in `pipeline.sh`. GPU nondeterminism measured (two serial runs:
  0.9724 vs 0.9644). Logs: `/mnt/data/projects/doorbell-folds-check.log`,
  `doorbell-folds-follow.log`, `doorbell-folds-tegra.log`.

- **2026-12-05 (evening)**: Full `agx.sh start` under JAX done (16:22–17:54); results
  above. Next candidates: bf16 for stft, then running variants concurrently.
- **2026-12-05 (later)**: Option 1 chosen. numpy-2 stack + JAX landed
  (`50b2d18`, `6903183`), parity measured on both machines, log-mel retrained
  on the AGX on JAX (`c950f10`, tegrastats in
  `/mnt/data/projects/doorbell-jax-check-tegra.log`). Next: a full
  `agx.sh start` run to get stft/mfcc timings under JAX and the Phase 0 stage
  timestamps, then decide whether Phase 1 is still worth it.
- **2026-12-05**: Measured the baseline and benchmarks above. Phase 0
  implemented. JAX spike done; findings above. Also fixed `agx.sh deploy`
  (bb2e837 had merged its `uv sync` and `git log` lines, so deploy failed
  before copying `.env`).
