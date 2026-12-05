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
| 1 | CV folds in parallel processes | open: re-measure first, the CPU bottleneck it targeted is gone |
| 3 | Accuracy-affecting speedups (batch size, patience, bf16) | open |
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

## Progress log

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
