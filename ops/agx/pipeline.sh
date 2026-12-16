#!/usr/bin/env bash
# Runs ON the AGX, started by agx.sh. Refetches the labels, runs the default
# pipeline, then the other feature variants as dvc experiments.
#
# `pipeline.sh champion` retrains only the model behind the MLflow `champion`
# alias: it aborts if params.yaml no longer describes it, and skips the variants.
#
# A failed variant does not stop the ones after it; a failed baseline does.
set -uo pipefail
cd "$(dirname "$0")/../.."

MODE=${1:-full}
case $MODE in
  full|champion) ;;
  *) echo "unknown mode '$MODE' (full|champion)" >&2; exit 2 ;;
esac

exec 9>/tmp/doorbell-pipeline.lock
flock -n 9 || { echo "a pipeline run is already in progress" >&2; exit 1; }

set -a; source .env; set +a
export PATH="$PWD/.venv/bin:$PATH"
# Quantization needs TensorFlow, and ~/.keras/keras.json on the AGX defaults to
# torch. Training picks JAX itself, see train_model.select_backend.
export KERAS_BACKEND=tensorflow
# CV folds in parallel processes: 1.3-1.45x on log-mel/mfcc. stft overrides it
# to 1 below (GPU already saturated, 5 copies peak at 39 GB RAM). See
# docs/agx-training-speed.md, Phase 1.
export TRAIN_FOLD_WORKERS=${TRAIN_FOLD_WORKERS:-5}

# GPU/CPU/RAM utilisation for the whole run, next to the pipeline log, so a
# slow stage can be told apart as GPU-bound or stuck on one CPU core.
TEGRA_LOG=${TEGRA_LOG:-../doorbell-tegrastats.log}
if command -v tegrastats >/dev/null; then
  tegrastats --interval 5000 > "$TEGRA_LOG" 2>&1 &
  TEGRA_PID=$!
  trap 'kill $TEGRA_PID 2>/dev/null' EXIT
fi

# dvc prints "Running stage 'x':" with no time; prefix a timestamped marker so
# per-stage durations can be read off the log.
stamp_stages() {
  local line
  while IFS= read -r line; do
    case $line in
      "Running stage "*) echo "=== $(date -Is) STAGE ${line#Running stage }" ;;
    esac
    printf '%s\n' "$line"
  done
}

step() {
  local name=$1 rc; shift
  echo "=== $(date -Is) START $name"
  "$@" 2>&1 | stamp_stages; rc=${PIPESTATUS[0]}
  echo "=== $(date -Is) END $name rc=$rc"
  return $rc
}

variant() {
  local name=$1; shift
  # --temp: keeps the overrides out of this workspace's params.yaml
  step "$name" dvc exp run --temp -n "$name" "$@"
}

if [[ $MODE == champion ]]; then
  step champion-check python src/champion.py || { echo "=== ABORTED"; exit 1; }
fi

step refetch dvc repro -f fetch_labeled_data || { echo "=== ABORTED"; exit 1; }
step baseline dvc repro || { echo "=== ABORTED"; exit 1; }

# Committed here so the variants start from a clean tree and agx.sh fetch can
# bring the result back over git.
git add dvc.lock models/quantized_metrics.json
git diff --cached --quiet || step commit git commit -q -m "Refresh dataset and retrain log-mel baseline on the AGX"

step lineage python src/lineage.py report
step label-issues python src/label_issues.py

if [[ $MODE == champion ]]; then
  step push dvc push
  echo "=== ALL_DONE"
  exit 0
fi

variant mfcc-cnn -S feature_extraction.type=mfcc \
  -S feature_extraction.features_dir=./data/features/mfcc-40c-320hop \
  -S +feature_extraction.n_mfcc=40
# bf16: 2x per epoch on stft at unchanged F1 (docs/agx-training-speed.md, Phase 3)
TRAIN_FOLD_WORKERS=1 variant stft-cnn -S feature_extraction.type=stft \
  -S feature_extraction.features_dir=./data/features/stft-256fft-128hop \
  -S feature_extraction.n_fft=256 -S feature_extraction.hop_length=128 \
  -S +model.cnn.precision=mixed_bfloat16
variant yamnet-xgb -S feature_extraction.type=yamnet \
  -S feature_extraction.features_dir=./data/features/yamnet \
  -S training.head=xgboost

step push dvc push
echo "=== ALL_DONE"
