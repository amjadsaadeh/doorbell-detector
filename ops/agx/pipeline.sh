#!/usr/bin/env bash
# Runs ON the AGX, started by agx.sh. Refetches the labels, runs the default
# pipeline, then the other feature variants as dvc experiments.
#
# A failed variant does not stop the ones after it; a failed baseline does.
set -uo pipefail
cd "$(dirname "$0")/../.."

exec 9>/tmp/doorbell-pipeline.lock
flock -n 9 || { echo "a pipeline run is already in progress" >&2; exit 1; }

set -a; source .env; set +a
export PATH="$PWD/.venv/bin:$PATH"
# GPU training on torch; quantization needs TensorFlow. Both are explicit because
# ~/.keras/keras.json on the AGX defaults to torch. See train_model.select_backend.
export TRAIN_KERAS_BACKEND=torch KERAS_BACKEND=tensorflow

step() {
  local name=$1 rc; shift
  echo "=== $(date -Is) START $name"
  "$@"; rc=$?
  echo "=== $(date -Is) END $name rc=$rc"
  return $rc
}

variant() {
  local name=$1; shift
  # --temp: keeps the overrides out of this workspace's params.yaml
  step "$name" dvc exp run --temp -n "$name" "$@"
}

step refetch dvc repro -f fetch_labeled_data || { echo "=== ABORTED"; exit 1; }
step baseline dvc repro || { echo "=== ABORTED"; exit 1; }

# Committed here so the variants start from a clean tree and agx.sh fetch can
# bring the result back over git.
git add dvc.lock models/quantized_metrics.json
git diff --cached --quiet || step commit git commit -q -m "Refresh dataset and retrain log-mel baseline on the AGX"

step lineage python src/lineage.py report
step label-issues python src/label_issues.py

variant mfcc-cnn -S feature_extraction.type=mfcc \
  -S feature_extraction.features_dir=./data/features/mfcc-40c-320hop \
  -S +feature_extraction.n_mfcc=40
variant stft-cnn -S feature_extraction.type=stft \
  -S feature_extraction.features_dir=./data/features/stft-256fft-128hop \
  -S feature_extraction.n_fft=256 -S feature_extraction.hop_length=128
variant yamnet-xgb -S feature_extraction.type=yamnet \
  -S feature_extraction.features_dir=./data/features/yamnet \
  -S training.head=xgboost

step push dvc push
echo "=== ALL_DONE"
