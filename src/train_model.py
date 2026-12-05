"""Dispatch to the configured training head.

The DAG needs one static `cmd` for the train_model stage so that a variant
is `dvc exp run -S training.head=...` rather than a branch with a different
dvc.yaml. This picks the head and validates it against the feature
representation before either trainer starts loading TensorFlow.
"""

import os
import shutil

import yaml

from features import get_spec
from paths import MODEL_DIR

HEADS = ("cnn", "xgboost")


def check_compatible(head: str, feature_type: str) -> None:
    if head not in HEADS:
        raise SystemExit(
            f"unknown training.head {head!r}; known heads: {', '.join(HEADS)}"
        )
    spec = get_spec(feature_type)
    if head == "cnn" and not spec.keeps_time_axis:
        raise SystemExit(
            f"training.head 'cnn' needs a 2D (bins, frames) chunk, but feature "
            f"type {feature_type!r} pools the time axis away into a single "
            f"embedding vector. Use training.head 'xgboost' for {feature_type}."
        )


def select_backend() -> None:
    """Train on JAX unless TRAIN_KERAS_BACKEND says otherwise (e.g. torch).

    JAX compiles the whole train step with XLA. On the AGX that is ~5x faster
    per epoch than Keras-on-torch, whose per-op Python dispatch held one CPU
    core at 100% and the GPU at ~20% (docs/agx-training-speed.md). TensorFlow
    has no ARM GPU wheels, so it is not an option there.

    Set for this process only: the quantize/evaluate stages need TensorFlow for
    TFLite, and the saved .keras model is backend-neutral. Must run before
    keras is first imported.
    """
    backend = os.environ.get("TRAIN_KERAS_BACKEND", "jax")
    os.environ["KERAS_BACKEND"] = backend
    if backend == "jax":
        # XLA would otherwise reserve 75% of GPU memory up front, which on the
        # Jetson is 75% of the system RAM the dataset arrays also live in.
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def main():
    select_backend()

    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)

    head = params["training"]["head"]
    check_compatible(head, params["feature_extraction"]["type"])

    # A head switch must not leave the previous head's artifact sitting in
    # the output directory; dvc repro clears outs for us, a direct run does not.
    if MODEL_DIR.exists():
        shutil.rmtree(MODEL_DIR)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if head == "cnn":
        from train_cnn import main as train
    else:
        from train_xgboost import main as train

    train()


if __name__ == "__main__":
    main()
