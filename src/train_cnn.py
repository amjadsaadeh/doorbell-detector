"""
Small keyword-spotting-style CNN trained on the 2D time-frequency chunks in
balanced_data.h5 (proposal 1). Feature-representation agnostic like
train_xgboost.py: it auto-detects the *_features column, so the same script
trains on MFCC (cnn-mfcc branch) or STFT spectrogram (cnn-spectrogram
branch) chunks — the runs are named cnn-<feature_type>@<commit> (src/tracking.py).

Unlike the XGBoost path the chunks are NOT flattened: the depthwise-
separable CNN sees the (n_bins, n_frames) structure directly, which is the
point of this experiment. Split, MLflow logging and dataset lineage mirror
train_xgboost.py so runs stay comparable across model families.
"""

import os
import time

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import yaml
from sklearn.metrics import ConfusionMatrixDisplay

from cnn_model import build_model
from dataset import load_dataset
from oof import DECISION_THRESHOLD, OutOfFoldPredictions
from paths import MODEL_DIR
from splits import aggregate_fold_metrics, iter_folds
from tracking import (
    MLFLOW_EXPERIMENT_NAME,
    run_name,
    run_tags,
    write_run_handoff,
)
from train_xgboost import compute_metrics, log_data_quality

MODEL_PATH = MODEL_DIR / "cnn_model.keras"


def normalization_stats(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-frequency-bin mean/std over the training set (samples x time),
    shaped for broadcasting onto (n, bins, frames, 1) batches."""
    mean = X_train.mean(axis=(0, 2, 3), keepdims=True)[0]
    std = X_train.std(axis=(0, 2, 3), keepdims=True)[0]
    return mean, np.maximum(std, 1e-6)


def build_and_compile(input_shape, model_params: dict):
    import keras

    model = build_model(input_shape, model_params["dropout"])
    model.compile(
        optimizer=keras.optimizers.Adam(model_params["learning_rate"]),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    # Plain keras, not tensorflow.keras: the backend is chosen per process, see
    # train_model.select_backend.
    import keras

    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)
    model_params = params["model"]["cnn"]
    training = params["training"]

    X, y, le, feature_type, groups = load_dataset(params)

    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    # See tracking.run_tags: feature_type/head/dataset_md5 are tags rather
    # than params because the UI can only group and filter by tags, and those
    # are the axes a variant sweep is compared along.
    with mlflow.start_run(
        run_name=run_name("cnn", feature_type),
        tags=run_tags("cnn", feature_type, stage="train"),
    ) as run:
        # Handed to evaluate_quantized so its run nests under this one.
        write_run_handoff(run.info.run_id)
        mlflow.log_param("keras_backend", keras.backend.backend())
        mlflow.log_param("n_chunks", X.shape[0])
        mlflow.log_param("input_shape", str(X.shape[1:]))
        mlflow.log_param("test_size", training["test_size"])
        mlflow.log_params(model_params)
        log_data_quality()

        # Per-epoch train/val curves, the CNN counterpart of the per-round
        # eval_set metrics mlflow autologs for XGBoost. Only fold 0 gets one:
        # five overlapping series on the same step axis is unreadable.
        class EpochLogger(keras.callbacks.Callback):
            def on_epoch_begin(self, epoch, logs=None):
                self.started = time.perf_counter()

            def on_epoch_end(self, epoch, logs=None):
                # epoch_seconds is how a training-speed change shows up in
                # the comparison table; epoch 0 includes graph tracing/compile.
                mlflow.log_metrics(
                    {
                        **{k: float(v) for k, v in (logs or {}).items()},
                        "epoch_seconds": time.perf_counter() - self.started,
                    },
                    step=epoch,
                )

        val_per_fold, train_per_fold, test_fractions, best_epochs = [], [], [], []
        fit_seconds, epochs_run = [], []
        cv_started = time.perf_counter()
        fold0_eval = None
        # Every fold's held-out scores, kept per chunk rather than collapsed
        # into a metric -- the only honest per-sample record this pipeline
        # produces, and the input to src/inspect_dataset.py.
        oof = OutOfFoldPredictions(len(y))

        for fold, train_idx, test_idx, n_splits in iter_folds(
            X, y, groups, training["test_size"], training["n_eval_folds"]
        ):
            # Offset per fold so each fold is independently reproducible
            # rather than every fold sharing one initialization.
            keras.utils.set_random_seed(training["random_state"] + fold)

            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # CNNs (unlike trees) need scaled inputs; stats come from this
            # fold's training portion only, never the whole dataset
            mean, std = normalization_stats(X_train)
            X_train = (X_train - mean) / std
            X_test = (X_test - mean) / std

            model = build_and_compile(X_train.shape[1:], model_params)

            early_stopping = keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=model_params["early_stopping_patience"],
                restore_best_weights=True,
            )
            callbacks = [early_stopping]
            if fold == 0:
                callbacks.append(EpochLogger())

            fit_started = time.perf_counter()
            history = model.fit(
                X_train,
                y_train,
                validation_data=(X_test, y_test),
                epochs=model_params["epochs"],
                batch_size=model_params["batch_size"],
                callbacks=callbacks,
                verbose=2,
            )
            fit_seconds.append(time.perf_counter() - fit_started)
            epochs_run.append(len(history.epoch))

            # Keep the raw sigmoid, not just the thresholded label: how close
            # a chunk sat to the boundary is what the inspector filters on.
            val_scores = model.predict(X_test, verbose=0)[:, 0]
            y_pred = (val_scores > DECISION_THRESHOLD).astype(int)
            y_train_pred = (
                model.predict(X_train, verbose=0)[:, 0] > DECISION_THRESHOLD
            ).astype(int)
            oof.add(fold, test_idx, y_test, val_scores)

            fold_val = compute_metrics(y_test, y_pred, "val")
            fold_train = compute_metrics(y_train, y_train_pred, "train")
            # step=fold rather than a fold{i}_ prefix -- see the same call in
            # train_xgboost.py. Prefixing turned per-fold detail into 40
            # permanent columns of the cross-run comparison table.
            mlflow.log_metrics(
                {
                    **{f"byfold_{k}": v for k, v in {**fold_val, **fold_train}.items()},
                    "byfold_fit_seconds": fit_seconds[-1],
                    "byfold_epochs": epochs_run[-1],
                },
                step=fold,
            )
            val_per_fold.append(fold_val)
            train_per_fold.append(fold_train)
            test_fractions.append(len(test_idx) / len(y))
            # Where val_loss actually bottomed out. The final refit has no
            # validation split to early-stop against, so it borrows the
            # epoch count these folds converged at.
            best_epochs.append(getattr(early_stopping, "best_epoch", len(history.epoch) - 1) + 1)

            print(
                f"fold {fold}: val_f1={fold_val['val_f1_score']:.4f} "
                f"({len(test_idx)} chunks)"
            )

            # Fold 0's held-out predictions are kept only for the confusion
            # matrix; the shipped model is the full-data refit below.
            if fold == 0:
                fold0_eval = (y_test, y_pred)

        n_evaluated = len(val_per_fold)
        mlflow.log_param("n_eval_folds", n_evaluated)
        mlflow.log_param(
            "split_strategy",
            f"StratifiedGroupKFold by split_group, {n_evaluated}/{n_splits} folds evaluated",
        )
        mlflow.log_param(
            "realized_test_fraction", round(float(np.mean(test_fractions)), 4)
        )

        # Wall-clock cost of the CV block, the part of train_model a speed
        # change (batch size, backend, parallel folds) is meant to move.
        # seconds_per_epoch normalises away early stopping's varying length.
        mlflow.log_metrics(
            {
                "cv_seconds": time.perf_counter() - cv_started,
                "cv_epochs": float(sum(epochs_run)),
                "seconds_per_epoch": sum(fit_seconds) / sum(epochs_run),
            }
        )

        val_summary = aggregate_fold_metrics(val_per_fold)
        mlflow.log_metrics(val_summary)
        mlflow.log_metrics(aggregate_fold_metrics(train_per_fold))

        print(
            f"val_f1 across {n_evaluated} folds: "
            f"{val_summary['val_f1_score']:.4f} "
            f"+/- {val_summary['val_f1_score_std']:.4f} "
            f"(worst {val_summary['val_f1_score_min']:.4f})"
        )

        oof_path = oof.write()
        oof_summary = oof.summary()
        mlflow.log_metrics(oof_summary)
        # Also an MLflow artifact, not only a DVC output: the run that scored
        # these chunks is the one whose errors they are.
        mlflow.log_artifact(oof_path, artifact_path="predictions")
        print(
            f"out-of-fold: {int(oof_summary['oof_errors'])} errors on "
            f"{int(oof_summary['oof_chunks'])} held-out chunks "
            f"({oof_summary['oof_coverage']:.0%} of the dataset) -> {oof_path}"
        )

        y_test, y_pred = fold0_eval
        fig, ax = plt.subplots()
        ConfusionMatrixDisplay.from_predictions(
            le.inverse_transform(y_test), le.inverse_transform(y_pred), ax=ax
        )
        mlflow.log_figure(fig, "confusion_matrix_fold0.png")
        plt.close(fig)

        # ---- Final model: refit on 100% of the chunks ----
        #
        # The CV block above is the generalization estimate and is the only
        # thing entitled to make one; this refit is the deliverable, and it
        # gets the ~20% of chunks that sat in the validation fold of every
        # single CV model.
        #
        # The consequence is deliberate and has to be understood downstream:
        # this model has NO held-out data, so nothing after this point can
        # measure its accuracy honestly. evaluate_quantized.py therefore
        # measures a float-vs-int8 delta rather than a quality score.
        final_epochs = max(1, round(float(np.mean(best_epochs))))
        mlflow.log_param("final_fit_epochs", final_epochs)
        mlflow.log_param("final_fit_chunks", int(len(y)))
        print(
            f"refitting on all {len(y)} chunks for {final_epochs} epochs "
            f"(mean best epoch across folds: {np.mean(best_epochs):.1f})"
        )

        keras.utils.set_random_seed(training["random_state"])
        mean, std = normalization_stats(X)
        X_full = (X - mean) / std

        model = build_and_compile(X_full.shape[1:], model_params)
        mlflow.log_param("n_model_params", model.count_params())
        # No EarlyStopping: there is no validation split to monitor. The epoch
        # count comes from where the CV folds actually converged, which is the
        # only unbiased estimate available here.
        fit_started = time.perf_counter()
        model.fit(
            X_full,
            y,
            epochs=final_epochs,
            batch_size=model_params["batch_size"],
            verbose=2,
        )
        mlflow.log_metric("final_fit_seconds", time.perf_counter() - fit_started)

        y_full_pred = (model.predict(X_full, verbose=0)[:, 0] > 0.5).astype(int)
        # Named to keep it unmistakable that this is in-sample: it is a
        # did-it-fit check, not a performance claim.
        mlflow.log_metrics(compute_metrics(y, y_full_pred, "insample_full"))

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        model.save(MODEL_PATH)
        mlflow.log_artifact(MODEL_PATH)
        # Inference needs the same normalization; keep the stats next to the
        # model weights
        stats_path = MODEL_PATH.with_name("cnn_normalization.npz")
        np.savez(stats_path, mean=mean, std=std)
        mlflow.log_artifact(stats_path)


if __name__ == "__main__":
    main()
