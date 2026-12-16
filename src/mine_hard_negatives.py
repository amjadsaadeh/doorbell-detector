"""Score every external noise-pool window with the trained model.

The windows the model takes for a doorbell are the hard negatives: worth far
more as background examples than a random draw, most of which the model already
scores at ~0. select_chunks.py reads the table this writes and fills its
external share from the top of it.

Deliberately **not** a DVC stage. It needs models/trained, which is downstream
of select_chunks, so as a stage it would close a cycle. The table is committed
to git instead and is a plain dependency of select_chunks: mining is a decision
you take (and can diff), not something every `dvc repro` redoes.

    set -a; source .env; set +a
    uv run dvc pull train_model select_chunks fetch_noise_esc50 fetch_noise_demand
    PYTHONPATH=src KERAS_BACKEND=torch uv run python src/mine_hard_negatives.py

torch because it is the one backend that also runs on a CPU without AVX; the
scores do not depend on it.

The shipped model is refit on every chunk, so it has trained on the external
windows drawn last time and scores those too low. Where the last run also has a
held-out score for a window (data/predictions), the higher of the two is used.
Windows that were not drawn have only the shipped model's score.
"""

import functools
from multiprocessing import get_context

import numpy as np
import pandas as pd
import soundfile as sf
import yaml

from audio_sources import external_background_rows, resolve_audio_path
from features import get_spec
from paths import MANIFEST_PATH, MODEL_DIR, OOF_PREDICTIONS
from select_chunks import EXTERNAL_SCORES, cut_into_chunks

KEY = ["audio_file_name", "chunk_start"]


def external_windows(params: dict) -> pd.DataFrame:
    """Exactly the external windows select_chunks.py can draw."""
    rows = external_background_rows(params["augmentation"]["external_noise_pools"])
    rows["end"] = [
        sf.info(str(resolve_audio_path(name))).duration
        for name in rows["audio_file_name"]
    ]
    return cut_into_chunks(rows, params["chunk_size"], params["chunk_overlap"])


def _file_features(item, feature_params: dict) -> np.ndarray:
    name, starts, chunk_size = item
    spec = get_spec(feature_params["type"])
    array = spec.extract(
        resolve_audio_path(name), **{k: feature_params[k] for k in spec.params}
    )
    return np.stack(
        [spec.slice_chunk(array, s, s + chunk_size, feature_params) for s in starts]
    )


def score_windows(windows: pd.DataFrame, params: dict) -> np.ndarray:
    """The trained CNN's doorbell probability per window, in row order."""
    import keras

    feature_params = params["feature_extraction"]
    if params["training"]["head"] != "cnn" or feature_params["type"] == "stft":
        raise SystemExit("mining supports the cnn head on logmel or mfcc features")

    model = keras.models.load_model(MODEL_DIR / "cnn_model.keras", compile=False)
    stats = np.load(MODEL_DIR / "cnn_normalization.npz")

    groups = windows.groupby("audio_file_name", sort=False).indices
    items = [
        (name, windows["chunk_start"].to_numpy()[idx], params["chunk_size"])
        for name, idx in groups.items()
    ]
    worker = functools.partial(_file_features, feature_params=feature_params)
    # spawn: keras is already loaded here, and a forked TensorFlow can deadlock
    with get_context("spawn").Pool() as pool:
        features = pool.map(worker, items, chunksize=16)

    X = np.concatenate(features)[..., np.newaxis]
    scores = np.empty(len(windows))
    scores[np.concatenate(list(groups.values()))] = model.predict(
        (X - stats["mean"]) / stats["std"], batch_size=256, verbose=0
    )[:, 0]
    return scores


def add_held_out_scores(windows: pd.DataFrame, manifest: pd.DataFrame, oof: pd.DataFrame):
    """Raise a window's score to its out-of-fold one, where it has one."""
    held_out = manifest[KEY].join(oof.set_index("row_index")["y_score"], how="inner")
    merged = windows.merge(held_out, on=KEY, how="left", validate="one_to_one")
    return merged.assign(score=merged[["score", "y_score"]].max(axis=1))


def main():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)

    windows = external_windows(params)
    windows["score"] = score_windows(windows, params)
    windows = add_held_out_scores(
        windows,
        pd.read_csv(MANIFEST_PATH, low_memory=False),
        pd.read_csv(OOF_PREDICTIONS, low_memory=False),
    )

    table = windows[[*KEY, "score"]].sort_values(
        ["score", *KEY], ascending=[False, True, True]
    )
    EXTERNAL_SCORES.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(EXTERNAL_SCORES, index=False, float_format="%.4f")
    print(f"{len(table)} windows scored -> {EXTERNAL_SCORES}")
    for threshold in (0.5, 0.1, 0.01):
        hit = table[table["score"] >= threshold]
        print(
            f"  score >= {threshold}: {len(hit)} windows "
            f"from {hit['audio_file_name'].nunique()} files"
        )


if __name__ == "__main__":
    main()
