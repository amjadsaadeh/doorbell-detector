"""Training-throughput microbenchmark for the AGX (docs/agx-training-speed.md).

Times steady-state epochs of the train_cnn.py architecture on ~one CV fold's
worth of real chunks (random labels: speed, not accuracy, is measured here).

    # Keras, any backend (keras on jax needs the spike venv, see the doc)
    python ops/agx/bench_train.py keras --backend torch --batch-size 32
    # The same network in plain PyTorch, data resident on the GPU: the
    # framework-overhead-free reference
    python ops/agx/bench_train.py torch --batch-size 32 [--compile reduce-overhead]
    # --shape 129x250 swaps in random data of the stft geometry
    # --precision mixed_bfloat16 (keras mode) trains with bf16 compute

Run from the repo root on the AGX; reads data/balanced_data.h5.
"""

import argparse
import json
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=["keras", "torch"])
parser.add_argument("--backend", default="torch", help="keras backend (keras mode)")
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--epochs", type=int, default=4, help="first one is warm-up")
parser.add_argument("--shape", help="e.g. 129x250: random data of that geometry")
parser.add_argument("--compile", help="torch.compile mode (torch mode)")
parser.add_argument("--precision", default="float32", help="keras dtype policy, e.g. mixed_bfloat16")
parser.add_argument("--data", default="data/balanced_data.h5")
args = parser.parse_args()

if args.mode == "keras":
    os.environ["KERAS_BACKEND"] = args.backend

import h5py  # noqa: E402
import numpy as np  # noqa: E402

with h5py.File(args.data) as handle:
    X = handle["features"][...][..., None].astype("float32")
if args.shape:
    rows, cols = map(int, args.shape.split("x"))
    X = np.random.default_rng(0).standard_normal((len(X), rows, cols, 1), dtype="float32")
X = (X - X.mean()) / X.std()
n = min(len(X), 11000)  # ~one CV fold's training portion
X = X[:n]
y = (np.random.default_rng(1).random(n) > 0.5).astype("float32")
bs = args.batch_size
times = []

if args.mode == "keras":
    sys.path.insert(0, "src")
    import keras

    from cnn_model import build_model

    keras.config.set_dtype_policy(args.precision)
    model = build_model(X.shape[1:], 0.3)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])

    class Timer(keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self.started = time.perf_counter()

        def on_epoch_end(self, epoch, logs=None):
            times.append(time.perf_counter() - self.started)

    model.fit(X, y, batch_size=bs, epochs=args.epochs, validation_data=(X[:2500], y[:2500]),
              verbose=0, callbacks=[Timer()])
    label = f"keras/{keras.backend.backend()}/{args.precision}"
else:
    import torch
    from torch import nn

    torch.backends.cudnn.benchmark = True

    def separable(cin, cout):
        return [nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False), nn.Conv2d(cin, cout, 1, bias=False)]

    net = nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        *separable(32, 64), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        *separable(64, 128), nn.BatchNorm2d(128), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1),
    ).cuda()
    optimizer = torch.optim.Adam(net.parameters(), 1e-3, fused=True)
    loss_fn = nn.BCEWithLogitsLoss()
    if args.compile:
        net = torch.compile(net, mode=args.compile)
    Xg = torch.from_numpy(X).permute(0, 3, 1, 2).contiguous().cuda()
    yg = torch.from_numpy(y).cuda()
    for _ in range(args.epochs):
        started = time.perf_counter()
        order = torch.randperm(n, device="cuda")
        for i in range(0, n, bs):
            idx = order[i:i + bs]
            optimizer.zero_grad(set_to_none=True)
            loss_fn(net(Xg[idx])[:, 0], yg[idx]).backward()
            optimizer.step()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - started)
    label = "torch" + (f"+compile({args.compile})" if args.compile else "")

print(json.dumps({
    "setup": label, "batch_size": bs, "shape": list(X.shape[1:]),
    "warmup_epoch_s": round(times[0], 2),
    "steady_epoch_s": round(float(np.median(times[1:])), 2),
}))
