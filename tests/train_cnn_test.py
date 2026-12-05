import unittest
import unittest.mock

import numpy as np

from src.train_cnn import build_model, fold_workers, normalization_stats, run_folds


class TestNormalizationStats(unittest.TestCase):

    def test_per_bin_stats_broadcast_shape(self):
        X = np.random.default_rng(0).normal(5.0, 2.0, size=(10, 13, 62, 1)).astype(np.float32)
        mean, std = normalization_stats(X)
        self.assertEqual(mean.shape, (13, 1, 1))
        self.assertEqual(std.shape, (13, 1, 1))
        normalized = (X - mean) / std
        self.assertAlmostEqual(float(normalized.mean()), 0.0, places=4)
        self.assertAlmostEqual(float(normalized.std()), 1.0, places=3)

    def test_zero_variance_bin_does_not_divide_by_zero(self):
        X = np.ones((4, 3, 5, 1), dtype=np.float32)
        _, std = normalization_stats(X)
        self.assertTrue((std > 0).all())


class TestBuildModel(unittest.TestCase):

    def test_binary_output_and_param_budget(self):
        for input_shape in [(13, 62, 1), (129, 250, 1)]:
            model = build_model(input_shape, dropout=0.3)
            # GlobalAveragePooling makes the parameter count independent of
            # the input size — same small model for MFCC and spectrogram
            self.assertLess(model.count_params(), 200_000)
            out = model.predict(np.zeros((2, *input_shape), dtype=np.float32), verbose=0)
            self.assertEqual(out.shape, (2, 1))
            self.assertTrue(((out >= 0) & (out <= 1)).all())


class TestRunFolds(unittest.TestCase):
    """Parallel folds must be an execution detail: same seeds, same data,
    same results as training the folds one after another."""

    MODEL_PARAMS = {
        "learning_rate": 0.01, "batch_size": 8, "epochs": 2,
        "early_stopping_patience": 1, "dropout": 0.0,
    }

    def _tasks(self, n):
        idx = np.arange(n)
        return [
            (fold, idx[idx % 2 != fold], idx[idx % 2 == fold], self.MODEL_PARAMS, 7, fold == 0)
            for fold in range(2)
        ]

    def test_parallel_matches_serial_in_fold_order(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(32, 8, 10, 1)).astype(np.float32)
        y = (X.mean(axis=(1, 2, 3)) > 0).astype(np.float32)
        serial = list(run_folds(self._tasks(len(y)), X, y, workers=1))
        parallel = list(run_folds(self._tasks(len(y)), X, y, workers=2))

        self.assertEqual([r["fold"] for r in parallel], [0, 1])
        for s, p in zip(serial, parallel):
            np.testing.assert_allclose(s["val_scores"], p["val_scores"], atol=1e-5)
            self.assertEqual(s["fold_val"], p["fold_val"])
            self.assertEqual(s["best_epoch"], p["best_epoch"])
        # only fold 0 carries its per-epoch curve back to the parent
        self.assertTrue(parallel[0]["epoch_logs"])
        self.assertIn("epoch_seconds", parallel[0]["epoch_logs"][0])
        self.assertEqual(parallel[1]["epoch_logs"], [])

    def test_fold_workers_env(self):
        with unittest.mock.patch.dict("os.environ", {"TRAIN_FOLD_WORKERS": "5"}):
            self.assertEqual(fold_workers(), 5)
        with unittest.mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(fold_workers(), 1)


if __name__ == "__main__":
    unittest.main()
