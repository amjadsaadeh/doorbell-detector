"""Tests for chunk selection (src/select_chunks.py) and the audio-source
helpers it uses. Replaces draw_data_test.py, which covered these before the
sampling moved out of draw_data.py.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from src.audio_sources import external_background_rows
from src.select_chunks import balance_chunks, cut_into_chunks


class TestExternalBackgroundRows(unittest.TestCase):

    def test_one_background_row_per_pool_file(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            pool_dir = Path(tmp_dir) / "esc50"
            pool_dir.mkdir()
            samples = np.zeros(16000, dtype=np.int16)
            sf.write(pool_dir / "a.wav", samples, 16000)
            sf.write(pool_dir / "b.wav", samples, 16000)

            rows = external_background_rows([str(pool_dir)])

            self.assertEqual(len(rows), 2)
            self.assertTrue((rows["label"] == "background").all())
            self.assertTrue((rows["noise_pool"] == "esc50").all())
            self.assertTrue((rows["start"] == 0.0).all())
            # no end time: the real file duration is filled in downstream,
            # like tag-only real background annotations
            self.assertTrue(rows["end"].isna().all())
            self.assertEqual(list(rows["audio_file_name"]), ["a.wav", "b.wav"])

    def test_empty_pool_list(self):
        self.assertEqual(len(external_background_rows([])), 0)


def _annotation(name, label, start, end, noise_pool=np.nan):
    return {
        "annotation_id": f"{name}-{label}",
        "file_id": name,
        "start": start,
        "end": end,
        "label": label,
        "audio_file_name": f"{name}.wav",
        "remote_audio_path": "",
        "noise_pool": noise_pool,
        "split_group": f"{name}.wav",
    }


class TestCutIntoChunks(unittest.TestCase):

    def test_sliding_window_respects_overlap(self):
        annotations = pd.DataFrame([_annotation("rec", "front_doorbell", 0.0, 10.0)])
        chunks = cut_into_chunks(annotations, chunk_size=2000, chunk_overlap=250)
        starts = list(chunks["chunk_start"])
        self.assertEqual(starts[:3], [0, 250, 500])
        # last window must end inside the annotation
        self.assertLess(chunks["chunk_end"].max(), 10_000)

    def test_annotation_shorter_than_chunk_yields_nothing(self):
        annotations = pd.DataFrame([_annotation("blip", "front_doorbell", 0.0, 1.5)])
        self.assertEqual(len(cut_into_chunks(annotations, 2000, 250)), 0)

    def test_chunk_end_is_chunk_size_past_start(self):
        annotations = pd.DataFrame([_annotation("rec", "background", 0.0, 6.0)])
        chunks = cut_into_chunks(annotations, chunk_size=2000, chunk_overlap=500)
        self.assertTrue(((chunks["chunk_end"] - chunks["chunk_start"]) == 2000).all())


class TestBalanceChunks(unittest.TestCase):

    def setUp(self):
        self.params = {
            "inbalance_ratio": 1.0,
            "hard_negatives": {"share": 0.5, "max_windows_per_file": 4},
        }
        annotations = pd.DataFrame(
            [
                _annotation("bell", "front_doorbell", 0.0, 30.0),
                _annotation("room", "background", 0.0, 15.0),
                *[
                    _annotation(f"esc{i}", "background", 0.0, 5.0, noise_pool="esc50")
                    for i in range(20)
                ],
            ]
        )
        self.chunks = cut_into_chunks(annotations, 2000, 250)
        external = self.chunks[self.chunks["noise_pool"].notna()]
        # esc0 is the hardest file, esc19 the easiest
        self.scores = external[["audio_file_name", "chunk_start"]].assign(
            score=[1 - int(f[3:-4]) / 20 for f in external["audio_file_name"]]
        )

    def balance(self, scores="default", **overrides):
        scores = self.scores if isinstance(scores, str) else scores
        return balance_chunks(self.chunks, {**self.params, **overrides}, scores)

    def external(self, balanced):
        return balanced[balanced["noise_pool"].notna()]

    def test_background_matches_positive_count(self):
        counts = self.balance().groupby("label").size()
        self.assertEqual(counts["background"], counts["front_doorbell"])

    def test_every_real_background_window_is_used(self):
        real = lambda df: df[(df["label"] == "background") & df["noise_pool"].isna()]
        self.assertEqual(len(real(self.balance())), len(real(self.chunks)))

    def test_real_background_is_kept_even_above_the_target(self):
        balanced = self.balance(inbalance_ratio=0.1)
        background = balanced[balanced["label"] == "background"]
        self.assertEqual(len(background), 52)
        self.assertEqual(len(self.external(balanced)), 0)

    def test_hardest_files_are_drawn_up_to_the_cap(self):
        share_one = {"share": 1.0, "max_windows_per_file": 4}
        external = self.external(self.balance(hard_negatives=share_one))
        per_file = external["audio_file_name"].value_counts()
        # 112 bells - 52 real = 60 external = the 15 hardest files x 4
        self.assertEqual(set(per_file.index), {f"esc{i}.wav" for i in range(15)})
        self.assertTrue((per_file == 4).all())

    def test_no_window_is_drawn_twice(self):
        external = self.external(self.balance())
        self.assertFalse(external.duplicated(["audio_file_name", "chunk_start"]).any())

    def test_share_zero_needs_no_scores(self):
        random_only = {"share": 0, "max_windows_per_file": 4}
        balanced = self.balance(scores=None, hard_negatives=random_only)
        self.assertEqual(len(self.external(balanced)), 60)

    def test_stale_scores_are_refused(self):
        with self.assertRaises(SystemExit) as ctx:
            self.balance(scores=self.scores.iloc[1:])
        self.assertIn("mine_hard_negatives", str(ctx.exception))

    def test_selection_is_deterministic(self):
        """Feature variants re-run this stage independently; identical input
        must give an identical manifest or the comparison is meaningless."""
        pd.testing.assert_frame_equal(self.balance(), self.balance())

    def test_rows_are_shuffled_not_grouped_by_label(self):
        labels = list(self.balance()["label"])
        transitions = sum(a != b for a, b in zip(labels, labels[1:]))
        self.assertGreater(transitions, len(labels) // 10)


class TestHeldOutScores(unittest.TestCase):

    def test_higher_of_shipped_and_held_out_score_wins(self):
        from src.mine_hard_negatives import add_held_out_scores

        windows = pd.DataFrame(
            {
                "audio_file_name": ["a.wav", "a.wav", "b.wav"],
                "chunk_start": [0, 250, 0],
                "score": [0.1, 0.6, 0.3],
            }
        )
        manifest = pd.DataFrame(
            {"audio_file_name": ["a.wav", "bell.wav", "a.wav"], "chunk_start": [250, 0, 0]}
        )
        oof = pd.DataFrame({"row_index": [0, 1, 2], "y_score": [0.2, 0.9, 0.8]})
        scored = add_held_out_scores(windows, manifest, oof)
        self.assertEqual(list(scored["score"]), [0.8, 0.6, 0.3])


class TestHeadCompatibility(unittest.TestCase):

    def test_cnn_rejects_time_pooled_features(self):
        from src.train_model import check_compatible

        with self.assertRaises(SystemExit) as ctx:
            check_compatible("cnn", "yamnet")
        self.assertIn("xgboost", str(ctx.exception))

    def test_xgboost_accepts_any_feature_type(self):
        from src.train_model import check_compatible

        for feature_type in ["mfcc", "logmel", "stft", "yamnet"]:
            with self.subTest(feature_type):
                check_compatible("xgboost", feature_type)

    def test_unknown_head_is_reported(self):
        from src.train_model import check_compatible

        with self.assertRaises(SystemExit) as ctx:
            check_compatible("randomforest", "logmel")
        self.assertIn("randomforest", str(ctx.exception))



class TestIterFolds(unittest.TestCase):
    """Cross-validation splitting. Single-fold scoring is what let every
    variant report val F1 1.0000 on ~183 chunks."""

    def setUp(self):
        from src.splits import iter_folds

        self.iter_folds = iter_folds
        rng = np.random.default_rng(0)
        self.n = 300
        self.X = rng.normal(size=(self.n, 4))
        self.y = np.tile([0, 1], self.n // 2)
        # 30 source recordings, 10 chunks each — the leakage unit
        self.groups = np.repeat(np.arange(30), 10)

    def folds(self, test_size=0.2, n_eval_folds=None):
        return list(self.iter_folds(self.X, self.y, self.groups, test_size, n_eval_folds))

    def test_evaluates_every_fold_by_default(self):
        folds = self.folds()
        self.assertEqual(len(folds), 5)
        self.assertEqual([f[0] for f in folds], [0, 1, 2, 3, 4])

    def test_test_folds_are_disjoint_and_cover_the_dataset(self):
        seen = np.concatenate([test_idx for _, _, test_idx, _ in self.folds()])
        self.assertEqual(len(seen), len(set(seen.tolist())), "folds overlap")
        self.assertEqual(sorted(seen.tolist()), list(range(self.n)))

    def test_no_group_spans_train_and_test(self):
        """The leakage guarantee: a recording's chunks stay on one side."""
        for _, train_idx, test_idx, _ in self.folds():
            self.assertFalse(
                set(self.groups[train_idx]) & set(self.groups[test_idx])
            )

    def test_n_eval_folds_caps_without_changing_the_folds(self):
        capped = self.folds(n_eval_folds=2)
        self.assertEqual(len(capped), 2)
        # the folds themselves must be identical to the first two of the full run
        for (_, _, capped_test, _), (_, _, full_test, _) in zip(capped, self.folds()):
            np.testing.assert_array_equal(capped_test, full_test)

    def test_test_size_drives_fold_count(self):
        self.assertEqual(len(self.folds(test_size=0.25)), 4)
        self.assertEqual(len(self.folds(test_size=0.5)), 2)


class TestAggregateFoldMetrics(unittest.TestCase):

    def setUp(self):
        from src.splits import aggregate_fold_metrics

        self.aggregate = aggregate_fold_metrics

    def test_mean_keeps_the_plain_metric_name(self):
        out = self.aggregate([{"val_f1_score": 1.0}, {"val_f1_score": 0.8}])
        self.assertAlmostEqual(out["val_f1_score"], 0.9)

    def test_spread_and_worst_case_are_reported(self):
        out = self.aggregate([{"val_f1_score": 1.0}, {"val_f1_score": 0.8}])
        self.assertAlmostEqual(out["val_f1_score_std"], 0.1)
        self.assertAlmostEqual(out["val_f1_score_min"], 0.8)

    def test_identical_folds_have_zero_spread(self):
        out = self.aggregate([{"val_f1_score": 1.0}] * 4)
        self.assertEqual(out["val_f1_score_std"], 0.0)
        self.assertEqual(out["val_f1_score_min"], 1.0)

    def test_empty_input_is_not_an_error(self):
        self.assertEqual(self.aggregate([]), {})


if __name__ == "__main__":
    unittest.main()
