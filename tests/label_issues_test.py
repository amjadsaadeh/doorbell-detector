"""Tests for cleanlab label-issue detection on the OOF table (src/label_issues.py).

Pinned down: an obviously mislabeled chunk is flagged and ranked worst, flags
on augmented mixes are charged to the doorbell recording and its source span
(not the synthetic file), and the time spans handed to a reviewer are merged
so overlapping windows read as one region of the file.
"""

import os
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from src.label_issues import detect, label_studio_link, merge_spans, recording_issues


def scored_frame(n=200, seed=0) -> pd.DataFrame:
    """Confident, correct scores everywhere except row 0: labeled background, scored 0.99."""
    rng = np.random.default_rng(seed)
    y = np.array([i % 2 for i in range(n)])
    score = np.where(y == 1, rng.uniform(0.85, 1.0, n), rng.uniform(0.0, 0.15, n))
    score[0] = 0.99  # y[0] == 0
    return pd.DataFrame(
        {
            "row_index": range(n),
            "y_true": y,
            "y_score": score,
            "kind": ["real"] * n,
            "label": np.where(y == 1, "front_doorbell", "background"),
            "source_recording": [f"rec_{i // 10}.wav" for i in range(n)],
            "chunk_start": [(i % 10) * 250 for i in range(n)],
            "chunk_end": [(i % 10) * 250 + 2000 for i in range(n)],
            "signal_start_ms": np.nan,
            "file_id": [str(100 + i // 10) for i in range(n)],
        }
    )


class DetectTest(unittest.TestCase):
    def test_obvious_mislabel_is_flagged_and_ranked_worst(self):
        result = detect(scored_frame())
        self.assertEqual(result.iloc[0]["row_index"], 0)
        self.assertTrue(result.iloc[0]["is_label_issue"])
        self.assertEqual(result.iloc[0]["suggested_class"], "bell")
        self.assertEqual(result.iloc[0]["given_class"], "background")
        self.assertEqual(int(result["is_label_issue"].sum()), 1)
        self.assertIn("un-annotated bell", result.iloc[0]["action"])

    def test_every_chunk_keeps_a_row(self):
        self.assertEqual(len(detect(scored_frame())), 200)


class RollupTest(unittest.TestCase):
    def test_spans_merge_overlapping_windows(self):
        self.assertEqual(merge_spans([0, 250, 5000], [2000, 2250, 7000]), "0.0-2.2s, 5.0-7.0s")

    def test_mix_flags_go_to_the_doorbell_recording_and_its_span(self):
        flagged = pd.DataFrame(
            {
                "source_recording": ["bell.wav", "bell.wav", "bg.wav"],
                "kind": ["augmented", "augmented", "real"],
                "label": ["front_doorbell", "front_doorbell", "background"],
                "chunk_start": [0, 0, 4000],
                "chunk_end": [2000, 2000, 6000],
                "signal_start_ms": [1000.0, 1250.0, np.nan],
                "label_quality": [0.1, 0.2, 0.05],
                "file_id": ["aug_1", "aug_2", "42"],
            }
        )
        out = recording_issues(flagged).set_index("recording")
        self.assertEqual(out.loc["bell.wav", "flagged_mixes"], 2)
        self.assertEqual(out.loc["bell.wav", "flagged_own_chunks"], 0)
        self.assertEqual(out.loc["bell.wav", "doorbell_spans_behind_flagged_mixes"], "1.0-3.2s")
        self.assertEqual(out.loc["bg.wav", "own_spans_to_check"], "4.0-6.0s")
        self.assertNotIn("aug_1", "".join(out["label_studio"]))

    def test_label_studio_link_only_for_real_tasks(self):
        with mock.patch.dict(os.environ, {"LABEL_STUDIO_URL": "http://ls:8080/"}):
            self.assertEqual(label_studio_link("42"), "http://ls:8080/projects/1/data?task=42")
            self.assertEqual(label_studio_link("aug_snr0_1_0"), "")
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(label_studio_link("42"), "")


if __name__ == "__main__":
    unittest.main()
