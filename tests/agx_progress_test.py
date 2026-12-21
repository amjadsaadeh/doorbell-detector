"""Tests for ops/agx/progress.py — the computed run-progress summary.

The fixtures mirror the real pipeline log format emitted by
ops/agx/pipeline.sh (`=== <ts> START/END/STAGE` markers, `fold N epoch M`
lines, val_f1 / int8 gate result lines), including the two cases that
matter most: a variant whose int8 gate FAILED (the run continues by
design) and a run caught mid train_model with sequential folds (stft).
"""

import importlib.util
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

MODULE_PATH = Path(__file__).parent.parent / "ops" / "agx" / "progress.py"
spec = importlib.util.spec_from_file_location("agx_progress", MODULE_PATH)
progress = importlib.util.module_from_spec(spec)
sys.modules["agx_progress"] = progress
spec.loader.exec_module(progress)

NOW = datetime(2026, 12, 21, 20, 40, 0, tzinfo=timezone.utc)


def ts(hhmmss: str) -> str:
    """Log timestamps carry the AGX's +01:00 offset."""
    return f"2026-12-21T{hhmmss}+01:00"


def at(hhmmss: str) -> datetime:
    return datetime.fromisoformat(ts(hhmmss))


def cnn_log(start: str, stage: str, epoch_lines: list[tuple[int, int, float]],
            later_stages: list[tuple[str, str]] = ()) -> str:
    """A one-step log: START, STAGE train_model, epoch lines, optional
    later STAGE markers as (timestamp, name)."""
    out = [f"=== {start} START baseline", f"=== {stage} STAGE 'train_model':"]
    for fold, epoch, secs in epoch_lines:
        out.append(
            f"fold {fold} epoch {epoch}: {secs}s accuracy=0.9 loss=0.1"
            f" val_accuracy=0.9 val_loss=0.1"
        )
    for stage_ts, name in later_stages:
        out.append(f"=== {stage_ts} STAGE '{name}':")
    return "\n".join(out) + "\n"


# A run caught mid stft-cnn, mirroring the real 2026-12-21 run: baseline
# passed its int8 gate, mfcc-cnn failed it (rc=255) and the pipeline moved
# on, stft is in train_model with sequential folds.
MID_RUN_LOG = f"""\
=== {ts('19:44:00')} START refetch
=== {ts('19:44:06')} END refetch rc=0
=== {ts('19:44:06')} START baseline
=== {ts('19:44:10')} STAGE 'train_model':
fold 0 epoch 1: 10.3s accuracy=0.90 loss=0.20 val_accuracy=0.91 val_loss=0.19
fold 1 epoch 1: 10.4s accuracy=0.89 loss=0.21 val_accuracy=0.90 val_loss=0.20
fold 0 epoch 2: 10.3s accuracy=0.92 loss=0.18 val_accuracy=0.93 val_loss=0.17
fold 1 epoch 2: 10.5s accuracy=0.93 loss=0.17 val_accuracy=0.94 val_loss=0.16
val_f1 across 5 folds: 0.9746 +/- 0.0123 (worst 0.9544)
float F1      : 0.9616
int8  F1      : 0.9585  (drop +0.0030, limit 0.0100)
gate          : PASSED
=== {ts('20:05:34')} END baseline rc=0
=== {ts('20:05:35')} START commit
=== {ts('20:05:35')} END commit rc=0
=== {ts('20:05:35')} START lineage
=== {ts('20:05:43')} END lineage rc=0
=== {ts('20:05:43')} START label-issues
=== {ts('20:05:47')} END label-issues rc=0
=== {ts('20:05:47')} START mfcc-cnn
=== {ts('20:06:03')} STAGE 'extract_features':
=== {ts('20:10:04')} STAGE 'train_model':
fold 0 epoch 1: 5.1s accuracy=0.90 loss=0.20 val_accuracy=0.91 val_loss=0.19
fold 0 epoch 2: 5.0s accuracy=0.92 loss=0.18 val_accuracy=0.93 val_loss=0.17
val_f1 across 5 folds: 0.9719 +/- 0.0078 (worst 0.9636)
float F1      : 0.9490
int8  F1      : 0.9348  (drop +0.0142, limit 0.0100)
gate          : FAILED
ERROR: failed to reproduce 'evaluate_quantized': exited with 1
=== {ts('20:25:41')} END mfcc-cnn rc=255
=== {ts('20:25:41')} START stft-cnn
=== {ts('20:25:55')} STAGE 'extract_features':
=== {ts('20:27:23')} STAGE 'train_model':
fold 0 epoch 1: 10.5s accuracy=0.90 loss=0.20 val_accuracy=0.91 val_loss=0.19
fold 0 epoch 2: 10.6s accuracy=0.92 loss=0.18 val_accuracy=0.93 val_loss=0.17
fold 0 epoch 3: 10.5s accuracy=0.93 loss=0.17 val_accuracy=0.94 val_loss=0.16
"""


class ParseLogTest(unittest.TestCase):
    def test_empty_log_is_no_run(self):
        run = progress.parse_log("")
        self.assertEqual(run.state, "NO_RUN")
        self.assertEqual(run.steps, [])

    def test_mid_run_state_and_current_step(self):
        run = progress.parse_log(MID_RUN_LOG)
        self.assertEqual(run.state, "RUNNING")
        self.assertEqual(run.current.name, "stft-cnn")
        self.assertEqual(run.current.current_stage, "train_model")
        self.assertEqual(run.started, at("19:44:00"))

    def test_step_durations_and_rc(self):
        run = progress.parse_log(MID_RUN_LOG)
        self.assertEqual(run.step("refetch").duration, 6.0)
        self.assertEqual(run.step("baseline").rc, 0)
        self.assertEqual(run.step("mfcc-cnn").rc, 255)
        self.assertAlmostEqual(run.step("mfcc-cnn").duration, 20 * 60 - 6, delta=1)

    def test_scoreboard_attributes_results_to_the_right_step(self):
        run = progress.parse_log(MID_RUN_LOG)
        baseline, mfcc = run.step("baseline"), run.step("mfcc-cnn")
        self.assertEqual(baseline.gate, "PASSED")
        self.assertEqual(baseline.val_f1, (5, 0.9746, 0.0123, 0.9544))
        self.assertAlmostEqual(baseline.int8_drop, 0.0030)
        self.assertEqual(mfcc.gate, "FAILED")
        self.assertAlmostEqual(mfcc.int8_drop, 0.0142)
        self.assertAlmostEqual(mfcc.int8_limit, 0.0100)
        self.assertIsNone(run.step("stft-cnn").gate)

    def test_fold_epochs_tracked_per_fold(self):
        run = progress.parse_log(MID_RUN_LOG)
        self.assertEqual(run.step("baseline").latest_epochs(), {0: 2, 1: 2})
        self.assertEqual(run.step("stft-cnn").latest_epochs(), {0: 3})

    def test_second_run_in_one_log_keeps_only_the_latest(self):
        log = MID_RUN_LOG + f"=== {ts('21:00:00')} START refetch\n"
        run = progress.parse_log(log)
        self.assertEqual([s.name for s in run.steps], ["refetch"])
        self.assertEqual(run.started, at("21:00:00"))

    def test_aborted_run(self):
        log = (
            f"=== {ts('19:44:00')} START refetch\n"
            f"=== {ts('19:44:06')} END refetch rc=1\n"
            "=== ABORTED\n"
        )
        run = progress.parse_log(log)
        self.assertEqual(run.state, "ABORTED")
        self.assertIsNone(run.current)


class FoldEtaTest(unittest.TestCase):
    """The ETA uses measured throughput: epoch lines since the train_model
    stage marker over the wall time since that marker. No worker-count
    inference — parallel and sequential folds are both handled by the
    measurement itself."""

    def test_sequential_folds_measured_rate(self):
        # stft runs folds one at a time; 3 epochs in 157 s of wall time.
        run = progress.parse_log(cnn_log(
            ts("20:25:41"), ts("20:27:23"),
            [(0, 1, 10.5), (0, 2, 10.6), (0, 3, 10.5)],
        ))
        eta, n_lines, wall = progress.fold_eta(
            run.step("baseline"), at("20:30:00"), epochs=100, n_folds=5
        )
        self.assertEqual((n_lines, wall), (3, 157.0))
        # 5 folds x 100 epochs - 3 done = 497 epochs at 3/157 epochs per second
        self.assertAlmostEqual(eta, 497 * 157 / 3, places=6)

    def test_parallel_folds_need_no_worker_inference(self):
        # Two folds interleave: 4 epochs in 60 s wall — the measured rate
        # already reflects the concurrency, nothing is divided down.
        run = progress.parse_log(cnn_log(
            ts("19:44:06"), ts("19:44:10"),
            [(0, 1, 10.3), (1, 1, 10.4), (0, 2, 10.3), (1, 2, 10.5)],
        ))
        eta, n_lines, wall = progress.fold_eta(
            run.step("baseline"), at("19:45:10"), epochs=100, n_folds=5
        )
        self.assertEqual((n_lines, wall), (4, 60.0))
        self.assertAlmostEqual(eta, (500 - 4) * 60 / 4, places=6)

    def test_no_epoch_lines_means_no_eta(self):
        run = progress.parse_log(MID_RUN_LOG)
        self.assertIsNone(progress.fold_eta(run.step("refetch"), NOW, 100, 5))

    def test_stage_past_train_model_means_no_eta(self):
        run = progress.parse_log(cnn_log(
            ts("19:44:06"), ts("19:44:10"), [(0, 1, 10.0)],
            later_stages=[(ts("19:50:00"), "quantize_model")],
        ))
        self.assertIsNone(progress.fold_eta(run.step("baseline"), at("19:51:00"), 100, 5))

    def test_now_before_stage_marker_means_no_eta(self):
        run = progress.parse_log(cnn_log(
            ts("19:44:06"), ts("19:44:10"), [(0, 1, 10.0)],
        ))
        self.assertIsNone(progress.fold_eta(run.step("baseline"), at("19:44:09"), 100, 5))

    def test_early_stopping_makes_eta_an_upper_bound(self):
        # A fold that stopped at epoch 30 of 100 still has its remaining
        # 70 epochs budgeted — conservative by design.
        run = progress.parse_log(cnn_log(
            ts("19:44:06"), ts("19:44:10"), [(0, 30, 10.0)],
        ))
        eta, _n, wall = progress.fold_eta(run.step("baseline"), at("19:49:10"), 100, 5)
        self.assertEqual(wall, 300.0)
        self.assertAlmostEqual(eta, (500 - 30) * 300 / 1, places=6)


class FormatSummaryTest(unittest.TestCase):
    def setUp(self):
        self.run = progress.parse_log(MID_RUN_LOG)
        self.expected, self.cached = progress.load_expected(None)

    def summary(self, run=None, now=NOW):
        return progress.format_summary(
            run or self.run, now, epochs=100, n_folds=5,
            expected=self.expected, expected_cached=self.cached,
        )

    def test_no_run_message(self):
        out = progress.format_summary(
            progress.parse_log(""), NOW, 100, 5, self.expected, False
        )
        self.assertIn("no pipeline run", out)

    def test_mid_run_summary_shows_scoreboard_and_position(self):
        out = self.summary()
        self.assertIn("run RUNNING", out)
        self.assertIn("gate PASSED", out)
        self.assertIn("gate FAILED", out)
        self.assertIn("FAILED(255)", out)
        self.assertIn("fold 0 epoch 3/100", out)
        self.assertIn("folds 0:3", out)
        self.assertIn("stage train_model", out)
        self.assertIn("step ETA ~", out)
        self.assertIn("overall", out)
        self.assertIn("rough ETA ~", out)
        # pending variants are listed with their historical expectation
        self.assertIn("yamnet-xgb", out)
        self.assertIn("pending", out)

    def test_done_run_writes_no_eta_and_reports_complete(self):
        log = MID_RUN_LOG + (
            f"=== {ts('20:40:00')} END stft-cnn rc=0\n"
            f"=== {ts('20:41:00')} START yamnet-xgb\n"
            f"=== {ts('20:47:00')} END yamnet-xgb rc=0\n"
            f"=== {ts('20:47:30')} START push\n"
            f"=== {ts('20:48:00')} END push rc=0\n"
            "=== ALL_DONE\n"
        )
        out = self.summary(progress.parse_log(log))
        self.assertIn("run DONE", out)
        self.assertIn("run complete", out)
        self.assertNotIn("rough ETA", out)

    def test_aborted_run_summary(self):
        log = (
            f"=== {ts('19:44:00')} START refetch\n"
            f"=== {ts('19:44:06')} END refetch rc=1\n"
            "=== ABORTED\n"
        )
        out = self.summary(progress.parse_log(log))
        self.assertIn("run ABORTED", out)
        self.assertIn("aborted", out)
        self.assertIn("FAILED(1)", out)

    def test_champion_mode_uses_champion_step_order(self):
        log = (
            f"=== {ts('19:44:00')} START champion-check\n"
            f"=== {ts('19:44:05')} END champion-check rc=0\n"
            f"=== {ts('19:44:05')} START refetch\n"
        )
        run = progress.parse_log(log)
        self.assertEqual(progress.step_order(run), progress.CHAMPION_STEPS)
        out = self.summary(run)
        self.assertIn("champion-check", out)
        self.assertNotIn("mfcc-cnn", out)


class CacheTest(unittest.TestCase):
    def test_completed_run_caches_actual_durations(self):
        import tempfile

        log = (
            f"=== {ts('19:44:00')} START refetch\n"
            f"=== {ts('19:44:06')} END refetch rc=0\n"
            f"=== {ts('19:44:06')} START baseline\n"
            f"=== {ts('20:05:34')} END baseline rc=0\n"
            "=== ALL_DONE\n"
        )
        run = progress.parse_log(log)
        with tempfile.TemporaryDirectory() as tmp:
            cache = str(Path(tmp) / "cache.json")
            progress.write_cache(cache, run)
            expected, cached = progress.load_expected(cache)
            self.assertTrue(cached)
            self.assertEqual(expected["refetch"], 6.0)
            # 19:44:06 -> 20:05:34 is 21 min 28 s
            self.assertEqual(expected["baseline"], 21 * 60 + 28)
            # steps without a cached actual keep the historical default
            self.assertEqual(expected["stft-cnn"], 159 * 60)

    def test_missing_cache_falls_back_to_historical(self):
        expected, cached = progress.load_expected("/nonexistent/cache.json")
        self.assertFalse(cached)
        self.assertEqual(expected["baseline"], 64 * 60)


class ParamsTest(unittest.TestCase):
    def test_load_params_reads_epochs_and_fold_count(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "params.yaml"
            p.write_text(
                "training:\n  test_size: 0.25\n  n_eval_folds: null\n"
                "model:\n  cnn:\n    epochs: 42\n"
            )
            self.assertEqual(progress.load_params(str(p)), (42, 4))

    def test_load_params_defaults_on_garbage(self):
        self.assertEqual(progress.load_params("/nonexistent/params.yaml"), (100, 5))


class FmtDurTest(unittest.TestCase):
    def test_durations(self):
        self.assertEqual(progress.fmt_dur(6), "6s")
        self.assertEqual(progress.fmt_dur(90), "2m")  # rounds
        self.assertEqual(progress.fmt_dur(64 * 60), "1h04m")
        self.assertEqual(progress.fmt_dur(159 * 60), "2h39m")


if __name__ == "__main__":
    unittest.main()
