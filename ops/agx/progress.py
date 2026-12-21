#!/usr/bin/env python3
"""Computed progress summary for a doorbell-pipeline run on the AGX.

Reads the pipeline log (stdin, or a file argument) and prints what
`agx.sh status` cannot show at a glance: the current step and stage,
per-step durations, the per-variant scoreboard (val_f1, int8 gate) and
the fold/epoch position with a rough ETA.

`ops/agx/agx.sh progress` pipes the remote log into this script, so it
always runs from the local checkout — no deploy needed, read-only with
respect to the AGX. The one side effect: when the log shows a finished
run (`=== ALL_DONE`), the actual step durations are written to the cache
file (default `.agx-progress-cache.json`, gitignored) and used as the
expected durations for the next run's ETA. Pass `--cache ''` to disable.

ETAs are rough by construction: the fold ETA budgets every fold the full
epoch count (early stopping can end a fold sooner, so it is an upper
bound), and the overall ETA weights steps by historical durations from
docs/agx-training-speed.md until a completed run caches real ones.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

# Step order per mode, as ops/agx/pipeline.sh runs them. `commit` only
# appears when there is something to commit; absent steps before the
# current one are reported as skipped.
FULL_STEPS = [
    "refetch", "baseline", "commit", "lineage", "label-issues",
    "mfcc-cnn", "stft-cnn", "yamnet-xgb", "push",
]
CHAMPION_STEPS = [
    "champion-check", "refetch", "baseline", "commit",
    "lineage", "label-issues", "push",
]

# Rough per-step minutes from docs/agx-training-speed.md (2026-12-04 run,
# 14106 chunks, ~5 h total). Used until a completed run caches real ones.
HISTORICAL_MINUTES = {
    "champion-check": 1, "refetch": 1, "baseline": 64, "commit": 1,
    "lineage": 1, "label-issues": 1, "mfcc-cnn": 43, "stft-cnn": 159,
    "yamnet-xgb": 6, "push": 5,
}

RE_MARKER = re.compile(r"^=== (\S+) (START|END|STAGE) (.*)$")
RE_END = re.compile(r"^(\S+) rc=(\d+)$")
RE_STAGE = re.compile(r"^'([^']+)':$")
RE_FOLD = re.compile(r"^fold (\d+) epoch (\d+): ([\d.]+)s ")
RE_VAL_F1 = re.compile(
    r"^val_f1 across (\d+) folds: ([\d.]+) \+/- ([\d.]+) \(worst ([\d.]+)\)"
)
RE_FLOAT_F1 = re.compile(r"^float F1\s+:\s+([\d.]+)")
RE_INT8_F1 = re.compile(
    r"^int8\s+F1\s+:\s+([\d.]+)\s+\(drop \+([\d.]+), limit ([\d.]+)\)"
)
RE_GATE = re.compile(r"^gate\s+:\s+(PASSED|FAILED)")


@dataclass
class Step:
    name: str
    start: datetime
    end: datetime | None = None
    rc: int | None = None
    # (line_no, timestamp, stage name)
    stages: list[tuple[int, datetime, str]] = field(default_factory=list)
    val_f1: tuple[int, float, float, float] | None = None  # folds, mean, std, worst
    float_f1: float | None = None
    int8_f1: float | None = None
    int8_drop: float | None = None
    int8_limit: float | None = None
    gate: str | None = None
    # (line_no, fold, epoch, seconds) per epoch line, in log order
    epoch_log: list[tuple[int, int, int, float]] = field(default_factory=list)

    @property
    def duration(self) -> float | None:
        if self.end is None:
            return None
        return (self.end - self.start).total_seconds()

    @property
    def current_stage(self) -> str | None:
        return self.stages[-1][2] if self.stages else None

    def latest_epochs(self, lines: list[tuple[int, int, int, float]] | None = None
                      ) -> dict[int, int]:
        latest: dict[int, int] = {}
        for _ln, fold, epoch, _sec in (lines if lines is not None else self.epoch_log):
            latest[fold] = max(epoch, latest.get(fold, 0))
        return latest


@dataclass
class Run:
    steps: list[Step] = field(default_factory=list)
    state: str = "NO_RUN"  # NO_RUN | RUNNING | DONE | ABORTED
    started: datetime | None = None
    line_count: int = 0

    def step(self, name: str) -> Step | None:
        for s in self.steps:
            if s.name == name:
                return s
        return None

    @property
    def current(self) -> Step | None:
        for s in reversed(self.steps):
            if s.end is None:
                return s
        return None

    @property
    def finished_at(self) -> datetime | None:
        ends = [s.end for s in self.steps if s.end is not None]
        return max(ends) if ends else None


def parse_log(text: str) -> Run:
    """Parse the pipeline log into a Run. Only the latest run is kept:
    a START for a step that already completed means the log holds a
    second run (the log is normally truncated per run, but be safe)."""
    run = Run()
    open_step: Step | None = None
    total_lines = 0
    for lineno, line in enumerate(text.splitlines(), 1):
        total_lines = lineno
        if line == "=== ALL_DONE":
            run.state = "DONE"
            open_step = None
            continue
        if line == "=== ABORTED":
            run.state = "ABORTED"
            open_step = None
            continue
        m = RE_MARKER.match(line)
        if m:
            ts = datetime.fromisoformat(m.group(1))
            kind, rest = m.group(2), m.group(3)
            if kind == "START":
                name = rest.strip()
                existing = run.step(name)
                if existing is not None and existing.end is not None:
                    run = Run()
                step = Step(name=name, start=ts)
                run.steps.append(step)
                if run.started is None:
                    run.started = ts
                run.state = "RUNNING"
                open_step = step
            elif kind == "END":
                em = RE_END.match(rest)
                if em and open_step is not None:
                    open_step.end = ts
                    open_step.rc = int(em.group(2))
                    open_step = None
            else:  # STAGE
                sm = RE_STAGE.match(rest)
                if sm and open_step is not None:
                    open_step.stages.append((lineno, ts, sm.group(1)))
            continue
        if open_step is None:
            continue
        fm = RE_FOLD.match(line)
        if fm:
            open_step.epoch_log.append(
                (lineno, int(fm.group(1)), int(fm.group(2)), float(fm.group(3)))
            )
            continue
        vm = RE_VAL_F1.match(line)
        if vm:
            open_step.val_f1 = (
                int(vm.group(1)), float(vm.group(2)),
                float(vm.group(3)), float(vm.group(4)),
            )
            continue
        fm2 = RE_FLOAT_F1.match(line)
        if fm2:
            open_step.float_f1 = float(fm2.group(1))
            continue
        im = RE_INT8_F1.match(line)
        if im:
            open_step.int8_f1 = float(im.group(1))
            open_step.int8_drop = float(im.group(2))
            open_step.int8_limit = float(im.group(3))
            continue
        gm = RE_GATE.match(line)
        if gm:
            open_step.gate = gm.group(1)
    run.line_count = total_lines
    return run


def fmt_dur(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes = seconds / 60
    if minutes < 60:
        return f"{minutes:.0f}m"
    return f"{int(minutes // 60)}h{int(minutes % 60):02d}m"


def load_params(path: str | None) -> tuple[int, int]:
    """(epochs, n_folds) from params.yaml; conservative defaults on any
    failure — the ETA is labelled rough anyway."""
    epochs, n_folds = 100, 5
    if not path:
        return epochs, n_folds
    try:
        import yaml

        params = yaml.safe_load(Path(path).read_text())
        epochs = int(params["model"]["cnn"]["epochs"])
        n_eval = params["training"].get("n_eval_folds")
        n_folds = int(n_eval) if n_eval else round(1 / float(params["training"]["test_size"]))
    except Exception:
        pass
    return epochs, n_folds


def load_expected(cache_path: str | None) -> tuple[dict[str, float], bool]:
    """Expected per-step seconds, and whether they came from the cache."""
    expected = {k: v * 60.0 for k, v in HISTORICAL_MINUTES.items()}
    cached = False
    if cache_path:
        try:
            data = json.loads(Path(cache_path).read_text())
            expected.update({k: float(v) for k, v in data.get("steps", {}).items()})
            cached = bool(data.get("steps"))
        except (OSError, ValueError, TypeError):
            pass
    return expected, cached


def write_cache(cache_path: str, run: Run) -> None:
    steps = {
        s.name: s.duration for s in run.steps if s.duration is not None
    }
    Path(cache_path).write_text(json.dumps({"steps": steps}, indent=2) + "\n")


def step_order(run: Run) -> list[str]:
    order = CHAMPION_STEPS if run.step("champion-check") else FULL_STEPS
    extras = [s.name for s in run.steps if s.name not in order]
    return order + extras


def fold_eta(step: Step, now: datetime, epochs: int, n_folds: int
             ) -> tuple[float, int, float] | None:
    """(eta_seconds, epoch_lines, wall_seconds) for a step mid train_model.

    The rate is measured, not modelled: epoch lines since the train_model
    stage marker over the wall time since that marker. Parallel CV folds
    (baseline/mfcc) and sequential folds (stft) are both handled without
    inferring worker counts — an earlier version inferred parallelism from
    fold interleaving and misread fold transitions as concurrent folds.
    Remaining work budgets every fold the full epoch count, so early
    stopping makes the ETA an upper bound.
    """
    if not step.epoch_log or not step.stages:
        return None
    stage_line, stage_ts, stage_name = step.stages[-1]
    if stage_name != "train_model":
        return None
    recent = [e for e in step.epoch_log if e[0] > stage_line]
    if not recent:
        return None
    wall = (now - stage_ts).total_seconds()
    if wall <= 0:
        return None
    done = sum(step.latest_epochs(recent).values())
    remaining = max(0, n_folds * epochs - done)
    rate = len(recent) / wall  # epochs per second, measured
    return remaining / rate, len(recent), wall


def format_summary(
    run: Run,
    now: datetime,
    epochs: int,
    n_folds: int,
    expected: dict[str, float],
    expected_cached: bool,
) -> str:
    if run.state == "NO_RUN":
        return "no pipeline run found in the log"

    order = step_order(run)
    if run.steps:
        last = run.steps[-1]
        last_idx = order.index(last.name) if last.name in order else len(order) - 1
        # Absent steps before this position never ran (skipped); after it
        # they are still pending (or never ran, if the run ended).
        current_idx = last_idx if last.end is None else last_idx + 1
    else:
        current_idx = len(order)

    lines = []
    if run.started is not None:
        end = now if run.state == "RUNNING" else (run.finished_at or now)
        elapsed = (end - run.started).total_seconds()
        lines.append(
            f"run {run.state} · started {run.started:%Y-%m-%d %H:%M:%S %Z}"
            f" · elapsed {fmt_dur(elapsed)} · {run.line_count} log lines"
        )
    else:
        lines.append(f"run {run.state}")

    lines.append(f"{'step':<13} {'dur':>6}  {'status':<8} detail")

    done_weight = 0.0
    remaining = 0.0
    total_weight = sum(expected.get(name, 60.0) for name in order)

    for idx, name in enumerate(order):
        step = run.step(name)
        exp = expected.get(name, 60.0)
        if step is not None and step.end is not None:
            dur = fmt_dur(step.duration)
            status = "ok" if step.rc == 0 else f"FAILED({step.rc})"
            done_weight += exp
            detail_parts = []
            if step.val_f1:
                folds, mean, std, _worst = step.val_f1
                detail_parts.append(f"val_f1 {mean:.4f}+/-{std:.4f} ({folds} folds)")
            if step.int8_drop is not None:
                detail_parts.append(
                    f"int8 drop +{step.int8_drop:.4f}/{step.int8_limit:.4f}"
                )
            if step.gate:
                detail_parts.append(f"gate {step.gate}")
            detail = " · ".join(detail_parts)
        elif step is not None:  # open step
            dur = fmt_dur((now - step.start).total_seconds())
            status = "RUNNING"
            exp = max(exp, 1.0)
            frac = min(1.0, (now - step.start).total_seconds() / exp)
            done_weight += exp * frac
            remaining += exp * (1.0 - frac)
            stage = step.current_stage or "starting"
            detail = f"stage {stage}"
            eta = fold_eta(step, now, epochs, n_folds)
            if eta is not None:
                eta_sec, _n, _wall = eta
                _ln, fold, epoch, sec = step.epoch_log[-1]
                fold_map = " ".join(
                    f"{f}:{e}" for f, e in sorted(step.latest_epochs().items())
                )
                detail += f" · fold {fold} epoch {epoch}/{epochs} · {sec:.1f}s/epoch"
                detail += f" · folds {fold_map}"
                detail += f" · step ETA ~{fmt_dur(eta_sec)}*"
        elif idx < current_idx:
            dur, status, detail = "-", "skipped", ""
            done_weight += exp  # absent before the current step: ran instantly or not at all
        else:
            status = "pending" if run.state == "RUNNING" else "not run"
            dur, detail = "-", f"(~{fmt_dur(exp)} expected)"
            remaining += exp
        lines.append(f"{name:<13} {dur:>6}  {status:<8} {detail}".rstrip())

    pct = 100 * done_weight / total_weight if total_weight else 0.0
    if run.state == "RUNNING":
        source = "cached durations" if expected_cached else "historical durations"
        lines.append(
            f"overall {pct:.0f}% · rough ETA ~{fmt_dur(remaining)}"
            f" ({source}); * upper bound — early stopping can end folds sooner"
        )
    elif run.state == "DONE":
        lines.append(f"run complete · overall {pct:.0f}%")
    else:
        lines.append("run aborted — see the log tail for the failure")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log", nargs="?", help="log file; default: read stdin")
    ap.add_argument("--params", default="params.yaml", help="params.yaml for epochs/fold count")
    ap.add_argument("--cache", default=".agx-progress-cache.json",
                    help="duration cache file; '' disables read and write")
    ap.add_argument("--now", help="ISO timestamp to use as 'now' (testing)")
    args = ap.parse_args(argv)

    text = Path(args.log).read_text() if args.log else sys.stdin.read()
    run = parse_log(text)
    epochs, n_folds = load_params(args.params)
    expected, cached = load_expected(args.cache or None)
    now = (
        datetime.fromisoformat(args.now)
        if args.now
        else datetime.now(timezone.utc)
    )
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    print(format_summary(run, now, epochs, n_folds, expected, cached))

    if run.state == "DONE" and args.cache:
        write_cache(args.cache, run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
