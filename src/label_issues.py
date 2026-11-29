"""Find likely label errors with cleanlab's confident learning, on the OOF table.

Confident learning needs *out-of-sample* predicted probabilities: a chunk
scored by a model that never trained on it. data/predictions/oof_predictions.csv
is exactly that (every score comes from the CV fold that held the chunk's
recording out), so no extra training is needed. cleanlab estimates per-class
confidence thresholds from those scores and flags chunks whose given label
disagrees with what the model confidently believes.

A flag is a *candidate*, not a verdict: it says "listen to this", and the
meaning depends on what the chunk is:

  real chunk, labeled background, model says bell
      -> possibly an un-annotated doorbell ring in that span
  real chunk, labeled bell, model says background
      -> span boundaries too wide, or not actually a bell
  noise-pool clip (ESC-50 / DEMAND) flagged
      -> bell-like external sound; consider excluding it from the pool
  augmented mix flagged
      -> the label is right by construction; the mix is unrecognisable
         (very low SNR) or its doorbell source span is weak. Check the
         signal span, not the mix.

Not a DVC stage, like lineage.py: writes into data/lineage_report/.

  uv run python src/label_issues.py              # CSVs + label_issues.html
  uv run python src/label_issues.py --top 50     # longer tables in the HTML

See docs/label-issues.md for the review workflow.
"""

import argparse
import html
import os

import numpy as np
import pandas as pd
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores

from lineage import CSS, html_table, load_scored
from lineage_paths import LINEAGE_REPORT_DIR
from oof import CLASS_NAMES

# The Label Studio project fetch_data.sh exports from.
LABEL_STUDIO_PROJECT = 1

ACTIONS = {
    ("real", 0): "listen for an un-annotated bell in this window",
    ("real", 1): "check the bell span's boundaries, or whether it is a bell at all",
    ("noise_pool", 0): "bell-like external clip; consider dropping it from the pool",
    ("noise_pool", 1): "check the clip",
    ("augmented", 1): "label correct by construction; check the doorbell source span",
    ("augmented", 0): "check the mix",
}


def pred_probs(scored: pd.DataFrame) -> np.ndarray:
    """(n, 2) class probabilities from the bell score, columns in CLASS_NAMES order."""
    score = scored["y_score"].to_numpy(dtype=float).clip(0.0, 1.0)
    return np.column_stack([1.0 - score, score])


def detect(scored: pd.DataFrame) -> pd.DataFrame:
    """Every held-out chunk with cleanlab's verdict, worst label quality first.

    Fit on *all* chunks, augmented included, because the per-class thresholds
    are estimated from the whole score distribution; the kinds are separated
    only when reporting.
    """
    labels = scored["y_true"].to_numpy(dtype=int)
    probs = pred_probs(scored)
    issues = find_label_issues(labels, probs, filter_by="prune_by_noise_rate")
    quality = get_label_quality_scores(labels, probs, method="self_confidence")
    out = scored.copy()
    out["is_label_issue"] = issues
    out["label_quality"] = quality
    out["given_class"] = [CLASS_NAMES[i] for i in labels]
    out["suggested_class"] = [CLASS_NAMES[i] for i in probs.argmax(axis=1)]
    out["action"] = [ACTIONS.get((k, y), "") for k, y in zip(out["kind"], labels)]
    return out.sort_values("label_quality", ignore_index=True)


def label_studio_link(file_id) -> str:
    """Deep link to the task, when LABEL_STUDIO_URL is set and the id is a real task."""
    base = os.environ.get("LABEL_STUDIO_URL", "").rstrip("/")
    if not base or not str(file_id).isdigit():
        return ""
    return f"{base}/projects/{LABEL_STUDIO_PROJECT}/data?task={file_id}"


def merge_spans(starts_ms, ends_ms) -> str:
    """Overlapping flagged windows -> "12.0-16.5s, 30.0-32.0s", for jumping to in an editor."""
    spans = []
    for s, e in sorted(zip(starts_ms, ends_ms)):
        if spans and s <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], e)
        else:
            spans.append([s, e])
    return ", ".join(f"{s / 1000:.1f}-{e / 1000:.1f}s" for s, e in spans)


def recording_issues(flagged: pd.DataFrame) -> pd.DataFrame:
    """Flags rolled up to the recording you would open in Label Studio.

    Real and noise-pool flags are charged to their own file, with the time
    spans to listen to. Augmented flags are charged to the doorbell recording
    they were mixed from, with the doorbell *source* spans (signal_start_ms),
    since that is the audio that can actually be wrong.
    """
    rows = []
    for recording, g in flagged.groupby("source_recording"):
        own = g[g["kind"] != "augmented"]
        mixes = g[g["kind"] == "augmented"]
        signal_starts = mixes["signal_start_ms"].dropna()
        rows.append(
            {
                "recording": recording,
                "flagged_own_chunks": len(own),
                "flagged_mixes": len(mixes),
                "own_given_labels": ", ".join(sorted(own["label"].unique())),
                "own_spans_to_check": merge_spans(own["chunk_start"], own["chunk_end"]),
                "doorbell_spans_behind_flagged_mixes": merge_spans(signal_starts, signal_starts + 2000),
                "min_label_quality": g["label_quality"].min(),
                "label_studio": label_studio_link(own["file_id"].iloc[0]) if len(own) else "",
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["total_flags"] = out["flagged_own_chunks"] + out["flagged_mixes"]
    return out.sort_values(["flagged_own_chunks", "total_flags"], ascending=False, ignore_index=True)


def build_html(result: pd.DataFrame, by_recording: pd.DataFrame, top: int) -> str:
    flagged = result[result["is_label_issue"]]
    counts = flagged.groupby(["kind", "given_class"]).size()
    summary = ", ".join(f"{k}/{c}: {n}" for (k, c), n in counts.items()) or "none"
    chunk_cols = [
        "row_index", "kind", "given_class", "suggested_class", "label_quality", "y_score",
        "source_recording", "chunk_start", "chunk_end", "snr_db", "noise_file", "action",
    ]
    real = flagged[flagged["kind"] != "augmented"]
    mixes = flagged[flagged["kind"] == "augmented"]
    sections = [
        f"<h1>Label issue candidates (cleanlab)</h1><p class='note'>{len(flagged)} of {len(result)} "
        f"held-out chunks flagged ({summary}). Lower <code>label_quality</code> = more suspicious. "
        "Flags are candidates to listen to, not verdicts; see <code>docs/label-issues.md</code>.</p>",
        "<h2>Recordings to review</h2><p class='note'>Sorted by flags on the recording's own chunks. "
        "Spans are seconds into the file.</p>" + _with_links(by_recording.head(top)),
        "<h2>Flagged real and noise-pool chunks</h2>" + html_table(real.head(top)[[c for c in chunk_cols if c in real]]),
        "<h2>Flagged augmented mixes</h2><p class='note'>Labels here are right by construction. Many flags "
        "at high SNR on one doorbell file point at that file's span; flags only at -15/-10 dB are just hard mixes.</p>"
        + html_table(mixes.head(top)[[c for c in chunk_cols if c in mixes]]),
    ]
    return f"<!doctype html><meta charset=utf-8><title>Label issues</title><style>{CSS}</style>" + "".join(sections)


def _with_links(frame: pd.DataFrame) -> str:
    """html_table, but with the Label Studio column as a clickable link."""
    if frame.empty or "label_studio" not in frame:
        return html_table(frame)
    shown = frame.drop(columns=["label_studio"])
    table = html_table(shown)
    links = [
        f'<a href="{html.escape(u)}">open</a>' if u else "" for u in frame["label_studio"]
    ]
    rows = table.split("</tr>")
    # rows[0] is the header; each data row gets a trailing link cell
    out = [rows[0] + "<th>label studio</th>"]
    for row, link in zip(rows[1:], links):
        out.append(row + f"<td>{link}</td>")
    return "</tr>".join(out + rows[1 + len(links):])


def main(top: int) -> None:
    result = detect(load_scored())
    flagged = result[result["is_label_issue"]]
    by_recording = recording_issues(flagged)
    LINEAGE_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(LINEAGE_REPORT_DIR / "label_quality.csv", index=False)
    flagged.to_csv(LINEAGE_REPORT_DIR / "label_issues.csv", index=False)
    by_recording.to_csv(LINEAGE_REPORT_DIR / "label_issue_recordings.csv", index=False)
    page = LINEAGE_REPORT_DIR / "label_issues.html"
    page.write_text(build_html(result, by_recording, top))
    kinds = flagged["kind"].value_counts().to_dict()
    print(f"{len(flagged)} label issue candidates of {len(result)} chunks {kinds}")
    print(f"{(by_recording['flagged_own_chunks'] > 0).sum() if len(by_recording) else 0} recordings with flagged own chunks")
    print(f"wrote {page}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--top", type=int, default=30, help="rows per HTML table")
    main(parser.parse_args().top)
