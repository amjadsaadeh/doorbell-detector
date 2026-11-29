# Finding label errors with cleanlab

`src/label_issues.py` runs cleanlab's *confident learning* over the
out-of-fold predictions and lists chunks whose label probably disagrees with
the audio. It needs no extra training: every score in
`data/predictions/oof_predictions.csv` already comes from a CV fold model that
never saw that chunk's recording, which is the input confident learning
requires.

## Run it

```bash
set -a; source .env; set +a        # only for the Label Studio links (LABEL_STUDIO_URL)
uv run dvc pull                    # if the OOF table / lineage are not local yet
uv run python src/label_issues.py  # --top 50 for longer tables
xdg-open data/lineage_report/label_issues.html
```

Run it after a `dvc repro` that retrained the model; it always reflects the
OOF table on disk. Coverage is complete only when `training.n_eval_folds` is
`null` (all folds). With `1`, only a fifth of the chunks are scored.

Outputs, all in `data/lineage_report/` (git-ignored, safe to delete):

| File | What it holds |
|---|---|
| `label_issues.html` | The review page: recordings to review, then flagged chunks |
| `label_issue_recordings.csv` | One row per recording with flags, the time spans to listen to, and a Label Studio link |
| `label_issues.csv` | Flagged chunks only, with full lineage (`row_index`, offsets, SNR, noise file) |
| `label_quality.csv` | Every chunk with its `label_quality` score (0 = most suspicious) |

## Read it

A flag is a **candidate to listen to**, not a verdict. What it means depends
on the chunk:

| Chunk | Given → suggested | Most likely meaning | What to do |
|---|---|---|---|
| Real | background → bell | An un-annotated ring in that span, or a bell-like sound | Listen to `own_spans_to_check`; add a bell span if you hear one |
| Real | bell → background | Span drawn too wide, a weak or different bell, or not a bell | Tighten the span or relabel |
| Noise pool (ESC-50 / DEMAND) | background → bell | A bell-like external clip | Add it to the pool's exclusion list or leave it as a hard negative |
| Augmented mix | bell → background | The label is right *by construction*. The mix is unrecognisable or the source doorbell span is weak | Check `doorbell_spans_behind_flagged_mixes` in the source recording |

For augmented mixes, look at *where* the flags sit:

- Flags only at -15 / -10 dB SNR: these are just hard mixes. Leave them alone.
- Many flags on one doorbell recording, including at 0 dB and above: the
  source span is the problem (silence or a partial ring inside the span, or a
  quiet bell). That is a real label fix in the source recording.

`label_quality` ranks within one run. Don't compare values across runs.

## Fix it

1. In `label_issues.html`, start with **Recordings to review**. Each row is a
   file, with the seconds to listen to and an *open* link to the Label Studio task
   (shown only for real recordings when `LABEL_STUDIO_URL` is set).
2. Fix the annotation in Label Studio (project 1). Leave anything you are unsure
   of: a false fix teaches the model the wrong thing more efficiently than the
   original mistake.
3. To trace a single chunk, use `uv run python src/lineage.py trace <row_index>`.
   For a mix it prints the doorbell file and offset, and the noise file and offset.
4. Re-fetch labels and retrain:

   ```bash
   uv run dvc repro -f fetch_labeled_data && uv run dvc repro
   uv run python src/label_issues.py
   ```

   The recordings you fixed should drop off the list. If new ones appear in
   their place, that is normal: the thresholds are re-estimated every run.

## How it works (one paragraph)

The bell score `s` becomes class probabilities `[1-s, s]`.
`cleanlab.filter.find_label_issues(..., filter_by="prune_by_noise_rate")`
estimates per-class confidence thresholds and the joint distribution of given
versus true labels, then flags the chunks most likely to be in an off-diagonal
cell. `label_quality` is cleanlab's self-confidence score: the predicted
probability of the *given* label. All chunks, augmented ones included, are
used for the fit, because the thresholds come from the whole score
distribution. The kinds are separated only for reporting. Flags are rolled up
to the recording through `src/lineage.py`, so a mix is charged to the doorbell
file it came from, never to its `aug_*.wav`.
