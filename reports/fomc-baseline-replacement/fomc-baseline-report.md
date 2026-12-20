# FOMC statement baseline: reconstructed text with saved outcomes

## Result and scope

On the 166 common out-of-sample events, the 95% paired block-bootstrap intervals for the signed-path R² gain all include zero, both for the original specification and for the mechanical-controls sensitivity. This run uses replacement statement text because the original raw and cleaned text snapshots are unavailable. It is not a byte-identical reproduction: 56 dates have different character totals in the cleaning audit. The saved original phrase measures, controls and surprise factors remain unchanged. The text used in TF-IDF and in the new sensitivity is reconstructed from pinned public sources; consequently the saved original phrase values need not describe the reconstructed text exactly.

## Sample and exclusions

The saved merged snapshot contains 227 post-2000 statements, from 2000-02-02 through 2026-10-28. Of these, 13 unscheduled statements are excluded from the scheduled-meeting sample: 12 have a matched surprise and one, 2019-10-11, has no surprise on its release date. The remaining 214 scheduled matched events enter the harness. The first 48 have fewer than 48 available earlier labels and are warm-up observations rather than predictions. There are no further exclusions from the common sample. The 166 prediction dates run from 2006-01-31 through 2026-10-28. The historical phrase sequence includes 247 statements, including 20 before 2000. The [staging manifest](staging_manifest.json) records the excluded dates, reasons, sources, hashes and cleaning-audit discrepancies; [dropped events](dropped_events.csv) lists the warm-up events. The saved [merge audit](../../fomc_phrases/outputs/merge_report.md) separately identifies four GSS events without a matched statement on the event date: 2019-10-04, 2020-03-19, 2020-03-31 and 2020-08-27; these are not included in the 227 statement rows. Other upstream USMPD event exclusions cannot be fully audited without the missing original workbook and factor input snapshot.

## Evaluation

The primary outcome is the signed GSS `path` surprise; `abs_path` is secondary. For each outcome, decision-only ridge is compared with the same decision controls plus one text representation. TF-IDF fits a vocabulary and SVD in each outer expanding window. Revival uses three saved trailing-mean-centered revival shares; novelty uses the saved centered new-phrase share and TF-IDF dissimilarity to the previous scheduled statement. All models and outcomes use the same prediction events. The 48-meeting warm-up, three-fold time-series penalty selection, ridge grid, one-day label lag and other settings are those in `config_fomc.yaml`.

The original signed specification controls for the mechanical policy-rate change and hand-coded stance-change category. Its absolute-path specification controls for the absolute rate change and the hand-coded guidance-change indicator. The separate sensitivity removes the hand-coded guidance controls and uses the signed or absolute mechanical rate change alone, taken from the saved controls rather than recomputed from replacement text; it recalculates novelty and revival using each current statement and earlier scheduled text, freezing each statement's lemmas when it is processed. It uses the same fixed cleaning and rule-based tokenization choices, which were developed with the complete sample in view. The sensitivity changes both controls and phrase construction, so differences from the original design do not isolate either change.

R² is 1 minus the forecast squared error divided by the squared error of the expanding historical-mean forecast. ΔR² is the text-augmented model's R² minus its paired decision-only R², using the same events and historical-mean denominator. The 95% intervals use 5,000 circular moving-block bootstrap resamples of the fixed paired prediction errors, with block length eight meetings and seed zero. The bootstrap does not refit the models. The prediction CSV also includes the historical-mean forecast, target, training count, fit time and fitted model metadata for every event and model.

## Signed path, primary outcome

| Design | Text measure | Decision-only R² | Decision + text R² | Paired ΔR² | 95% block-bootstrap interval |
|---|---|---:|---:|---:|---:|
| Original | TF-IDF | 0.111 | 0.127 | 0.016 | [−0.041, 0.084] |
| Original | Revival | 0.111 | 0.089 | −0.022 | [−0.074, 0.019] |
| Original | Novelty | 0.111 | 0.115 | 0.005 | [−0.027, 0.036] |
| Mechanical sensitivity | TF-IDF | 0.068 | 0.042 | −0.026 | [−0.101, 0.046] |
| Mechanical sensitivity | Revival | 0.068 | 0.016 | −0.052 | [−0.141, 0.020] |
| Mechanical sensitivity | Novelty | 0.068 | 0.046 | −0.022 | [−0.077, 0.020] |

## Absolute path, secondary outcome

| Design | Text measure | Decision-only R² | Decision + text R² | Paired ΔR² | 95% block-bootstrap interval |
|---|---|---:|---:|---:|---:|
| Original | TF-IDF | 0.140 | 0.155 | 0.015 | [−0.046, 0.089] |
| Original | Revival | 0.140 | 0.108 | −0.032 | [−0.073, −0.001] |
| Original | Novelty | 0.140 | 0.117 | −0.023 | [−0.051, −0.003] |
| Mechanical sensitivity | TF-IDF | 0.080 | 0.096 | 0.016 | [−0.044, 0.090] |
| Mechanical sensitivity | Revival | 0.080 | 0.058 | −0.021 | [−0.077, 0.021] |
| Mechanical sensitivity | Novelty | 0.080 | 0.076 | −0.003 | [−0.036, 0.027] |

[Full-precision results](summary.csv) and [event-level predictions](event_predictions.csv) preserve the exact values. The interval is conditional on the saved prediction sequence and the choice of block length; the secondary outcome and multiple measures should be interpreted accordingly.

## Provenance and limits

The original statement input files, cleaned sentence parquet, original USMPD workbook and point-in-time GSS input CSV were not retained. The committed `merged_fomc.csv` carries the saved surprise factors, phrase measures and controls, but does not independently verify how the original workbook and text snapshot were built. The staging manifest records a pinned public communications CSV commit and SHA-256, the FRASER URLs and checksums, and the committed inputs' and staged outputs' hashes. Matching sentence or removal counts do not prove identical text.

USMPD timestamps are used as statement availability times after same-day matching; the actual statement release minute is not independently verified. Some history-only or unscheduled documents have dates without reliable intraday times; they precede the relevant scheduled statement by date rather than an audited timestamp. The original lemmatizer used a full-corpus vocabulary, and the original guidance codes and cleaning rules were retrospectively authored. The new phrase sensitivity removes the full-corpus-vocabulary exposure but does not turn those fixed rules into historically frozen rules. In inner time-series cross-validation the scaler is fit within each fold, but the TF-IDF/SVD representation is fitted on the full outer training corpus before splitting; outer predictions still use only earlier training data. Clark–West statistics in the CSV use an approximate iid standard error for ridge and are not the block-bootstrap intervals reported here.

## Reproduce

With Python 3.12, install `requirements-fomc-baseline.txt`, then from the repository root run:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_fomc_baseline.py
```

The command downloads only pinned input data if not cached, verifies checksums, stages the inputs, computes the sensitivity and evaluates both designs. It uses CPU computation on CPU or GPU hosts and does not download model weights. The command writes the full outputs and a runtime/checksum manifest into this directory; see [staging details](../../scripts/FOMC_STAGING.md).
