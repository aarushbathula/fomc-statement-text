# pit-llms-cb-comms

Does central bank statement text predict the market's reaction to a policy
announcement, beyond the decision itself? This repository holds one finished test
of that, on FOMC statements, and the point-in-time harness it runs on
(`src/pit_rbi/`, documented in [docs/pit_rbi.md](docs/pit_rbi.md)).

## FOMC result

### Question

At scheduled FOMC meetings, does adding a representation of the statement text to
a ridge forecast built on the policy decision reduce out-of-sample squared error
for the GSS path surprise?

### Estimand

Out-of-sample R² gain, on the same events, against the same benchmark:

ΔR² = (SSE<sub>decision</sub> − SSE<sub>decision+text</sub>) / SSE<sub>mean</sub>

where SSE<sub>mean</sub> is the squared error of the expanding historical mean of
the target. ΔR² > 0 means the text lowers forecast error.

### Sample

- 214 scheduled FOMC meetings with a matched surprise, 2000-02-02 to 2026-10-28
  (227 statements, less 13 unscheduled).
- The first 48 are training-only. **166 forecast events, 2006-01-31 to 2026-10-28.**
- Every model is scored on the same 166 events.

### Specification

| Item | Setting |
|---|---|
| Primary target | signed GSS `path` surprise |
| Secondary target | `abs_path` |
| Estimator | `StandardScaler` → ridge, α ∈ {0.01, 0.1, 1, 10, 100}, chosen by 3-fold time-series CV inside each training window |
| Window | expanding; event *t* trains only on events whose label was available (event + 24 h) before *t* |
| Controls, original design | signed: rate change (bp) + hand-coded stance change (none / tighter / looser / ambiguous). Absolute: \|rate change\| + hand-coded guidance-change indicator |
| Controls, mechanical sensitivity | rate change only (signed or absolute) |
| TF-IDF | ≤ 5,000 terms, min_df 2, 8 SVD components, refit each window |
| Revival | 3 shares of n-grams returning after 1–4, 5–12, 13+ statements of absence, each minus its trailing mean |
| Novelty | new n-gram share and TF-IDF dissimilarity to the previous scheduled statement, each minus its trailing mean |
| Interval | 95%, circular moving-block bootstrap of the paired forecast errors, 5,000 draws, block 8, seed 0; models not refit |

Design fixed in [`config_fomc.yaml`](config_fomc.yaml) before results were seen.
The mechanical sensitivity was added afterwards; it also rebuilds revival and
novelty from current and earlier text only, so it changes two things at once.

### Results

Signed path (primary):

| Design | Text | R² decision | R² decision+text | ΔR² | 95% CI |
|---|---|---:|---:|---:|---:|
| Original | TF-IDF | 0.111 | 0.127 | 0.016 | [−0.041, 0.084] |
| Original | Revival | 0.111 | 0.089 | −0.022 | [−0.074, 0.019] |
| Original | Novelty | 0.111 | 0.115 | 0.005 | [−0.027, 0.036] |
| Mechanical | TF-IDF | 0.068 | 0.042 | −0.026 | [−0.101, 0.046] |
| Mechanical | Revival | 0.068 | 0.016 | −0.052 | [−0.141, 0.020] |
| Mechanical | Novelty | 0.068 | 0.046 | −0.022 | [−0.077, 0.020] |

Absolute path (secondary):

| Design | Text | R² decision | R² decision+text | ΔR² | 95% CI |
|---|---|---:|---:|---:|---:|
| Original | TF-IDF | 0.140 | 0.155 | 0.015 | [−0.046, 0.089] |
| Original | Revival | 0.140 | 0.108 | −0.032 | [−0.073, −0.001] |
| Original | Novelty | 0.140 | 0.117 | −0.023 | [−0.051, −0.003] |
| Mechanical | TF-IDF | 0.080 | 0.096 | 0.016 | [−0.044, 0.090] |
| Mechanical | Revival | 0.080 | 0.058 | −0.021 | [−0.077, 0.021] |
| Mechanical | Novelty | 0.080 | 0.076 | −0.003 | [−0.036, 0.027] |

Source: [`summary.csv`](reports/fomc-baseline-replacement/summary.csv) (full
precision), [`event_predictions.csv`](reports/fomc-baseline-replacement/event_predictions.csv)
(per event), [report](reports/fomc-baseline-replacement/fomc-baseline-report.md).

### What this shows

- **No interval lies above zero.** None of the 12 comparisons shows text lowering
  forecast error.
- **It bounds the gain for these representations.** In the primary original design
  the data are inconsistent, at 95%, with ΔR² above 0.084 (TF-IDF), 0.036 (novelty)
  or 0.019 (revival).
- **Two phrase measures make forecasts worse.** For absolute path in the original
  design, revival and novelty have intervals entirely below zero.

### What it does not show

- **That text carries no information.** Gains below those bounds are not excluded.
  The TF-IDF interval spans −4 to +8 points of R².
- **Anything about language models.** No LLM or ChronoBERT measure is in this
  result.
- **The value of text beyond what the stance code already captures.** In the
  original design, the stance and guidance controls are hand-coded *from the
  statements*, so ΔR² there measures text beyond that coding. Dropping the codes
  lowers decision-only R² from 0.111 to 0.068 (signed) and 0.140 to 0.080
  (absolute). That gap was not tested, and the codes were written with the full
  sample in view.
- **Other targets, horizons or model classes.** Only the GSS path factor was
  tested, at the announcement window, with linear ridge.

### Limits

1. **Replacement text.** The original statement snapshots were lost. Text is
   rebuilt from a pinned public source, and 56 dates differ in character count
   from the original cleaning audit. The saved phrase measures, controls and
   surprises were not rebuilt, so in the original design they may not match the
   text TF-IDF sees.
2. **Not fully point-in-time.** The cleaning rules and hand codes are
   retrospective. The original-design lemmatiser uses the full-corpus vocabulary.
   TF-IDF/SVD is fit on the full outer window before the inner CV split.
3. **Timing.** USMPD timestamps are assumed to be statement release times. This
   was not verified.
4. **Multiplicity.** There are 12 comparisons, with no adjustment.
5. **Bootstrap scope.** Intervals are conditional on the fitted forecasts and the
   block length of 8. The Clark–West p-values in `summary.csv` use an iid standard
   error and are not the reported inference.

### Reproduce

Python 3.12, from the repository root, CPU only, no model weights:

```bash
python -m pip install -r requirements-fomc-baseline.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_fomc_baseline.py
```

The first run downloads pinned statement and FRASER text and verifies its checksums.
Outputs go to `reports/fomc-baseline-replacement/`, and include
`staging_manifest.json` (sources, hashes, exclusions) and `run_manifest.json`.
Provenance: [`scripts/FOMC_STAGING.md`](scripts/FOMC_STAGING.md).

Tests:

```bash
PYTHONPATH=src:fomc_phrases/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q tests/test_fomc_staging.py tests/test_fomc_baseline.py fomc_phrases/tests/test_pit_sensitivity.py
```

## Thesis

This repository is the working base for a thesis. Scope, questions and timeline
are not yet written down here.

<!-- Add the thesis question, how it builds on the FOMC result above, and what
     still has to run (e.g. the ChronoBERT measure, RBI data) once decided. -->

## Repository

| Path | Contents |
|---|---|
| `src/pit_rbi/` | point-in-time harness: as-of store, expanding-window ridge, TF-IDF/LDA/ChronoBERT featurisers, leakage probes. Manual: [docs/pit_rbi.md](docs/pit_rbi.md) |
| `fomc_phrases/` | phrase novelty and revival measures for FOMC statements ([README](fomc_phrases/README.md)) |
| `scripts/` | FOMC staging and baseline runner |
| `reports/fomc-baseline-replacement/` | the result above |
| `config_fomc.yaml`, `config.yaml` | FOMC and RBI designs |

The RBI pipeline has no RBI data yet, so it has no result.
