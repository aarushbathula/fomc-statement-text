# Detailed results

The [README](../README.md) gives the main result. This page holds the sample, the settings and
every table.

ΔR² = (SSE<sub>decision</sub> − SSE<sub>decision+text</sub>) / SSE<sub>mean</sub>

SSE is the sum of squared forecast errors over the same 166 meetings. SSE<sub>mean</sub> is the
error of the expanding historical mean. "Points" means ΔR² × 100.

## Settings

| Item | Setting |
|---|---|
| Events | 214 scheduled FOMC meetings with a matched surprise, 2000-02-02 to 2026-10-28; the first 48 are training only. **166 forecast events, 2006-01-31 to 2026-10-28**, identical for every model |
| Primary target | signed GSS `path` surprise |
| Secondary target | `abs_path` |
| Estimator | `StandardScaler` → ridge, α ∈ {0.01, 0.1, 1, 10, 100}, 3-fold time-series CV inside each training window |
| Window | expanding; event *t* trains only on events whose label was available (event + 24 h) before *t* |
| Controls (primary) | signed: rate change (bp) + stance change (none / tighter / looser / ambiguous). Absolute: \|rate change\| + guidance-change indicator. How these were made: [Controls](../README.md#controls) |
| TF-IDF | ≤ 5,000 terms, min_df 2, 8 SVD components, refit each window |
| Revival | shares of n-grams returning after 1–4, 5–12, 13+ statements of absence, each minus its trailing mean |
| Novelty | new n-gram share and TF-IDF dissimilarity to the previous scheduled statement, each minus its trailing mean |
| Interval | 95%, circular moving-block bootstrap of the paired forecast errors, 5,000 draws, block 8, seed 0; models not refit |

## Sample

The saved snapshot has 227 statements from 2000 on. The 13 unscheduled ones are left out: 12 have a
matched surprise and 2019-10-11 has none. That leaves 214 scheduled meetings. The first 48 are used
only for training and are listed in
[`dropped_events.csv`](../reports/fomc-baseline-replacement/dropped_events.csv). USMPD events on
2019-10-04, 2020-03-19, 2020-03-31 and 2020-08-27 have no matching statement
([merge report](../fomc_phrases/outputs/merge_report.md)). Exclusions, sources and hashes are in
[`staging_manifest.json`](../reports/fomc-baseline-replacement/staging_manifest.json).

## The path surprise

`path` is the path factor of Gürkaynak, Sack and Swanson (2005). It is computed from five futures
surprises in the `Statements` sheet of the San Francisco Fed's U.S. Monetary Policy Event-Study
Database (USMPD; Acosta, Ajello, Bauer, Loria & Miranda-Agrippino 2025, FRBSF WP 2025-30):

- MP1 and MP2, from fed funds futures for the current and next meeting
- ED2 to ED4, from the second to fourth quarterly Eurodollar futures (SOFR futures in later years,
  per USMPD)

It is not based on OIS. The rotation is estimated point in time: each event's factor uses loadings
fitted only on earlier events ([`gss.py`](../src/pit_text/ingest/gss.py)), so it differs from the
published full-sample factor. The 2000–2026 values used here are the `target` and `path` columns of
[`merged_fomc.csv`](../fomc_phrases/outputs/merged_fomc.csv).

The USMPD workbook is not redistributed here. The frozen code rebuilds all 226 values from it to
their committed rounding
([hash and check](../reports/design-audit/README.md#5-the-inputs-are-recoverable)).

## Main design

`path` is the signed surprise and the primary target. `abs_path` is its absolute value.

| Target | Text | R² decision | R² decision+text | ΔR² | 95% CI |
|---|---|---:|---:|---:|---:|
| path (primary) | ChronoBERT | 0.111 | 0.084 | −0.026 | [−0.081, 0.026] |
| path (primary) | TF-IDF | 0.111 | 0.127 | +0.016 | [−0.041, 0.084] |
| path (primary) | LDA | 0.111 | 0.165 | +0.054 | [−0.057, 0.146] |
| path (primary) | Revival | 0.111 | 0.089 | −0.022 | [−0.074, 0.019] |
| path (primary) | Novelty | 0.111 | 0.115 | +0.005 | [−0.027, 0.036] |
| path (primary) | ModernBERT, contaminated | 0.111 | 0.097 | −0.014 | [−0.063, 0.041] |
| abs_path | ChronoBERT | 0.140 | 0.140 | −0.000 | [−0.062, 0.083] |
| abs_path | TF-IDF | 0.140 | 0.155 | +0.015 | [−0.046, 0.089] |
| abs_path | LDA | 0.140 | 0.147 | +0.007 | [−0.060, 0.089] |
| abs_path | Revival | 0.140 | 0.108 | **−0.032** | **[−0.073, −0.001]** |
| abs_path | Novelty | 0.140 | 0.117 | **−0.023** | **[−0.051, −0.003]** |
| abs_path | ModernBERT, contaminated | 0.140 | 0.147 | +0.007 | [−0.063, 0.102] |

ChronoBERT uses, for each meeting, the latest checkpoint trained only on text from before that
year. ModernBERT was trained on text from after the sample. It beats ChronoBERT by 0.012 R² on the
signed path [−0.015, 0.061] and by 0.007 on the absolute path [−0.039, 0.058], so the test detects
no gain from lookahead.

The first run, on 29 November, used the original text and earlier library versions. It gave the same
TF-IDF, revival and novelty estimates. On the signed path it gave ChronoBERT −0.023
[−0.077, 0.029] and LDA +0.017 [−0.046, 0.099]. Source: [`reports/full-design/`](../reports/full-design/).

No interval for the signed path lies above zero. The upper ends are 0.026 (ChronoBERT), 0.084
(TF-IDF), 0.146 (LDA), 0.019 (revival) and 0.036 (novelty). The TF-IDF limit still allows a gain of
three-quarters of what the decision explains (0.111), and the LDA limit allows more than all of it.

For the absolute path, revival (−3.2 points) and novelty (−2.3 points) made the forecast worse, with
intervals just below zero (upper ends −0.001 and −0.003). The main design tests 12 cells, six
measures on two targets. After a Bonferroni adjustment for those 12, the intervals widen to
[−0.098, 0.010] and [−0.069, 0.003] (99.6%) and include zero.

## Variations added after the results were seen

Each design changes one thing in the main design. They use TF-IDF, revival and novelty, which need
no model weights. Together they add 21 cells (19 distinct, because TF-IDF repeats in (b)). None of
their intervals is adjusted for multiple comparisons, and none lies above zero.

### (a) and (b): controls, and phrase measures

Design (a) keeps only the rate change as a control, signed or absolute. Design (b) rebuilds revival
and novelty from each statement and earlier ones only. TF-IDF is built that way already, so its rows
would equal the main design and are left out.

| Design | Target | Text | R² decision | R² decision+text | ΔR² | 95% CI |
|---|---|---|---:|---:|---:|---:|
| (a) controls only | path | TF-IDF | 0.068 | 0.042 | −0.026 | [−0.101, 0.046] |
| (a) controls only | path | Revival | 0.068 | 0.014 | −0.054 | [−0.138, 0.014] |
| (a) controls only | path | Novelty | 0.068 | 0.046 | −0.022 | [−0.080, 0.022] |
| (a) controls only | abs_path | TF-IDF | 0.080 | 0.096 | +0.016 | [−0.044, 0.090] |
| (a) controls only | abs_path | Revival | 0.080 | 0.060 | −0.020 | [−0.076, 0.023] |
| (a) controls only | abs_path | Novelty | 0.080 | 0.076 | −0.004 | [−0.036, 0.026] |
| (b) text point-in-time | path | Revival | 0.111 | 0.097 | −0.014 | [−0.067, 0.031] |
| (b) text point-in-time | path | Novelty | 0.111 | 0.116 | +0.005 | [−0.025, 0.036] |
| (b) text point-in-time | abs_path | Revival | 0.140 | 0.100 | **−0.040** | **[−0.085, −0.007]** |
| (b) text point-in-time | abs_path | Novelty | 0.140 | 0.118 | **−0.022** | **[−0.050, −0.002]** |

The negative absolute-path results for revival and novelty hold in (b) but not in (a). In (c), below, only novelty's
does.

Sources: [`summary.csv`](../reports/fomc-baseline-replacement/summary.csv) (full precision,
`post_hoc` column) and
[`event_predictions.csv`](../reports/fomc-baseline-replacement/event_predictions.csv) (per event).

### (c): penalty on the text only

In the designs above, one ridge penalty covers the controls and the text. For TF-IDF,
cross-validation picks the largest penalty (α = 100) in at least 164 of the 166 windows, and in all
of them for the signed path in the main design. So adding text also shrinks the controls. Design (c)
leaves the controls and the intercept unpenalised and penalises only the text. Its decision-only
forecast is ordinary least squares.

| Target | Text | R² decision | R² decision+text | ΔR² | 95% CI | Windows at α = 100 |
|---|---|---:|---:|---:|---:|---:|
| path | TF-IDF | 0.108 | 0.110 | +0.001 | [−0.040, 0.042] | 100% |
| path | Revival | 0.108 | 0.085 | −0.023 | [−0.094, 0.023] | 69% |
| path | Novelty | 0.108 | 0.099 | −0.009 | [−0.024, 0.003] | 61% |
| abs_path | TF-IDF | 0.146 | 0.180 | +0.033 | [−0.011, 0.094] | 95% |
| abs_path | Revival | 0.146 | 0.127 | −0.019 | [−0.055, 0.006] | 96% |
| abs_path | Novelty | 0.146 | 0.137 | −0.009 | [−0.016, −0.003] | 89% |

Cross-validation still picks the largest penalty in most windows: the data favour shrinking the text
toward zero. On the signed path, the small TF-IDF gain in the main design (+0.016) falls to +0.001, so
it comes from the shared penalty and not from the text, and the upper limit falls from 8.4 to 4.2
points. On the absolute path the gain does not fall: it is +0.015 in the main design and +0.033 here.
Both of those intervals include zero.

### (d): one stance code revised

Design (d) changes the 2015-12-16 stance code from ambiguous to tighter. Only the signed path uses
the stance code.

| Text | R² decision | R² decision+text | ΔR² | 95% CI |
|---|---:|---:|---:|---:|
| TF-IDF | 0.113 | 0.126 | +0.014 | [−0.044, 0.079] |
| Revival | 0.113 | 0.090 | −0.023 | [−0.074, 0.015] |
| Novelty | 0.113 | 0.117 | +0.004 | [−0.028, 0.036] |

### By period

These are the saved forecasts of the main design for the signed path, split by meeting date. Nothing
is refitted. The intervals use the same block bootstrap within each period.

| Period | n | TF-IDF | Revival | Novelty |
|---|---:|---:|---:|---:|
| 2006–2008 | 24 | +0.005 [−0.170, 0.128] | +0.025 [−0.113, 0.092] | +0.092 [0.032, 0.172] |
| 2009–2015 (zero lower bound) | 56 | +0.051 [−0.073, 0.275] | −0.017 [−0.116, 0.036] | −0.029 [−0.069, 0.015] |
| 2016–2026 | 86 | +0.009 [−0.065, 0.062] | −0.042 [−0.130, 0.009] | −0.018 [−0.048, 0.004] |

One cell lies above zero: novelty in 2006–2008. That period has 24 meetings, which is three
bootstrap blocks. There are 18 cells over both targets
([`subperiods.csv`](../reports/fomc-baseline-replacement/subperiods.csv)), so at 95% about one should
exclude zero by chance, in either direction. Novelty is negative in both later periods. The TF-IDF
interval is widest in the zero-lower-bound years and includes zero.
