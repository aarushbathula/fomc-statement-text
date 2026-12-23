# Does the wording of FOMC statements predict the path surprise?

*Research note, December 2026. Code and data: this repository.*

## Question

When the Fed announces a decision, markets also revise their view of later interest rates. That
revision is the path surprise. Part of it follows from the decision itself. Does the text of the
statement predict any of the rest?

## Method

For each scheduled meeting, forecast the path surprise twice: from the decision alone, and from the
decision plus the text. Compare the squared errors. ΔR² is the reduction in squared error from
adding the text, relative to the squared error of the historical mean.

The path surprise is the Gürkaynak–Sack–Swanson path factor. It is built from the five fed funds and
Eurodollar/SOFR futures surprises in the San Francisco Fed's USMPD, and re-estimated point in time.
Its absolute value is the secondary target. The decision is the rate change plus a coded change in
stance (or in guidance, for the absolute value).

The text enters through ChronoBERT embeddings (from the latest checkpoint trained before each
meeting's year), TF-IDF, LDA topics, phrase revival or phrase novelty, each reduced to at most
8 dimensions. ModernBERT, trained on later text, shows what lookahead would add.

The forecasts are ridge regressions, refitted at each meeting on labels available before it. The
first 48 meetings, from 2000, are used only for training. That leaves 166 forecasts, from January
2006 to October 2026. The 95% intervals come from a moving-block bootstrap (5,000 draws, blocks of 8).

The configuration was committed on 2 December 2026, three days after a first full run on
29 November. It has not changed since.

## Result

| Text | ΔR², path | 95% CI | ΔR², abs_path | 95% CI |
|---|---:|---:|---:|---:|
| ChronoBERT | −0.026 | [−0.081, 0.026] | −0.000 | [−0.062, 0.083] |
| TF-IDF | +0.016 | [−0.041, 0.084] | +0.015 | [−0.046, 0.089] |
| LDA | +0.054 | [−0.057, 0.146] | +0.007 | [−0.060, 0.089] |
| Revival | −0.022 | [−0.074, 0.019] | −0.032 | [−0.073, −0.001] |
| Novelty | +0.005 | [−0.027, 0.036] | −0.023 | [−0.051, −0.003] |
| ModernBERT, contaminated | −0.014 | [−0.063, 0.041] | +0.007 | [−0.063, 0.102] |

The decision alone has an R² of 0.111 for the path and 0.140 for its absolute value.

No interval for the signed path lies above zero. At 95%, the largest gain is 2.6 R² points for
ChronoBERT, 8.4 for TF-IDF, 14.6 for LDA, 3.6 for novelty and 1.9 for revival. The decision-only
forecast has an RMSE of 12.9 bp, and those gains would cut it by at most 0.2, 0.6, 1.1, 0.3 and
0.1 bp. The LDA limit is loose: the decision itself explains only 11 points.

ModernBERT does not detectably beat ChronoBERT (+0.012 [−0.015, 0.061] on the signed path), so the
test finds no gain from lookahead.

## Variations

These were added after the main results were seen. Each changes one thing, and they use TF-IDF,
revival and novelty only.

| Design | Target | Text | ΔR² | 95% CI |
|---|---|---|---:|---:|
| (a) rate change only as control | path | TF-IDF | −0.026 | [−0.101, 0.046] |
| | path | Revival | −0.054 | [−0.138, 0.014] |
| | path | Novelty | −0.022 | [−0.080, 0.022] |
| | abs_path | TF-IDF | +0.016 | [−0.044, 0.090] |
| | abs_path | Revival | −0.020 | [−0.076, 0.023] |
| | abs_path | Novelty | −0.004 | [−0.036, 0.026] |
| (b) phrase measures rebuilt point in time | path | Revival | −0.014 | [−0.067, 0.031] |
| | path | Novelty | +0.005 | [−0.025, 0.036] |
| | abs_path | Revival | −0.040 | [−0.085, −0.007] |
| | abs_path | Novelty | −0.022 | [−0.050, −0.002] |
| (c) penalty on the text only | path | TF-IDF | +0.001 | [−0.040, 0.042] |
| | path | Revival | −0.023 | [−0.094, 0.023] |
| | path | Novelty | −0.009 | [−0.024, 0.003] |
| | abs_path | TF-IDF | +0.033 | [−0.011, 0.094] |
| | abs_path | Revival | −0.019 | [−0.055, 0.006] |
| | abs_path | Novelty | −0.009 | [−0.016, −0.003] |
| (d) 2015-12-16 stance revised to tighter | path | TF-IDF | +0.014 | [−0.044, 0.079] |
| | path | Revival | −0.023 | [−0.074, 0.015] |
| | path | Novelty | +0.004 | [−0.028, 0.036] |

The decision-only R² is 0.068 and 0.080 in (a), 0.108 and 0.146 in (c), where it is OLS, and 0.113 on
the signed path in (d).

No interval lies above zero. In (c), cross-validation picks the largest penalty on TF-IDF in every
window for the signed path, and the gain falls to +0.001.

## What the test can detect

These checks were also made after the results. The text measures are crude. None recovers the rate
change announced in the same statement (out-of-sample R² at most 0.06). Counts of all words and word
pairs do (0.64), but their gain on the path surprise is −0.035 [−0.137, 0.060].

The sample is small. When a simulated text signal explains 10% of the residual variance, the TF-IDF
interval lies above zero 9% of the time. For 80%, the signal must explain more than 30%. So the
intervals limit these forecasts and not the information in the text.

The Clark–West test has more power and gives weak evidence of a signal on the signed path (p = 0.04
for TF-IDF and 0.05 for LDA, against a simulated null). Neither survives a correction for six
measures.

The text also adds no detectable gain for moves that start after its release: yields over the next 1,
5 and 20 days, and the press-conference window (46 meetings). The
[design audit](../reports/design-audit/README.md) has the details.

DatedGPT, a generative model with yearly training cutoffs, was asked to tell the Fed staff's tight
draft statements from the easy ones. It scored 0.64, better than chance (0.50) but below the pass
mark of 0.70, so it was [not tested on the path surprise](../reports/stance-check/README.md).
Fine-tuned models, other targets, other windows and nonlinear models were not tested either.

## Limitations

1. The stance directions had one pass from an LLM and one from the author. The author's pass came
   after all results were seen and changed one code, 2015-12-16, from ambiguous to tighter. Design (d)
   uses it, and the signed-path gains move by at most 0.003. The codes were written with the full
   sample in view, so the decision-only forecast carries hindsight. Design (a) drops them.
2. The statement text comes from a pinned public source with an encoding fault on 56 dates. The fault
   is reversible and the design audit uses the repaired text. The results above were not rerun on it.
3. USMPD timestamps are assumed to be release times. TF-IDF and its SVD are fitted before the inner
   cross-validation split.
4. The tables report 33 cells, 12 in the main design and 21 in the variations, with no adjustment for
   testing many. For the absolute path, revival and novelty lie below zero in the main design, but
   include zero after a Bonferroni adjustment over its 12 cells.

## Data, licences and AI use

FOMC statements: Federal Reserve Board, public domain. Post-2000 text was fetched at run time from
`vtasca/fed-statement-scraping` (no licence stated; not redistributed here). 1994–1999 statements:
FRASER, Federal Reserve Bank of St. Louis (non-commercial use with attribution; only URLs, hashes
and fragments are committed). Surprises: USMPD, Federal Reserve Bank of San Francisco (Acosta,
Ajello, Bauer, Loria & Miranda-Agrippino 2025, FRBSF WP 2025-30); only derived factors are
committed, credited, for non-commercial use. Papers for the models and data are in the
[references](references.md). Code and documents were written with AI coding assistants, and the
stance codes had one pass from an LLM and one from the author (Limitations, 1).