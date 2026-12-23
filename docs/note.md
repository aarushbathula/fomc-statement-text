# Does FOMC statement text predict the path surprise beyond the decision?

*Research note, December 2026. Code and data: this repository.*

**Question.** At scheduled FOMC meetings, does adding a representation of the
statement text to a forecast built on the policy decision reduce out-of-sample error
for the market's path surprise?

**Design.** 166 forecast events (scheduled meetings, 2006-01 to 2026-10), after 48
training-only meetings from 2000. Target: the Gürkaynak–Sack–Swanson path factor,
re-estimated point in time from the five fed funds and Eurodollar/SOFR futures
surprises in the San Francisco Fed's USMPD. Secondary target: its absolute value.
Ridge regression on an expanding window, refit at each event using only labels
available before it. Benchmark: the decision alone (rate change plus a coded stance or
guidance change). Text measures: ChronoBERT embeddings from the latest checkpoint
trained before each meeting's year, TF-IDF, LDA topics, phrase revival and phrase
novelty, each reduced to at most 8 dimensions; ModernBERT, trained on later text, is
a contamination benchmark. Estimand: ΔR², the reduction in squared error relative to
the historical mean. Interval: 95% moving-block bootstrap (5,000 draws, block 8). The
configuration was committed on 2 December 2026, three days after a first full run on
29 November; it has not changed since.

**Result (primary design).**

| Text | ΔR², path | 95% CI | ΔR², abs_path | 95% CI |
|---|---:|---:|---:|---:|
| ChronoBERT | −0.026 | [−0.081, 0.026] | −0.000 | [−0.062, 0.083] |
| TF-IDF | +0.016 | [−0.041, 0.084] | +0.015 | [−0.046, 0.089] |
| LDA | +0.054 | [−0.057, 0.146] | +0.007 | [−0.060, 0.089] |
| Revival | −0.022 | [−0.074, 0.019] | −0.032 | [−0.073, −0.001] |
| Novelty | +0.005 | [−0.027, 0.036] | −0.023 | [−0.051, −0.003] |
| ModernBERT, contaminated | −0.014 | [−0.063, 0.041] | +0.007 | [−0.063, 0.102] |

Decision-only R²: 0.111 (path), 0.140 (abs_path).

**Post hoc (added after the primary results were seen; each changes one thing;
TF-IDF, revival and novelty only).**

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

Decision-only R²: 0.068 and 0.080 in (a); 0.108 and 0.146 in (c), where it is OLS;
0.113 on the signed path in (d).

**What it rules out.** No full-sample interval for the signed path surprise lies
above zero. The primary design excludes at 95% a gain above 2.6 R² points for
ChronoBERT, 8.4 for TF-IDF, 14.6 for LDA, 3.6 for novelty and 1.9 for revival. Against
a decision-only RMSE of 12.9 bp, that is at most 0.2, 0.6, 1.1, 0.3 and 0.1 bp. The
contaminated model does not beat ChronoBERT (+0.012 [−0.015, 0.061] on the signed
path), so the test detects no gain from lookahead. In design (c), cross-validation
selects the largest penalty on TF-IDF in every window and the gain falls to +0.001.

**What the measures can read, and what the test can detect (post hoc).** From the text
alone, none of the six measures recovers the rate change announced in the same statement
(out-of-sample R² at most 0.06). Uncompressed 1- and 2-grams do (0.64), and their gain on
the path surprise is −0.035 [−0.137, 0.060]. In simulations, a planted text signal worth 10%
of the residual variance puts the TF-IDF interval above zero 9% of the time; 80% power needs
more than 30%. The bounds limit these forecasts, not the information in the text. The more
powerful Clark–West test gives weak evidence of a signal on the signed path (simulated-null
p = 0.04 for TF-IDF, 0.05 for LDA); neither survives correction for six measures. Text also
adds no detectable gain for moves that start after its release: yields over the next 1, 5
and 20 days, and the press-conference window (46 meetings). Details: [design
audit](../reports/design-audit/README.md).

**What it does not rule out.** Gains below these bounds, including an LDA gain of up to 15
points, against 11 for the decision itself. Fine-tuned or generative language models, other
targets, other windows and nonlinear models were not tested.

**Limitations.**
1. The stance directions in the benchmark had one pass each from an LLM and from the
   author. The author's pass came after all results were seen and changed one code,
   2015-12-16, from ambiguous to tighter; design (d) uses it, and the signed-path gains
   move by at most 0.003. The codes were written with the full sample in view, so the
   benchmark carries hindsight. Design (a) drops them; no full-sample interval lies
   above zero there either.
2. Statement text comes from a pinned public source with an encoding fault on 56 dates.
   The fault is reversible and the design audit uses the repaired text; the results above
   were not rerun on it.
3. USMPD timestamps are assumed to be release times. TF-IDF/SVD is fit before the
   inner CV split.
4. 33 cells are reported: 12 primary, 21 post hoc. Intervals are not adjusted for
   multiplicity. For the absolute path, revival and novelty lie below zero in the
   primary design but include zero after a Bonferroni adjustment over the 12 primary
   cells.

**Data, licences and AI use.** FOMC statements: Federal Reserve Board, public domain.
Post-2000 text was fetched at run time from `vtasca/fed-statement-scraping` (no
licence stated; not redistributed here). 1994–1999 statements: FRASER, Federal
Reserve Bank of St. Louis (non-commercial use with attribution; only URLs, hashes and
fragments are committed). Surprises: USMPD, Federal Reserve Bank of San Francisco
(Acosta, Ajello, Bauer, Loria & Miranda-Agrippino 2025, FRBSF WP 2025-30); only derived
factors are committed, credited, for non-commercial use. ChronoBERT: He, Lv, Manela
and Wu (2025). Code and documents were written with AI coding assistants, and the
stance codes had one pass from an LLM and one from the author (Limitations, 1).
