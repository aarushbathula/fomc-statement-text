# Does FOMC statement text predict the path surprise beyond the decision?

*Research note, December 2026. Code and data: this repository.*

**Question.** At scheduled FOMC meetings, does adding a representation of the
statement text to a forecast built on the policy decision reduce out-of-sample error
for the market's path surprise?

**Design.** 166 forecast events (scheduled meetings, 2006-01 to 2026-10), after 48
training-only meetings from 2000. Target: the Gürkaynak–Sack–Swanson path factor,
re-estimated point in time from the five fed funds and Eurodollar/SOFR futures
surprises in the San Francisco Fed's USMPD (not OIS). Secondary target: its absolute
value. Ridge regression on an expanding window, refit at each event using only labels
available before it. Benchmark: the decision alone (rate change plus a coded stance or
guidance change). Text measures: TF-IDF (8 SVD components), phrase revival, phrase
novelty. No language model in the text measures. Estimand: ΔR², the reduction in squared error relative to
the historical mean. Interval: 95% moving-block bootstrap (5,000 draws, block 8). The
configuration was committed before any result was committed and has not changed
since. Git cannot show that no result was seen earlier.

**Result (primary design).**

| Target | Text | R² decision | R² + text | ΔR² | 95% CI |
|---|---|---:|---:|---:|---:|
| path | TF-IDF | 0.111 | 0.127 | +0.016 | [−0.041, 0.084] |
| path | Revival | 0.111 | 0.089 | −0.022 | [−0.074, 0.019] |
| path | Novelty | 0.111 | 0.115 | +0.005 | [−0.027, 0.036] |
| abs_path | TF-IDF | 0.140 | 0.155 | +0.015 | [−0.046, 0.089] |
| abs_path | Revival | 0.140 | 0.108 | −0.032 | [−0.073, −0.001] |
| abs_path | Novelty | 0.140 | 0.117 | −0.023 | [−0.051, −0.003] |

**Post hoc (added after the primary results were seen; each changes one thing).**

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

Decision-only R² in (a): 0.068 (path), 0.080 (abs_path). TF-IDF in (b) equals the
primary design by construction.

**What it rules out.** No interval in any design lies above zero. For the signed path
surprise, the primary design excludes at 95% a gain above 8.4 R² points for TF-IDF,
3.6 for novelty and 1.9 for revival: against a decision-only RMSE of 12.9 bp, at most
0.6, 0.3 and 0.1 bp. Split by period (post hoc), 1 of 18 cells lies above zero
(novelty, 2006–2008, 24 events), about what chance gives. For the absolute surprise, revival and novelty
*worsen* the forecast (intervals below zero, in the primary design and in (b)). Those
intervals end near zero and include it after a Bonferroni adjustment over the six
primary cells.

**What it does not rule out.** Smaller gains, in particular a TF-IDF gain of up to 8
points, which is large relative to the decision's own 11. Value from language-model
representations, which were not tested. Other targets, windows or nonlinear models.

**Limitations.**
1. The guidance codes in the benchmark were drafted by the author and an LLM in two
   passes. Their regime patterns were
   written with the full sample in view, and the repository cannot show they were made
   without the surprises visible. The primary design is therefore not certified free
   of lookahead. Dropping the codes, design (a), leaves the conclusion unchanged.
2. Statement text is a reconstruction from a pinned public source; 56 dates differ in
   character count from the lost original. The saved surprises and phrase measures
   were not rebuilt.
3. USMPD timestamps are assumed to be release times. TF-IDF/SVD is fit before the
   inner CV split.
4. 18 cells (16 distinct) are reported. Intervals are not adjusted for multiplicity
   and are conditional on the fitted forecasts and a block length of 8.

**Data, licences and AI use.** FOMC statements: Federal Reserve Board, public domain.
Post-2000 text was fetched at run time from `vtasca/fed-statement-scraping` (no
licence stated; not redistributed here). 1994–1999 statements: FRASER, Federal
Reserve Bank of St. Louis (non-commercial use with attribution; only URLs, hashes and
fragments are committed). Surprises: USMPD, Federal Reserve Bank of San Francisco
(Acosta, Ajello, Bauer, Loria & Miranda-Agrippino 2025, FRBSF WP 2025-30); only derived
factors are committed, credited, for non-commercial use. Code and documents were
written with AI coding assistants, and the stance codes were drafted with an LLM
(Limitations, 1). No language model is used in the text measures or the forecasts.
