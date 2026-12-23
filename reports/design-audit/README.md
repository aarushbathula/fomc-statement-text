# Design audit

Post hoc, December 2026. Two questions about the null in the main README: can the text
measures read a statement, and what size of text signal would the test detect? Nothing
in `src/`, `fomc_phrases/` or `config_fomc.yaml` changes, so the
[forward test](../../docs/forward-test.md) stands as frozen.

![Left: out-of-sample R² for the rate change, by text measure. Right: share of simulations in which the interval lies above zero, by size of planted signal.](design_audit.png)

## 1. The six configured measures cannot read the rate decision

Each measure alone, without controls, forecasts something stated in the same text.
R² is out of sample against the expanding mean, 166 meetings
([`reads_the_statement.csv`](reads_the_statement.csv)).

| Measure | Rate change | Rate level | Stance code |
|---|---:|---:|---:|
| ChronoBERT, 8 dimensions | −0.05 | 0.59 | −0.04 |
| TF-IDF, 8 dimensions | −0.01 | 0.52 | −0.00 |
| LDA, 8 topics | 0.06 | 0.51 | −0.00 |
| Revival | −0.01 | −0.01 | −0.02 |
| Novelty | −0.01 | −0.01 | 0.01 |
| ModernBERT, 8 dimensions, contaminated | −0.05 | 0.58 | −0.01 |
| **All 1- and 2-grams** | **0.64** | 0.92 | −0.05 |
| 1- and 2-grams added or removed | −0.00 | −0.05 | −0.02 |
| ChronoBERT, all 768 dimensions | 0.28 | 0.78 | 0.00 |

Eight dimensions keep what separates eras, such as the level of rates, and lose what the
Committee did that day. The rate change is already a control, so losing it does not bias
the main test. It does show how coarse the measures are.

**No measure recovers the stance code** (tighter = 1, looser = −1, otherwise 0), including
the uncompressed ones. A likely reason, not tested here, is that about 200 statements are
too few to learn the direction of guidance from labels. The stance codes are also a reading of the text, so the main benchmark
already contains some text. A later [stance check](../stance-check/README.md) trained ChronoBERT and DatedGPT
on other central banks' labels. Both did better than chance, but below the bar.

## 2. Measures that can read the decision do not beat the benchmark either

Gain in R² for the signed path surprise, 95% block-bootstrap interval
([`path_gains.csv`](path_gains.csv)).

| Measure | Over the rate change | Over rate change and stance |
|---|---:|---:|
| ChronoBERT, 8 dimensions | −0.028 [−0.097, 0.040] | −0.023 [−0.077, 0.029] |
| TF-IDF, 8 dimensions | −0.026 [−0.101, 0.046] | +0.017 [−0.040, 0.084] |
| LDA, 8 topics | −0.024 [−0.087, 0.037] | +0.017 [−0.046, 0.099] |
| Revival | −0.054 [−0.138, 0.014] | −0.022 [−0.074, 0.019] |
| Novelty | −0.022 [−0.080, 0.022] | +0.005 [−0.027, 0.036] |
| ModernBERT, 8 dimensions, contaminated | −0.029 [−0.095, 0.033] | −0.012 [−0.060, 0.043] |
| All 1- and 2-grams | −0.058 [−0.153, −0.003] | −0.035 [−0.137, 0.060] |
| 1- and 2-grams added or removed | −0.026 [−0.081, 0.008] | −0.044 [−0.177, 0.056] |
| ChronoBERT, all 768 dimensions | −0.040 [−0.099, −0.004] | −0.077 [−0.218, 0.015] |

These use the original text (section 5). The LDA gain is +0.017 here and +0.054 in the
primary table, which used the text with the encoding fault and other library versions:
that estimate is fragile.

## 3. The interval misses moderate signals

Each simulation keeps the decision's fitted effect, resamples the residuals in blocks of
8 and plants a text signal in a random direction of the measure's own space. That favours
the test: a real signal could lie outside that space. 500 simulations per row
([`power.csv`](power.csv)).

| Planted signal, share of residual variance | TF-IDF, 8 dims: mean gain | interval above zero | Clark–West rejects at 5% | All n-grams: interval above zero |
|---:|---:|---:|---:|---:|
| 0% | −0.032 | 0% | 8% | 0% |
| 5% | −0.007 | 2% | 42% | 1% |
| 10% | +0.021 | 9% | 74% | 1% |
| 20% | +0.078 | 37% | 97% | 3% |
| 30% | +0.139 | 74% | 100% | 6% |
| 50% | +0.273 | 98% | 100% | 29% |

- With no signal the expected TF-IDF gain is −0.032, not zero: the cost of estimating extra
  coefficients. A small negative gain is not evidence that text misleads.
- The interval needs a signal of more than 30% of residual variance to reach 80% power.
  The bounds in the main README limit how much **these forecasts** improve. They do not
  limit how much information the text holds.
- The Clark–West test asks the second question and has more power. Against its simulated
  null, the primary-benchmark p-values are 0.04 (TF-IDF) and 0.05 (LDA). Neither survives
  a correction for six measures. This is weak evidence of a signal, not evidence of none.
- n-grams read the decision but have little power for the path surprise: there are thousands of
  coefficients and at most 213 training meetings.

## 4. No gain in windows that open after the text is public

The path surprise is measured from 10 minutes before the statement to 20 minutes after,
so part of it may be over before anyone can trade on the text (not measured here). These moves
start later. Benchmark: the rate
change and the statement-window target and path surprises. Text: all n-grams
([`later_windows.csv`](later_windows.csv)).

| Move | Meetings | Gain in R² | 95% CI |
|---|---:|---:|---:|
| 2-year yield, next day | 166 | −0.071 | [−0.208, 0.017] |
| 2-year yield, next 5 days | 166 | −0.018 | [−0.057, 0.005] |
| 2-year yield, next 20 days | 165 | +0.001 | [−0.008, 0.010] |
| 10-year yield, next day | 166 | +0.006 | [−0.035, 0.044] |
| 10-year yield, next 5 days | 166 | −0.019 | [−0.088, 0.047] |
| 10-year yield, next 20 days | 165 | −0.009 | [−0.021, 0.002] |
| 4th futures contract, press conference | 46 | −0.182 | [−0.679, −0.027] |
| 2-year yield, press conference | 46 | −0.048 | [−0.164, −0.010] |
| 10-year yield, press conference | 46 | −0.055 | [−0.140, 0.010] |
| S&P 500 futures, press conference | 46 | −0.027 | [−0.131, −0.002] |

The benchmark itself does worse than the historical mean in all ten. Section 3's power
limits apply, and more so with 46 meetings. Daily yields are Treasury par yields at about
3:30 pm, so "next day" includes the end of the press conference. Trading costs are ignored
because there is no gain to charge them against.

## 5. The inputs are recoverable

- **Text.** All 56 mismatches with the cleaning audit come from one fault: the public source
  stores some UTF-8 characters as Latin-1. `--repair-encoding` reverses it, and all 227 post-2000
  statements then match the audit exactly.
- **Surprises.** The USMPD workbook was found (SHA-256
  `2b91297c42cf692dd74f65eabf7ee97f81d452676e23fa02edb222bfa60f0d0a`). The frozen code
  rebuilds all 226 committed target and path values from it to within 5 × 10⁻⁷, their
  rounding. The point-in-time path factor has a correlation of 0.991 with the full-sample factor.

## Reproduce

```bash
make setup
.venv/bin/python scripts/stage_fomc_inputs.py --no-fraser --repair-encoding --output data/fomc-repaired
.venv/bin/python scripts/design_audit.py
```

Output goes to `data/design-audit/`, so the committed tables are not overwritten. That gives sections 1–3 without ChronoBERT and ModernBERT. Those rows need `--embeddings`, a
cache of embeddings of the repaired text. Section 4 needs `--treasury` (Treasury daily par
yields as one CSV) and `--usmpd` (the workbook, from <https://sffed.us/usmpd>). Neither the
workbook nor its quotes are committed. About 4 minutes on 4 cores.
