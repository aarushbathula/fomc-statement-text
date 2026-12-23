# fomc-statement-text

**Result.** At 166 scheduled FOMC meetings (2006–2026), adding the statement text to a
ridge forecast built on the policy decision did not lower out-of-sample error for the
GSS path surprise. The design in `config_fomc.yaml` tests six text measures:
point-in-time ChronoBERT embeddings, TF-IDF, LDA topics, phrase revival, phrase
novelty, and a contaminated ModernBERT benchmark. No interval for the signed path
surprise lies above zero. At 95%, the data exclude a forecast R² gain above 2.6 points for
ChronoBERT, 8.4 for TF-IDF, 14.6 for LDA, 3.6 for novelty and 1.9 for revival. The
surprise is the Gürkaynak–Sack–Swanson path factor built from fed funds and
Eurodollar/SOFR futures in the San Francisco Fed's USMPD.

In basis points: the decision-only forecast of the path surprise has an RMSE of
12.9 bp (13.7 bp for the historical mean). At the 95% bounds, text could lower that
by at most 0.2 bp (ChronoBERT), 0.6 bp (TF-IDF), 1.1 bp (LDA), 0.3 bp (novelty) or
0.1 bp (revival).

![ΔR² with 95% intervals for TF-IDF, revival and novelty, all designs and targets](reports/fomc-baseline-replacement/delta_r2.png)

**What the null does not say.** A later [design audit](reports/design-audit/README.md)
finds that the six measures are coarse: from the statement text alone, none recovers the
rate change announced in that statement (out-of-sample R² at most 0.06). All 1- and
2-grams together do (0.64), and they show no gain either. The test is also weak: in
simulations, a text signal worth 10% of the residual variance puts the TF-IDF interval
above zero 9% of the time. The bounds limit how much these forecasts improve, not how much
information the text holds. The more powerful Clark–West test gives weak evidence of a signal
on the signed path (simulated-null p = 0.04 for TF-IDF, 0.05 for LDA); neither survives
correction for six measures.

One-page note: [docs/note.md](docs/note.md). Harness manual: [docs/harness.md](docs/harness.md).

## Question

At scheduled FOMC meetings, does adding the statement text to a ridge forecast built
on the policy decision reduce out-of-sample squared error for the GSS path surprise?

Estimand, on the same events and against the same benchmark:

ΔR² = (SSE<sub>decision</sub> − SSE<sub>decision+text</sub>) / SSE<sub>mean</sub>

where SSE<sub>mean</sub> is the squared error of the expanding historical mean.
ΔR² > 0 means the text lowers forecast error. "Points" below means ΔR² × 100.

## Design

| Item | Setting |
|---|---|
| Events | 214 scheduled FOMC meetings with a matched surprise, 2000-02-02 to 2026-10-28; the first 48 are training only. **166 forecast events, 2006-01-31 to 2026-10-28**, identical for every model |
| Primary target | signed GSS `path` surprise |
| Secondary target | `abs_path` |
| Estimator | `StandardScaler` → ridge, α ∈ {0.01, 0.1, 1, 10, 100}, 3-fold time-series CV inside each training window |
| Window | expanding; event *t* trains only on events whose label was available (event + 24 h) before *t* |
| Controls (primary) | signed: rate change (bp) + stance change (none / tighter / looser / ambiguous). Absolute: \|rate change\| + guidance-change indicator. How these were made: [Controls](#controls) |
| TF-IDF | ≤ 5,000 terms, min_df 2, 8 SVD components, refit each window |
| Revival | shares of n-grams returning after 1–4, 5–12, 13+ statements of absence, each minus its trailing mean |
| Novelty | new n-gram share and TF-IDF dissimilarity to the previous scheduled statement, each minus its trailing mean |
| Interval | 95%, circular moving-block bootstrap of the paired forecast errors, 5,000 draws, block 8, seed 0; models not refit |

The saved snapshot has 227 post-2000 statements. The 13 unscheduled ones are
excluded: 12 have a matched surprise and 2019-10-11 has none. USMPD events on
2019-10-04, 2020-03-19, 2020-03-31 and 2020-08-27 have no matching statement
([merge report](fomc_phrases/outputs/merge_report.md)). The 48 training-only events
are listed in [`dropped_events.csv`](reports/fomc-baseline-replacement/dropped_events.csv);
exclusions, sources and hashes are in
[`staging_manifest.json`](reports/fomc-baseline-replacement/staging_manifest.json).

### Surprise series

`path` is the Gürkaynak, Sack & Swanson (2005) path factor computed from the five
futures surprises in the San Francisco Fed's U.S. Monetary Policy Event-Study
Database (USMPD; Acosta, Ajello, Bauer, Loria & Miranda-Agrippino 2025, FRBSF WP
2025-30), `Statements` sheet: MP1 and MP2 (fed funds futures, current and next
meeting) and ED2–ED4 (second to fourth quarterly Eurodollar futures, SOFR futures in
later years per USMPD). It is not OIS-based. The rotation is
re-estimated point in time: each event's factor uses loadings fitted only on
earlier events ([`src/pit_text/ingest/gss.py`](src/pit_text/ingest/gss.py)), so it
differs from the published full-sample factor. The 2000–2026 values used here are
the `target`/`path` columns of
[`fomc_phrases/outputs/merged_fomc.csv`](fomc_phrases/outputs/merged_fomc.csv). The
USMPD workbook is not redistributed here. The frozen code rebuilds all 226 values from it
to their committed rounding ([hash and check](reports/design-audit/README.md#5-the-inputs-are-recoverable)).

## Results

### Primary design (`config_fomc.yaml`)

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

ChronoBERT uses, for each meeting, the latest checkpoint trained only on text from
before that year. ModernBERT was trained on text from after the sample and serves as
a contamination benchmark: it beats ChronoBERT by 0.012 R² on the signed path
[−0.015, 0.061] and by 0.007 on the absolute path [−0.039, 0.058], so the test
detects no gain from lookahead. The 29 November run gave the same TF-IDF, revival
and novelty estimates, ChronoBERT −0.023 [−0.077, 0.029] and LDA +0.017
[−0.046, 0.099] on the signed path. The 29 November run used the original text and
earlier library versions. Source: [`reports/full-design/`](reports/full-design/).
TF-IDF, revival and novelty need no model weights, and the post-hoc designs below
use those three only.

### Post hoc: added after the primary results were seen

Each design changes exactly one thing relative to the primary design.

- **(a) Controls only:** rate change only (signed or absolute); text features as in the
  primary design.
- **(b) Text construction only:** primary controls; revival and novelty rebuilt from
  each statement and earlier statements only. TF-IDF is built the same way in both, so
  its rows equal the primary rows by construction and are omitted.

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

Sources: [`summary.csv`](reports/fomc-baseline-replacement/summary.csv) (full
precision, `post_hoc` column), [`event_predictions.csv`](reports/fomc-baseline-replacement/event_predictions.csv)
(per event).

### Post hoc: penalty on the text only

In every design above one ridge penalty covers the controls and the text, and
cross-validation selects the largest penalty (α = 100) for TF-IDF in at least 164 of the
166 windows, and in all of them for the primary signed path.
Adding text therefore also shrinks the controls. Design (c) leaves the controls and the
intercept unpenalised and applies the penalty to the text features only. Its
decision-only benchmark is therefore ordinary least squares.

| Target | Text | R² decision | R² decision+text | ΔR² | 95% CI | Windows at α = 100 |
|---|---|---:|---:|---:|---:|---:|
| path | TF-IDF | 0.108 | 0.110 | +0.001 | [−0.040, 0.042] | 100% |
| path | Revival | 0.108 | 0.085 | −0.023 | [−0.094, 0.023] | 69% |
| path | Novelty | 0.108 | 0.099 | −0.009 | [−0.024, 0.003] | 61% |
| abs_path | TF-IDF | 0.146 | 0.180 | +0.033 | [−0.011, 0.094] | 95% |
| abs_path | Revival | 0.146 | 0.127 | −0.019 | [−0.055, 0.006] | 96% |
| abs_path | Novelty | 0.146 | 0.137 | −0.009 | [−0.016, −0.003] | 89% |

Cross-validation still selects the largest penalty on the text in most windows, so
the data favour shrinking the text toward zero. The small TF-IDF gain in the primary
design comes from the shared penalty, not from the text. With the controls
unpenalised, the upper bound for TF-IDF on the signed path surprise falls from 8.4 to
4.2 points.

### Post hoc: stance code revised on review

Design (d) is the primary design with the 2015-12-16 stance code changed from
ambiguous to tighter. Only the signed path uses the stance code.

| Text | R² decision | R² decision+text | ΔR² | 95% CI |
|---|---:|---:|---:|---:|
| TF-IDF | 0.113 | 0.126 | +0.014 | [−0.044, 0.079] |
| Revival | 0.113 | 0.090 | −0.023 | [−0.074, 0.015] |
| Novelty | 0.113 | 0.117 | +0.004 | [−0.028, 0.036] |

### Post hoc: by sub-period

Primary design, signed path, split by meeting date. Same saved forecasts, no refit;
intervals use the same block bootstrap within each period.

| Period | n | TF-IDF | Revival | Novelty |
|---|---:|---:|---:|---:|
| 2006–2008 | 24 | +0.005 [−0.170, 0.128] | +0.025 [−0.113, 0.092] | +0.092 [0.032, 0.172] |
| 2009–2015 (zero lower bound) | 56 | +0.051 [−0.073, 0.275] | −0.017 [−0.116, 0.036] | −0.029 [−0.069, 0.015] |
| 2016–2026 | 86 | +0.009 [−0.065, 0.062] | −0.042 [−0.130, 0.009] | −0.018 [−0.048, 0.004] |

One cell lies above zero: novelty in 2006–2008. That period has 24 events, which is
three bootstrap blocks, and 18 sub-period cells are reported (both targets in
[`subperiods.csv`](reports/fomc-baseline-replacement/subperiods.csv)), so about one
is expected to exclude zero by chance at 95%, in either direction. Novelty is negative in both later periods.
The zero-lower-bound years show the widest TF-IDF interval and no significant gain.

## What this shows

- **No full-sample interval lies above zero**, in any design or target. The one
  positive cell is a sub-period cell (novelty, 2006–2008, 24 events).
- **The primary design bounds the gain.** At 95%, ΔR² above 0.084 (TF-IDF), 0.036
  (novelty) or 0.019 (revival) is excluded for the signed path surprise. Against a
  decision-only R² of 0.111, the TF-IDF bound is not small: it does not exclude a gain
  of three-quarters of what the decision explains.
- **Two phrase measures have absolute-path intervals below zero.** In the primary
  design, revival (−3.2 points) and novelty (−2.3 points) have 95% intervals entirely
  below zero. The same holds when the phrase measures are rebuilt point in time (b).
  It does not hold without the stance and guidance controls (a). These intervals end close
  to zero (−0.001, −0.003), and with a Bonferroni adjustment over the 12 primary
  cells (99.6% intervals: [−0.098, 0.010] and [−0.069, 0.003]) they include zero.
- **Multiplicity.** The primary design has 12 cells (6 measures × 2 targets); the
  post-hoc designs add 21 (19 distinct; TF-IDF repeats in (b)). No interval is adjusted for multiple comparisons except
  where stated above.

## What it does not show

- **That the text carries no information.** Gains below the bounds above are not
  excluded, and the [design audit](reports/design-audit/README.md) shows the test would
  usually miss a moderate signal. The LDA interval spans −6 to +15 points.
- **Text value beyond what the stance codes capture, in a clean point-in-time sense.**
  See the next section.
- **Other targets, horizons or model classes.** Only the GSS path factor, at the
  USMPD announcement window, with linear ridge.

## Timeline

| Date (UTC) | Event |
|---|---|
| 29 Nov 2026, 14:11 | GSS surprises merged with the phrase measures (`merged_fomc.csv`) |
| 29 Nov 2026, 15:59 | Rate, guidance and stance controls built; stance directions drafted by an LLM |
| 29 Nov 2026, 16:00 | Mean path surprise tabulated by stance code |
| 29 Nov 2026, 16:08–16:38 | First full run of `config_fomc.yaml`: all six measures, both targets, and a wider penalty grid |
| 2 Dec 2026, 02:06 | `config_fomc.yaml` first committed (`114dab2`) |
| 2 Dec 2026, 02:20 | First committed results (`7b0afa3`), TF-IDF and phrase measures only |
| 21 Dec 2026 | Author's review of the stance codes; 2015-12-16 revised from ambiguous to tighter, reported as post-hoc design (d) |

The design was therefore committed after the first results were seen. The primary
TF-IDF, revival and novelty estimates of 29 November equal those reported here to the
third decimal, which indicates the design was not changed between that run and the
commit; the working files of 29 November were not retained, so this cannot be shown
directly. `config_fomc.yaml` has not changed since 2 December (SHA-256
`f2a6a94294b66c9f041e741b2a63371d3e376fab145074a10e80ba8f4b85d262`).

## Controls

Built by [`fomc_phrases/src/fomc_phrases/controls.py`](fomc_phrases/src/fomc_phrases/controls.py).

| Control | Construction | Information used |
|---|---|---|
| `rate_change_bps` | regex on the announced target, differenced from the previous statement and checked against the stated move | the statement and earlier statements |
| `guidance_regime` → `guidance_change` | match to one of 61 regex patterns defining guidance regimes; 1 when the regime differs from the previous statement's | the statement and earlier statements; the patterns were written with the full sample in view |
| `stance_change` | direction (tighter / looser / ambiguous) of each of the 66 regime changes, with a one-line note, in [`guidance_transitions.csv`](fomc_phrases/data/manual/guidance_transitions.csv) | one pass by an LLM from the wording of each statement and its predecessor, then one pass by the author |

No surprise values were displayed while the directions were drafted, but the surprises
were in the same file, and the LLM is not point in time. The codes were tabulated
against the path surprise immediately afterwards. The author's pass, after all results
were seen, changed one direction: 2015-12-16, from ambiguous to tighter
([`stance_revisions.csv`](fomc_phrases/data/manual/stance_revisions.csv)). The
committed codes remain the primary design. The benchmark carries hindsight. Design (a)
removes these codes and design (d) uses the revised one.

## Limits

1. **Encoding fault in the text.** The committed results use a pinned public source that
   stores some characters wrongly, so 56 dates differ in character count from the original
   cleaning audit, and the saved phrase measures and controls describe slightly different
   text from the one TF-IDF sees. `stage_fomc_inputs.py --repair-encoding` recovers the
   original exactly. The primary results were not rerun on it; the design audit uses it.
2. **Not fully point in time.** Cleaning rules and guidance patterns are
   retrospective. The primary-design lemmatiser uses the full-corpus vocabulary
   (removed in (b)). TF-IDF/SVD is fit on the full outer window before the inner CV
   split.
3. **Timing.** USMPD timestamps are assumed to be statement release times. This was
   not verified.
4. **Bootstrap scope.** Intervals are conditional on the fitted forecasts and a block
   length of 8. The Clark–West p-values in `summary.csv` use an iid standard error
   and are not the reported inference.
5. **Direction of the known biases.** Lookahead in text construction (full-corpus
   vocabulary, SVD fit before the inner split) favours the text model. Hindsight in
   the controls favours the benchmark. Design (b) removes the first, design (a) the
   second, and neither produces an interval above zero.

## Open checks

- ΔR² without the five meetings with the largest benchmark errors (Dec 2008 alone is
  10% of the benchmark squared error).
- The rate-change control taken from the target-rate series rather than parsed from
  the statement.

## Reproduce

Python 3.12, from a clean checkout, CPU only. The TF-IDF and phrase results and all
post-hoc designs need no model weights. Network access to `raw.githubusercontent.com`
and `fraser.stlouisfed.org` is needed on the first run.

```bash
python -m pip install -r requirements-fomc-baseline.txt
```

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_fomc_baseline.py
```

Runtime about 2.5 minutes on one CPU thread. The first run downloads the pinned
statement and FRASER text and verifies checksums. Outputs go to
`reports/fomc-baseline-replacement/`, including `staging_manifest.json` (sources,
hashes, exclusions) and `run_manifest.json` (package versions, hashes). Re-running
from a clean checkout reproduces every reported digit from the committed inputs; the
surprises, controls and phrase measures are read from `merged_fomc.csv`, not rebuilt. Full-precision values can
differ in the last bits (≤ 2e-15) across Python patch versions.

The runner first calls `scripts/stage_fomc_inputs.py`. It fetches the
`vtasca/fed-statement-scraping` communications CSV at the commit pinned in the script
and the FRASER texts listed in `download_log.csv`, checks each against its SHA-256,
and caches them under `data/fomc/sources`. It cleans the text with the committed
rules and compares per-date sentence and removal counts and character totals with the
committed cleaning audit. Counts must match; character mismatches are recorded in the
manifest. Surprises, controls and the saved phrase measures are read from
`merged_fomc.csv`, not rebuilt. In `data/fomc/history.parquet`, `available_at` is
empty where the snapshot has no USMPD timestamp; do not use those rows as intraday
point-in-time records. `--no-fraser` skips the 1994–1999 downloads.

The full primary design, including ChronoBERT, LDA and the contaminated benchmark,
needs `make setup`, the staged inputs, network access to Hugging Face and about 15 GB
for the 20 ChronoBERT checkpoints it uses. It took about 45 minutes on 4 CPU cores,
including downloads. Outputs go to
`reports/full-design/`.

```bash
make full-design
```

Figure, sub-period table and basis-point magnitudes for TF-IDF, revival and novelty,
from the saved results (needs matplotlib):

```bash
python scripts/report_extras.py
```

Tests (full suite, needs `make setup`, which installs torch):

```bash
make setup
```

```bash
make test
```

Two tests in `fomc_phrases/tests/` (`test_controls.py::test_every_pattern_is_used_and_known_decisions_hold`,
`test_merge.py::test_real_statements_are_dated_on_release`) need the original local
statement files, which were not retained. They fail on a clean checkout and are not
part of `make test`.

`make setup` creates `.venv` with uv on Python 3.12 and installs the project and its
dev tools. Requires Python 3.11+; override with `make setup PYTHON=3.13`.

FOMC-specific tests only, with the light requirements and `pytest`:

```bash
PYTHONPATH=src:fomc_phrases/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q tests/test_fomc_staging.py tests/test_fomc_baseline.py fomc_phrases/tests/test_pit_sensitivity.py
```

## Press-conference timings

`scripts/build_press_conferences.py` times every sentence of the FOMC press conferences and
labels its speaker. It matches the Board's transcripts to speech recognised in the Board's
recordings. In December 2026 it timed 95 of 97
conferences (April 2011 to December 2026). It left out 14 June 2023, whose page serves the
recording of 26 July 2023, and the emergency call of 15 March 2020, whose audio is too poor.
Times are seconds from the Chair's first word, not clock times.

```bash
python -m pip install faster-whisper    # also needs ffmpeg and pdftotext
```

```bash
python scripts/build_press_conferences.py
```

[Three tests](reports/press-conference-tests/README.md) ask whether futures prices move with the Chair's words,
minute by minute. The rules, scores and code are here. The results are withheld until the price
data provider permits publication.

## Data, licences and attribution

No raw source file is committed. The repository holds derived values and short
text fragments only.

| Source | What is in this repo | Terms |
|---|---|---|
| FOMC statements, Federal Reserve Board | phrase n-grams, removed boilerplate lines, per-statement measures | Board website: "information on Board's website is in the public domain and may be copied and distributed without permission. Please cite to the Board as the source." |
| `vtasca/fed-statement-scraping` (post-2000 statement text, pinned commit) | nothing; downloaded at run time to the git-ignored `data/` | the repository states no licence; the text it holds is Board public-domain text |
| FOMC press conference transcripts and recordings, Federal Reserve Board | nothing; downloaded at run time to the git-ignored `data/` | as for the statements |
| World Central Banks and Trillion Dollar Words, labelled sentences | scores for the Chair's sentences from models trained on them; no labelled sentence | CC BY-NC-SA 4.0 and CC BY-NC 4.0 |
| CME futures quotes, Databento | nothing | internal use only |
| FRASER, Federal Reserve Bank of St. Louis (1994–1999 statements) | URLs, sizes and SHA-256 in `download_log.csv`; fragments as above | free for non-commercial use with attribution. Source: FRASER, Federal Reserve Bank of St. Louis |
| USMPD, Federal Reserve Bank of San Francisco | point-in-time GSS `target`/`path` factors per event (derived; no raw futures quotes) | reproduction allowed if not for private gain and credited to the FRBSF. Source: Acosta, Ajello, Bauer, Loria & Miranda-Agrippino (2025), FRBSF Working Paper 2025-30 |

The code is under the [MIT licence](LICENSE). Data and text keep their sources' terms, above.

## Repository

| Path | Contents |
|---|---|
| `src/pit_text/` | point-in-time harness: as-of store, expanding-window ridge, TF-IDF/LDA/ChronoBERT featurisers, leakage probes. Manual: [docs/harness.md](docs/harness.md) |
| `fomc_phrases/` | phrase novelty and revival measures and decision controls for FOMC statements ([README](fomc_phrases/README.md)) |
| `scripts/` | FOMC staging, baseline runner, design audit, press-conference timings and tests |
| `reports/full-design/` | the primary design, all six measures |
| `reports/fomc-baseline-replacement/` | TF-IDF and phrase measures, primary and post-hoc designs |
| `reports/design-audit/` | what the measures can read, power, and later windows (post hoc) |
| `reports/press-conference-tests/` | press-conference tests: rules, scores and checks; results withheld |
| `docs/note.md` | one-page research note |
| `docs/forward-test.md` | the active forward test on 2027–2028 meetings |
| `config_fomc.yaml` | the design (see [Timeline](#timeline)) |
