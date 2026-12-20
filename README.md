# fomc-statement-text

**Result.** At 166 scheduled FOMC meetings (2006–2026), adding a representation of the
statement text to a ridge forecast built on the policy decision did not lower
out-of-sample error for the GSS path surprise. None of the six primary intervals lies
above zero, and the primary design rules out, at 95%, an R² gain above 8.4 points for
TF-IDF, 3.6 for phrase novelty and 1.9 for phrase revival. **Scope:** the text
measures tested are TF-IDF, phrase revival and phrase novelty. **No language model
(ChronoBERT or other) is in this result**, although the harness (`pit_rbi`) is built
around point-in-time language models. The surprise is the
Gürkaynak–Sack–Swanson path factor built from **fed funds and Eurodollar/SOFR futures**
in the San Francisco Fed's USMPD, not from OIS.

One-page note: [docs/note.md](docs/note.md). Harness manual: [docs/pit_rbi.md](docs/pit_rbi.md).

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
| Controls (primary) | signed: rate change (bp) + stance change (none / tighter / looser / ambiguous). Absolute: \|rate change\| + guidance-change indicator. How these were made: [Controls](#controls-how-the-codes-were-made) |
| TF-IDF | ≤ 5,000 terms, min_df 2, 8 SVD components, refit each window |
| Revival | shares of n-grams returning after 1–4, 5–12, 13+ statements of absence, each minus its trailing mean |
| Novelty | new n-gram share and TF-IDF dissimilarity to the previous scheduled statement, each minus its trailing mean |
| Interval | 95%, circular moving-block bootstrap of the paired forecast errors, 5,000 draws, block 8, seed 0; models not refit |

### Surprise series

`path` is the Gürkaynak, Sack & Swanson (2005) path factor computed from the five
futures surprises in the San Francisco Fed's U.S. Monetary Policy Event-Study
Database (USMPD; Acosta, Ajello, Bauer, Loria & Miranda-Agrippino 2025, FRBSF WP
2025-30), `Statements` sheet: MP1 and MP2 (fed funds futures, current and next
meeting) and ED2–ED4 (second to fourth quarterly Eurodollar futures, SOFR futures in
later years per USMPD). It is not OIS-based. The rotation is
re-estimated **point in time**: each event's factor uses loadings fitted only on
earlier events ([`src/pit_rbi/ingest/gss.py`](src/pit_rbi/ingest/gss.py)), so it
differs from the published full-sample factor. The 2000–2026 values used here are
the `target`/`path` columns of
[`fomc_phrases/outputs/merged_fomc.csv`](fomc_phrases/outputs/merged_fomc.csv). The
USMPD workbook they were computed from was not retained, so they cannot be rebuilt
from this repository alone.

### Was the design fixed before the results?

What git shows:

| Event | Commit | Date (UTC) |
|---|---|---|
| `config_fomc.yaml` first committed | `114dab29e5ba4ca6a7260c49aac0006f3226da60` | 2026-12-02 02:06:57 |
| First commit with results (`reports/`, `summary.csv`, `event_predictions.csv`) | `7b0afa36ecdc362552bc1a5e3af125f1fce0e734` | 2026-12-02 02:20:39 |

- `114dab2` is an ancestor of `7b0afa3`. No later commit changes `config_fomc.yaml`.
  SHA-256 of the file: `f2a6a94294b66c9f041e741b2a63371d3e376fab145074a10e80ba8f4b85d262`.
- GitHub's server-side record, for the original private repository this one was
  copied from: it was created at 02:07:11 and `main` (with the config) was pushed at
  02:07:17. Results first reached GitHub in its pull request 1, opened at 09:31:22.
  That record is not visible from this repository.
- This repository's history was rewritten on 20 December 2026 to replace a personal
  email address in commit metadata and drop private session links and
  co-author trailers from commit messages. Contents, commit dates and order are unchanged; commit IDs are new, and
  the ones above are the rewritten IDs.

What git does not show: that no result was seen before 02:06:57. Commit dates are set
on the author's machine. The config commit and the controls commit have the same
timestamp to the second, which fits a batch of local work committed together. The
harness had existed since 16 November, and an earlier local run on now-lost text
snapshots is referred to under Limits. So the defensible claim is narrower: **the
config was committed before any result was committed and has not changed since.**

## Results

### Primary design (as committed in `config_fomc.yaml`)

| Target | Text | R² decision | R² decision+text | ΔR² | 95% CI |
|---|---|---:|---:|---:|---:|
| path (primary) | TF-IDF | 0.111 | 0.127 | +0.016 | [−0.041, 0.084] |
| path (primary) | Revival | 0.111 | 0.089 | −0.022 | [−0.074, 0.019] |
| path (primary) | Novelty | 0.111 | 0.115 | +0.005 | [−0.027, 0.036] |
| abs_path | TF-IDF | 0.140 | 0.155 | +0.015 | [−0.046, 0.089] |
| abs_path | Revival | 0.140 | 0.108 | **−0.032** | **[−0.073, −0.001]** |
| abs_path | Novelty | 0.140 | 0.117 | **−0.023** | **[−0.051, −0.003]** |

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

An earlier version of this repository reported one sensitivity that changed both
things at once (commit `a78da72`). It is replaced by (a) and (b). Its numbers equal
(a) for TF-IDF and are within 0.002 of (a) for the phrase point estimates, so
nearly all of the difference between it and the primary design came from dropping
the controls, not from the point-in-time rebuild.

Sources: [`summary.csv`](reports/fomc-baseline-replacement/summary.csv) (full
precision, `post_hoc` column), [`event_predictions.csv`](reports/fomc-baseline-replacement/event_predictions.csv)
(per event), [report](reports/fomc-baseline-replacement/fomc-baseline-report.md).

## What this shows

- **No interval lies above zero**, in any design or target. No cell shows text
  lowering forecast error.
- **The primary design bounds the gain.** At 95%, ΔR² above 0.084 (TF-IDF), 0.036
  (novelty) or 0.019 (revival) is excluded for the signed path surprise. Against a
  decision-only R² of 0.111, the TF-IDF bound is not small: it does not exclude a gain
  of three-quarters of what the decision explains.
- **Two phrase measures make the absolute-path forecast worse.** In the primary
  design, revival (−3.2 points) and novelty (−2.3 points) have 95% intervals entirely
  below zero. The same holds when the phrase measures are rebuilt point in time (b).
  It does not hold without the hand-coded controls (a). These intervals end close
  to zero (−0.001, −0.003), and with a Bonferroni adjustment over the six primary
  cells (99.2% intervals: [−0.093, 0.008] and [−0.063, 0.002]) they include zero.
- **Multiplicity.** 3 text measures × 2 targets × 3 designs = 18 cells (16 distinct;
  TF-IDF repeats in (b)). No interval is adjusted for multiple comparisons except
  where stated above.

## What it does not show

- **That the text carries no information.** Gains below the bounds above are not
  excluded. The TF-IDF interval spans −4 to +8 points.
- **Anything about language models.** None was used.
- **Text value beyond what the stance codes capture, in a clean point-in-time sense.**
  See the next section.
- **Other targets, horizons or model classes.** Only the GSS path factor, at the
  USMPD announcement window, with linear ridge.

## Controls: how the codes were made

Built by [`fomc_phrases/src/fomc_phrases/controls.py`](fomc_phrases/src/fomc_phrases/controls.py),
added in commit `6baa394` (dated 2026-12-02 02:06:57, same second as the config).

| Control | How it is made | Information used |
|---|---|---|
| `rate_change_bps` | regex on the statement's announced target, differenced from the previous statement and checked against the stated move | that statement and earlier statements |
| `guidance_regime` → `guidance_change` | the statement is matched to one of 61 hand-written regex patterns, which define guidance "regimes"; `guidance_change` = 1 when the regime differs from the previous statement's | that statement and earlier ones; **but the patterns were written with all statements through 2026 in view** |
| `stance_change` | for each of the 66 regime changes, a hand-assigned direction (tighter / looser / ambiguous) with a one-line note, in [`guidance_transitions.csv`](fomc_phrases/data/manual/guidance_transitions.csv) | the notes cite only the wording of that statement against the previous one and the same-day rate decision |

What this means for the primary design:

1. **Hindsight in the regime boundaries is certain.** The pattern set, and so the
   dates when `guidance_change` = 1, was chosen knowing every later statement.
2. **Exposure to outcomes cannot be ruled out from the repository.** The commit that
   adds the codes also adds `merged_fomc.csv`, which joins the codes to the surprise
   series. Git cannot show that the directions were assigned before the surprises were
   in view.
3. **The codes were drafted by both the author and an LLM, in two passes.** The
   commit that adds them carries no AI co-author trailer, so the repository alone
   does not show this; it is the author's account. Whether the surprises were in
   view during either pass was not recorded.

So the primary design is **not certified free of lookahead in its controls**. The
controls are also built from the same statement text whose added value is being
measured, so the primary ΔR² is text value beyond this coding. Design (a) removes the
codes entirely. It lowers decision-only R² from 0.111 to 0.068 (signed) and from
0.140 to 0.080 (absolute), and it does not change the headline: no interval above
zero.

## Limits

1. **Replacement text.** The original statement snapshots were lost. Text is
   rebuilt from a pinned public source, and 56 dates differ in character count from
   the original cleaning audit. The saved phrase measures, controls and surprises were
   not rebuilt, so in the primary design they may not exactly describe the text that
   TF-IDF sees.
2. **Not fully point in time.** Cleaning rules and guidance patterns are
   retrospective. The primary-design lemmatiser uses the full-corpus vocabulary
   (removed in (b)). TF-IDF/SVD is fit on the full outer window before the inner CV
   split.
3. **Timing.** USMPD timestamps are assumed to be statement release times. This was
   not verified.
4. **Bootstrap scope.** Intervals are conditional on the fitted forecasts and a block
   length of 8. The Clark–West p-values in `summary.csv` use an iid standard error
   and are not the reported inference.

## Reproduce

Python 3.12, from a clean checkout, CPU only, no model weights. Needs network access
to `raw.githubusercontent.com` and `fraser.stlouisfed.org` on the first run.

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
from a clean checkout reproduces every reported digit. Full-precision values can
differ in the last bits (≤ 2e-15) across Python patch versions. Provenance:
[`scripts/FOMC_STAGING.md`](scripts/FOMC_STAGING.md).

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

FOMC-specific tests only, with the light requirements:

```bash
PYTHONPATH=src:fomc_phrases/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q tests/test_fomc_staging.py tests/test_fomc_baseline.py fomc_phrases/tests/test_pit_sensitivity.py
```

## Data, licences and attribution

No raw source file is committed. The repository holds derived values and short
text fragments only.

| Source | What is in this repo | Terms |
|---|---|---|
| FOMC statements, Federal Reserve Board | phrase n-grams, removed boilerplate lines, per-statement measures | Board website: "information on Board's website is in the public domain and may be copied and distributed without permission. Please cite to the Board as the source." |
| `vtasca/fed-statement-scraping` (post-2000 statement text, pinned commit) | nothing; downloaded at run time to the git-ignored `data/` | the repository states no licence; the text it holds is Board public-domain text |
| FRASER, Federal Reserve Bank of St. Louis (1994–1999 statements) | URLs, sizes and SHA-256 in `download_log.csv`; fragments as above | free for non-commercial use with attribution. Source: FRASER, Federal Reserve Bank of St. Louis |
| USMPD, Federal Reserve Bank of San Francisco | point-in-time GSS `target`/`path` factors per event (derived; no raw futures quotes) | reproduction allowed if not for private gain and credited to the FRBSF. Source: Acosta, Ajello, Bauer, Loria & Miranda-Agrippino (2025), FRBSF Working Paper 2025-30 |

The code is under the [MIT licence](LICENSE). Data and text keep their sources' terms, above.

## AI use

Code, configuration and documents in this repository were written with AI coding
assistants throughout, so any commit may
be partly AI-written, whoever it names. Qualia (commits authored by
`Qualia <noreply@quadrillion.io>`) produced the baseline runner and the first results.
The stance codes were drafted by the author and an LLM in two passes (see Controls).
The research question, design choices and the final text are the author's
responsibility. No language model is used in the measurement or the forecasts.

## Repository

| Path | Contents |
|---|---|
| `src/pit_rbi/` | point-in-time harness: as-of store, expanding-window ridge, TF-IDF/LDA/ChronoBERT featurisers, leakage probes. Manual: [docs/pit_rbi.md](docs/pit_rbi.md) |
| `fomc_phrases/` | phrase novelty and revival measures and decision controls for FOMC statements ([README](fomc_phrases/README.md)) |
| `scripts/` | FOMC staging and baseline runner |
| `reports/fomc-baseline-replacement/` | the result above |
| `docs/note.md` | one-page research note |
| `config_fomc.yaml`, `config.yaml` | FOMC and RBI designs |

The RBI pipeline has no RBI data yet, so it has no result.
