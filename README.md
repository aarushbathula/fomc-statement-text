# pit-llms-cb-comms

Point-in-time text measures of central bank communication, tested against
high-frequency monetary policy surprises. The code lives in the `pit_rbi` package
(`src/pit_rbi/`) and the `fomc_phrases/` subproject.

The one finished result is for the Federal Reserve. The RBI pipeline the package
was built for has no real data in it yet (see [the package section](#the-pit_rbi-package)).

## The FOMC question

**Does the text of a scheduled FOMC statement help predict the market's reaction
to it, out of sample, beyond what the rate decision already tells you?**

The reaction is the Gürkaynak–Sack–Swanson (GSS) `path` surprise: the part of the
announcement-window move in rates not explained by the change in the current
target. Each text measure is compared against a ridge regression on decision
controls alone, in an expanding window, on the same events.

**Answer on this sample: no evidence that it does.** This is an exploratory null
result, not a demonstration that statement text carries no information.

### Headline: signed path surprise (primary outcome)

166 out-of-sample scheduled meetings, 2006-01-31 to 2026-10-28, after a 48-meeting
warm-up. R² is relative to the expanding historical-mean forecast. ΔR² is
decision + text minus decision-only on the same events. Intervals are 95% circular
moving-block bootstrap (5,000 resamples, block length 8 meetings) on the fixed
paired prediction errors.

| Design | Text measure | Decision-only R² | Decision + text R² | ΔR² | 95% interval |
|---|---|---:|---:|---:|---:|
| Original | TF-IDF | 0.111 | 0.127 | 0.016 | [−0.041, 0.084] |
| Original | Revival | 0.111 | 0.089 | −0.022 | [−0.074, 0.019] |
| Original | Novelty | 0.111 | 0.115 | 0.005 | [−0.027, 0.036] |
| Mechanical sensitivity | TF-IDF | 0.068 | 0.042 | −0.026 | [−0.101, 0.046] |
| Mechanical sensitivity | Revival | 0.068 | 0.016 | −0.052 | [−0.141, 0.020] |
| Mechanical sensitivity | Novelty | 0.068 | 0.046 | −0.022 | [−0.077, 0.020] |

All six intervals include zero.

- **Original** uses the design fixed in `config_fomc.yaml` before any result was
  seen: rate change plus a hand-coded stance-change category, and the saved phrase
  measures.
- **Mechanical sensitivity** drops the hand-coded controls (rate change only) and
  rebuilds the phrase measures from current and earlier statement text only. It
  changes controls and phrase construction together, so it does not isolate either.
- **Revival** is the share of a statement's n-grams that come back after being
  absent from at least one earlier scheduled statement (three dormancy bins,
  each centred on its trailing mean); **novelty** is the new-phrase share plus TF-IDF dissimilarity to the
  previous scheduled statement. Both come from `fomc_phrases/`.

On the secondary outcome, absolute path, no measure has an interval above zero. In
the original design revival (ΔR² −0.032, [−0.073, −0.001]) and novelty (−0.023,
[−0.051, −0.003]) make forecasts slightly worse. TF-IDF's Clark–West p-value is
below 0.05 on both outcomes in the original design, but that test uses an
approximate iid standard error and is not the interval reported above.

Full report: [`reports/fomc-baseline-replacement/fomc-baseline-report.md`](reports/fomc-baseline-replacement/fomc-baseline-report.md).
Full-precision numbers: [`summary.csv`](reports/fomc-baseline-replacement/summary.csv);
per-event forecasts: [`event_predictions.csv`](reports/fomc-baseline-replacement/event_predictions.csv).

### Limits

- **Replacement text.** The original raw and cleaned statement snapshots were not
  kept. Text is rebuilt from a pinned public source; 56 dates differ in character
  totals in the cleaning audit. The saved phrase measures, controls and surprises
  are unchanged, so the saved phrase values need not exactly describe the rebuilt
  text. This is not a byte-identical reproduction.
- **No language model in this result.** It is the no-weights baseline (TF-IDF and
  phrase measures). The ChronoBERT measure the package is built around has not
  been run on the FOMC sample in any committed result.
- **Not fully point-in-time.** Guidance codes and cleaning rules were written with
  the whole sample in view. In the original design the phrase lemmatiser checks
  words against the full-corpus vocabulary. Inner cross-validation refits the
  scaler per fold but fits TF-IDF/SVD on the full outer training window.
- **Timing.** USMPD timestamps are taken as statement release times; the release
  minute is not independently verified.
- **Small sample, several tests.** 166 events, two outcomes, three measures, two
  designs. The intervals are conditional on the saved prediction sequence and the
  block length.

### Reproduce

Python 3.12, from the repository root:

```bash
python -m pip install -r requirements-fomc-baseline.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_fomc_baseline.py
```

Runs on CPU and downloads no model weights. The first run needs network access to
fetch the pinned public statement and FRASER text; downloads are checksum-verified,
and an unavailable source or a mismatched checksum stops the run.
`python scripts/stage_fomc_inputs.py` stages inputs alone.

Outputs go to `reports/fomc-baseline-replacement/`: event-level predictions,
summary, dropped events, `staging_manifest.json` (sources, versions, checksums,
date-level discrepancies, exclusions) and `run_manifest.json` (runtime versions
and checksums). Input provenance: [`scripts/FOMC_STAGING.md`](scripts/FOMC_STAGING.md).

Sample: 227 post-2000 statements in the saved snapshot; 13 unscheduled statements
excluded; 214 scheduled matched events; the first 48 are warm-up. Details in the
report.

Tests for this path:

```bash
PYTHONPATH=src:fomc_phrases/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q tests/test_fomc_staging.py tests/test_fomc_baseline.py fomc_phrases/tests/test_pit_sensitivity.py
```

### Original FOMC harness command

```bash
pit-rbi fomc-ingest
```

```bash
pit-rbi first-test --config config_fomc.yaml
```

`fomc-ingest` reads the `fomc_phrases/` subproject's outputs (scheduled statements,
point-in-time GSS factors, decision controls, phrase measures) and writes the harness
inputs under `data/fomc/`. `config_fomc.yaml` holds the design, fixed before any result
was seen: `path` is the primary outcome, `abs_path` secondary, 48 training meetings
before the first prediction. Two extra measures, `revival` and `novelty`, are the
era-normalised phrase measures. Each gain comes with a block-bootstrap 95% interval
(`gain_lo`, `gain_hi`) and a Clark-West statistic (`cw_t`, `cw_p`).

Known non-point-in-time pieces: the guidance codes and cleaning rules were written with
the whole sample in view, and the phrase lemmatiser checks words against the full
corpus vocabulary. The first two reach every row of the table, including decision-only.

## Thesis

This repository is the working base for a thesis. Scope, questions and timeline
are not yet written down here.

<!-- Add the thesis question, how it builds on the FOMC result above, and what
     still has to run (e.g. the ChronoBERT measure, RBI data) once decided. -->

## The pit_rbi package

Point-in-time text measurement of RBI monetary policy communication, using
chronologically consistent language models (ChronoBERT; He, Lv, Manela & Wu 2025).
Text measures are built to be linked to high-frequency monetary policy surprises
for India (OIS target/path shocks).

For RBI this is still a **skeleton**: interfaces, the lookahead guard, tests, and a
smoke test on synthetic data. There is no RBI data in the repo and no RBI result
here means anything yet. The same harness runs the FOMC result above.

### The lookahead invariant

> For an event at datetime `t`, nothing that shapes the output at `t` may depend on
> information with `available_at >= t`.

That covers the model checkpoint, labels, vocabularies, idf weights, topics, PCA
bases, scalers, ridge penalties and coefficients. It is enforced in code:

| Mechanism | Where | What it stops |
|---|---|---|
| Every record has `available_at`, separate from `period` | `schemas.py` | Using minutes as of the meeting date (they are released ~14 days later) |
| Records are private to `Store`; the read path is `store.asof(t)` | `asof.py` | Reading the full sample by accident |
| `AsOf(t)` filters to `available_at < t`, raises `LookaheadError` on direct access to anything later | `asof.py` | Future documents, labels |
| Fitted objects are wrapped in `Fitted`; `fitted.at(t_use)` raises if `t_use < fit_asof` | `asof.py` | A vocabulary/model fit in 2020 applied to a 2018 event |
| `select_vintage(t)`: cutoff **strictly before** the UTC date of `t` | `vintages.py` | A checkpoint that may contain same-day text |
| Hyperparameters chosen by time-series CV inside each window | `models/expanding.py` | Full-sample tuning |
| Labels become available `label_lag_hours` after the event | `ingest/surprises.py` | Training on a surprise before its window closed |
| Hypothesis property tests: rewrite all data dated ≥ t, outputs before t are bit-identical | `tests/` | Regressions in any of the above |

#### The one exception, and two things for you to check

1. **The event's own inputs.** The statement released at `t` and the decision
   regressors (by default the `target` surprise) are dated `t`, not before it. They
   are what is being measured, so `Store.event_inputs(event)` hands them to a
   pipeline whose every parameter was fit before `t`. They are never used for
   fitting at `t`, and the `Example` type has no label field. The path surprise at
   `t` is only read after the run, by `Store.realised_for_evaluation()`, for scoring.
2. **"The rate decision" = actual policy-rate change + stance change** by default
   (`first_test.decision_columns: [rate_change_bps]`, `decision_categoricals:
   stance_change`), read from the surprise CSV. The `target` surprise is not used:
   the path factor is orthogonal to it by construction, so it would be an empty
   control. A warning is logged when any decision column has |corr| < 0.05 with
   the dependent variable on a training window (or is constant there); the
   per-window flags are in the `params` column of the predictions file. Rare
   stance changes will trip this in early windows; that is expected.
3. **Which documents belong to an event:** type in `events.input_doc_types`, same
   IST meeting date, and public no later than event time +
   `events.input_tolerance_minutes`. Check this matches how your surprise
   timestamps and release times line up.

### Setup

```bash
make setup
```

```bash
make test
```

```bash
make smoke
```

`make setup` creates `.venv` on the system Python 3.9 with access to the packages
already installed there (torch, transformers, pandas, scikit-learn) and installs
only what was missing (pyarrow, gensim, pydantic, typer, pytest, hypothesis).
**The spec target is Python 3.11+**; 3.9 is used so nothing already on this machine
is downloaded again. The code runs unchanged on 3.11+: `make setup
PYTHON=python3.13` builds a clean environment there (and downloads torch etc.).

`make lint` runs ruff through `uvx` (not a project dependency).

### Commands

Run from the repo root.

| Command | What it does |
|---|---|
| `pit-rbi refresh-vintages` | Query the Hub for `manelalab` ChronoBERT checkpoints, cache to `data/interim/vintage_registry.json` |
| `pit-rbi ingest` | `data/raw/*` → `data/processed/documents.parquet` |
| `pit-rbi first-test` | Expanding-window test; writes `data/processed/first_test.csv` |
| `pit-rbi probes [--vintage REPO ...] [--all] [--mode l2r\|single]` | Contrastive leakage probes; default is the 1999 checkpoint only |
| `pit-rbi smoke [--with-unconstrained]` | End-to-end on synthetic data with the 1999 checkpoint |

(`.venv/bin/pit-rbi`, or activate the venv first.)

### Dropping in real data

**RBI documents** go in `data/raw/`, named

```
YYYY-MM-DD_<doc_type>[_anything].<txt|html|pdf>
```

with the meeting/announcement date in IST and `doc_type` one of `statement`,
`minutes`, `governor_statement`, `other`. `available_at` defaults to the date plus
`ingest.release_defaults` in `config.yaml` (statement 10:00 IST same day; minutes
+14 days 17:00 IST). **These defaults are placeholders**: RBI announcement times
changed over the years. Set exact release times per file in
`data/raw/manifest.csv`:

```
filename,available_at
2019-02-07_statement.pdf,2019-02-07T11:45:00+05:30
```

(times without an offset are read as IST). If unsure, err late: a too-late
`available_at` loses data, a too-early one is lookahead. No scraping is implemented;
`ingest/rbi.py` has unverified URL patterns as comments only. Text extraction is
basic (no removal of page chrome or tables).

**Surprises** go in `data/surprises/surprises.csv`:

```
event_datetime,target,path,rate_change_bps,stance_change
2019-02-07T11:45:00+05:30,-3.1,1.7,-25,looser
```

`event_datetime`, `target`, `path` are always required; `rate_change_bps` and
`stance_change` are required by the default config. `stance_change` must be one
of the levels listed in `first_test.decision_categoricals` (default `none`,
`tighter`, `looser`; the first is the reference level). The levels are fixed in
config rather than read from the data, so the dummy columns do not depend on the
sample; an unlisted value is an error. You have to code `stance_change` yourself
from the stated stance; nothing here derives it. Timestamps without an offset are
read as IST. Any extra numeric column can be added to `decision_columns`. The reaction-function / information /
pure-shock decomposition is not wired in yet; add those columns and point
`first_test.target` at the one you want.

Then: `pit-rbi ingest`, `pit-rbi first-test`. Each vintage needed is downloaded on
first use (~600 MB each); embeddings are cached in
`data/processed/embeddings/` keyed by `(doc_id, vintage, pooling, chunk config)`
and never recomputed.

### What the first test reports

For each text measure, out-of-sample R² (vs the expanding historical mean) of the
path surprise on (a) decision regressors only and (b) decision + text, and the gain.

| measure | text features | point-in-time? |
|---|---|---|
| `chrono` | ChronoBERT (vintage selected per event) → PCA fit on past docs | yes |
| `tfidf` | vocab + idf + SVD fit on past docs | yes |
| `lda` | dictionary + topics fit on past docs | yes |
| `unconstrained[CONTAMINATED]` | same as `chrono` with a modern encoder (`unconstrained.model`) | **no**, benchmark only |

`chrono` minus `unconstrained[CONTAMINATED]` is the contamination estimate. The
regression is ridge with the penalty chosen per window; change it in
`analysis/first_test.py` (`RegressionSpec.make_model`).

### Things found while building this

- **Checkpoint names** match the expected pattern: 26 yearly repos,
  `manelalab/chrono-bert-v1-19991231` … `-20241231`. `chrono-gpt-*` repos in the
  same org are ignored by the regex.
- **Max length:** the checkpoints declare 8,192 tokens, not 1,024. That figure is
  inherited from the ModernBERT architecture config and is likely architectural,
  not the sequence length ChronoBERT was pretrained with (check the paper before
  going above 1,024). The default window stays 1,024 (`chunking.window`).
- **The tokenizer is not point-in-time.** All vintages ship the same tokenizer
  file, and its vocabulary was fit on modern text: " Obama", " Biden", " COVID" and
  " Brexit" are single tokens in the 1999 checkpoint. Only word-piece boundaries
  are affected (the token embeddings were trained on pre-cutoff text), but it is a
  channel the checkpoint cutoff does not close.
- **Leakage probes: no sign of leakage, but the test cannot yet certify its
  absence.** See the next section.
- **Unconstrained benchmark:** off in `make smoke`; `pit-rbi smoke
  --with-unconstrained` runs it. Done once with the real
  `answerdotai/ModernBERT-base` on the synthetic data: it runs end to end and its
  row is labelled `unconstrained[CONTAMINATED]`, `point_in_time=False`.

### Leakage probes: method and what the 26-vintage run showed

`pit-rbi probes --all` scores every probe in `probes.yaml` (fields: `id`,
`template` with one `{}`, `candidates`, `answer`, `fact_date`) against every
vintage and writes, under `data/processed/`:

| File | Content |
|---|---|
| `leakage_probes.csv` | long: one row per vintage × probe, raw and prior-adjusted P(true), ranks, token counts, flag |
| `leakage_probes_matrix.csv` | vintage × probe, prior-adjusted P(true \| candidates) |
| `leakage_probes_matrix_raw.csv` | vintage × probe, raw P(true \| candidates) |
| `leakage_probes_signature.csv` | per probe: mean P(true) in vintages before vs after the fact |

Scoring: each candidate is filled into the template and its tokens are scored by
masked log-likelihood; scores are soft-maxed over the candidate set. Two choices
beyond the plain "mask each answer token in turn":

- **`--mode l2r` (default)** masks answer token *i and those to its right* when
  scoring token *i* (chain rule). Plain pseudo-log-likelihood (`--mode single`)
  rewards multi-token names, because the last word-piece is near-certain once the
  first is visible.
- **Prior adjustment** (`p_true_adj`): subtracts each candidate's score in a
  content-free carrier sentence. Raw scores mostly rank candidates by how common
  and short the name is. Both versions are in the output.

**Tokenisation check.** Of the old top-1 probe answers, Clinton, Das, Obama, Trump,
Powell and Biden are one token; Greenspan, Rajan, Patel and Lehman two; Bernanke
and Malhotra three. Multi-token answers explain the old Greenspan failure (top-1
filling cannot produce it) but not Clinton, which is a single token and still
failed.

**Results (all 26 vintages, 12 controls + 13 dated facts, chance = 0.2):**

- **Controls do not pass.** The 1999 checkpoint ranks the true answer first on 3
  of 12 pre-1999 controls (Greenspan 0.89, Blair 0.83, Mandela 0.51) and is above
  chance on 4 of 12 with prior adjustment; 3 and 5 of 12 raw. No vintage ranks
  more than 4 of 12 first (adjusted) or 6 of 12 (raw). Control scores are also
  unstable across vintages (Greenspan is ≥ 0.4 through 2013 and ≈ 0 afterwards).
- **Where there is signal, it has the leakage-free shape.** Powell, Yellen, Rajan,
  Das and coronavirus sit at or below chance in vintages before the fact and rise
  only afterwards, typically with a lag of several years (Rajan, appointed 2013,
  first exceeds chance in the 2022 vintage).
- **The 34 flags are not credible evidence of leakage.** They are four probes:
  Biden (20 flags: high in every vintage from 2000 and *lower* after 2020, so a
  candidate-set artefact), Malhotra (9) and Patel (4) (erratic across adjacent
  vintages, rare multi-token names where the prior adjustment amplifies noise),
  and Obama once (0.501 in the 2007 vintage, when he was already a declared
  candidate).

So: nothing here contradicts the authors' cutoff claim, but with controls failing
this test has too little power to confirm it. Before relying on it: several
paraphrased templates per fact averaged together, more and better-matched
candidates, and controls that a 1999 model demonstrably knows.

### Layout

```
config.yaml  probes.yaml  Makefile  pyproject.toml
src/pit_rbi/
  asof.py            Store, AsOf, Fitted, LookaheadError  (start here)
  schemas.py         Document, Event, Surprise, Vintage, Example
  config.py          pydantic models for config.yaml
  vintages.py        Hub registry + strict selection
  chunking.py        token windows with overlap, chunk→doc mapping
  embed.py           encoder, parquet cache, EmbeddingFeaturizer (PIT PCA)
  baselines/         tfidf.py  lda.py  unconstrained.py
  models/expanding.py   harness, in-window CV, RidgeWindowModel, OOS R²
  leakage/probes.py
  analysis/first_test.py
  ingest/            rbi.py (stub)  surprises.py
  synthetic.py       smoke-test data generator
  cli.py
tests/
```

Additions to the planned layout: `config.py` (the pydantic config models),
`synthetic.py` (kept apart from ingest so fake data has one obvious home), and
`probes.yaml` at the root next to `config.yaml`.

**Synthetic data** lives only under `data/smoke/`, in files prefixed `SYNTHETIC_`,
with a marker on the first line of every text and `synthetic=True` on every record.
A `Store` refuses to mix synthetic and real records, and outputs inherit the prefix.

`data/` contents, the venv and caches are gitignored.
