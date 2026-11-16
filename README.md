# pit-rbi

Point-in-time text measurement of RBI monetary policy communication, using
chronologically consistent language models (ChronoBERT; He, Lv, Manela & Wu 2025).
Text measures are built to be linked to high-frequency monetary policy surprises
for India (OIS target/path shocks).

This is a **skeleton**: interfaces, the lookahead guard, tests, and a smoke test on
synthetic data. There is no real data in the repo and no result here means anything
yet.

## The lookahead invariant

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

### The one exception, and two things for you to check

1. **The event's own inputs.** The statement released at `t` and the decision
   regressors (by default the `target` surprise) are dated `t`, not before it. They
   are what is being measured, so `Store.event_inputs(event)` hands them to a
   pipeline whose every parameter was fit before `t`. They are never used for
   fitting at `t`, and the `Example` type has no label field. The path surprise at
   `t` is only read after the run, by `Store.realised_for_evaluation()`, for scoring.
2. **"The rate decision" = the `target` surprise** by default
   (`first_test.decision_columns`). If you mean the actual repo-rate change, add a
   numeric column (e.g. `rate_change_bps`) to the surprise CSV and list it there.
3. **Which documents belong to an event:** type in `events.input_doc_types`, same
   IST meeting date, and public no later than event time +
   `events.input_tolerance_minutes`. Check this matches how your surprise
   timestamps and release times line up.

## Setup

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

## Commands

Run from the repo root.

| Command | What it does |
|---|---|
| `pit-rbi refresh-vintages` | Query the Hub for `manelalab` ChronoBERT checkpoints, cache to `data/interim/vintage_registry.json` |
| `pit-rbi ingest` | `data/raw/*` → `data/processed/documents.parquet` |
| `pit-rbi first-test` | Expanding-window test; writes `data/processed/first_test.csv` |
| `pit-rbi probes [--vintage REPO ...] [--all]` | Leakage probes; default is the 1999 checkpoint only |
| `pit-rbi smoke` | End-to-end on synthetic data with the 1999 checkpoint |

(`.venv/bin/pit-rbi`, or activate the venv first.)

## Dropping in real data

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
event_datetime,target,path
2019-02-07T11:45:00+05:30,-3.1,1.7
```

Timestamps without an offset are read as IST. Extra numeric columns are kept and
can be used as decision regressors. The reaction-function / information /
pure-shock decomposition is not wired in yet; add those columns and point
`first_test.target` at the one you want.

Then: `pit-rbi ingest`, `pit-rbi first-test`. Each vintage needed is downloaded on
first use (~600 MB each); embeddings are cached in
`data/processed/embeddings/` keyed by `(doc_id, vintage, pooling, chunk config)`
and never recomputed.

## What the first test reports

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

## Things found while building this

- **Checkpoint names** match the expected pattern: 26 yearly repos,
  `manelalab/chrono-bert-v1-19991231` … `-20241231`. `chrono-gpt-*` repos in the
  same org are ignored by the regex.
- **Max length:** the checkpoints declare 8,192 tokens (ModernBERT), not 1,024. The
  default window stays 1,024 (`chunking.window`) and is validated against the
  checkpoint's limit.
- **Leakage probes have low power on early vintages.** The 1999 checkpoint passes
  general-knowledge controls (Paris, Soviet Union) but fails both 1990s name
  controls (Greenspan, Clinton), so "fails post-cutoff name probes" is weak
  evidence of cleanliness for it. Treat `pre_cutoff_acc` as the power of the test
  and write better controls before relying on the table. Probes are in
  `probes.yaml`; only the 1999 checkpoint has been run.
- **Smoke mode** disables the unconstrained benchmark to avoid a second ~600 MB
  download; that path is covered by unit tests with a fake encoder only.

## Layout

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

`data/` contents are gitignored. The repo is not yet under git.
