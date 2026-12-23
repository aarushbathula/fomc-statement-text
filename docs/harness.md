# The pit_text package

`src/pit_text/` runs the forecasts in the [README](../README.md). At each event it uses only what was
public before that event. This page explains how the code enforces that, and how to run the package on
this data or your own. Paths are relative to the repository root.

One of the text measures comes from ChronoBERT, a family of language models that each stop learning at
a given date (He, Lv, Manela & Wu 2025).

## Run the FOMC design

```bash
python scripts/stage_fomc_inputs.py
```

```bash
pit-text first-test --config config_fomc.yaml
```

The first command rebuilds the cleaned text and writes the inputs under `data/fomc/`. It takes the
GSS factors, decision controls and phrase measures from `fomc_phrases/outputs/`. (`pit-text
fomc-ingest` does the same from a full local run of `fomc_phrases/`.)

The second command makes the forecasts. In `config_fomc.yaml`, `path` is the primary outcome,
`abs_path` is the secondary one, and 48 meetings are used for training before the first forecast.
`revival` and `novelty` are the phrase measures, each minus its trailing mean. Each gain comes with a
block-bootstrap 95% interval (`gain_lo`, `gain_hi`) and a Clark–West statistic (`cw_t`, `cw_p`).

`config_fomc.yaml` is kept byte for byte as committed, so its comments use the package's earlier
command names. Its header says the design was fixed before any result was seen. That is wrong: the
[README timeline](../README.md#timeline) is right.

Two inputs are not point in time. The guidance codes and cleaning rules were written with the whole
sample in view, and they affect every row of the table, including decision-only. The phrase
lemmatiser checks words against the vocabulary of the full corpus.

## The rule against lookahead

> For an event at datetime `t`, nothing that shapes the output at `t` may depend on
> information with `available_at >= t`.

A model fitted on the whole sample has seen the future, and its forecasts look better than they are.
The rule covers everything that is fitted or chosen: model checkpoints, labels, vocabularies, idf
weights, topics, PCA bases, scalers, ridge penalties and coefficients. The code enforces it:

| Mechanism | Where | What it stops |
|---|---|---|
| Every record has `available_at`, separate from `period` | `schemas.py` | Dating minutes by the meeting, although they come out weeks later |
| Records are private to `Store`; the read path is `store.asof(t)` | `asof.py` | Reading the full sample |
| `AsOf(t)` filters to `available_at < t`, raises `LookaheadError` on direct access to anything later | `asof.py` | Future documents, labels |
| Fitted objects are wrapped in `Fitted`; `fitted.at(t_use)` raises if `t_use < fit_asof` | `asof.py` | A vocabulary/model fit in 2020 applied to a 2018 event |
| `select_vintage(t)`: cutoff **strictly before** the UTC date of `t` | `vintages.py` | A checkpoint that may contain same-day text |
| Hyperparameters chosen by time-series CV inside each window | `models/expanding.py` | Full-sample tuning |
| Labels become available `label_lag_hours` after the event | `ingest/surprises.py` | Training on a surprise before its window closed |
| Hypothesis property tests: rewrite all data dated ≥ t, outputs before t are identical bit for bit | `tests/` | Later edits that break any of the above |

### The event's own inputs

The statement released at `t` and the decision controls are dated `t`, not before it. They are what is
being measured, so they are allowed. `Store.event_inputs(event)` passes them to a pipeline fitted only
on data from before `t`. They are never used for fitting at `t`, and the `Example` type has no label
field. The path surprise at `t` is read only after the run, by `Store.realised_for_evaluation()`, for
scoring.

A document belongs to an event if its type is in `events.input_doc_types`, it has the same local
meeting date, and it was public no later than the event time plus `events.input_tolerance_minutes`.
Check that your surprise timestamps and release times satisfy this.

### The decision controls

By default the decision is the actual rate change plus the stance change
(`first_test.decision_columns: [rate_change_bps]`, `decision_categoricals: stance_change`), read from
the surprise CSV. The `target` surprise is not used. The path factor is orthogonal to it by
construction, so it could not explain anything.

The package logs a warning when a decision column has |corr| < 0.05 with the dependent variable in a
training window, or is constant there. The flags for each window are in the `params` column of the
predictions file. Rare stance changes set off this warning in early windows, as expected.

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

[Reproduce](reproduce.md#tests) describes `make setup`. `make lint` runs ruff through `uvx`, so ruff is not a
project dependency.

## Commands

Run these from the repository root, with the virtual environment active (or as `.venv/bin/pit-text`).

| Command | What it does |
|---|---|
| `pit-text refresh-vintages` | Query the Hub for `manelalab` ChronoBERT checkpoints, cache to `data/interim/vintage_registry.json` |
| `pit-text ingest` | `data/raw/*` → `data/fomc/processed/documents.parquet` |
| `pit-text first-test` | Expanding-window test; writes `data/fomc/processed/first_test.csv` |
| `pit-text probes [--vintage REPO ...] [--all] [--mode l2r\|single]` | Contrastive leakage probes; default is the 1999 checkpoint only |
| `pit-text smoke [--with-unconstrained]` | End-to-end on synthetic data with the 1999 checkpoint |

## Using your own data

### Documents

Put documents in `data/raw/`, named

```
YYYY-MM-DD_<doc_type>[_anything].<txt|html|pdf>
```

with the local meeting date and `doc_type` one of `statement`, `minutes`, `other`.
`available_at` defaults to the date plus `ingest.release_defaults` in the config. Set
exact release times per file in `data/raw/manifest.csv`:

```
filename,available_at
2019-01-30_statement.txt,2019-01-30T14:00:00-05:00
```

Times without an offset are read in the config's `timezone`. If you are unsure, choose a later time. A
late `available_at` loses data; an early one lets the model see the future. The default for minutes is
14 days after the meeting, but FOMC minutes have come out three weeks after it since 2005, so set their
times in the manifest. Text extraction is basic and does not remove page furniture or tables.

### Surprises

Put surprises in `data/fomc/surprises.csv` (`paths.surprises` in the config):

```
event_datetime,target,path,rate_change_bps,stance_change
2019-01-30T14:00:00-05:00,-3.1,1.7,0,looser
```

- `event_datetime`, `target` and `path` are always required. `target` and `path` must be finite numbers.
  Timestamps without an offset are read in the config's `timezone`.
- `rate_change_bps` and `stance_change` are required by the default config. You can add any other
  numeric column to `decision_columns`.
- `stance_change` must be one of the levels in `first_test.decision_categoricals`: `none`, `tighter`,
  `looser` or `ambiguous` in `config_fomc.yaml`, where the first is the reference level. The config
  fixes the levels, so the dummy columns do not depend on the sample. An unlisted value is an error.
  Code this column yourself from the statement; nothing here derives it.
- The secondary test also needs `abs_path`, `abs_rate_change_bps` and `guidance_change`. The `phrases`
  section needs `data/fomc/phrases.csv`. Remove those two config sections to run without them.

### Run

Run `pit-text ingest`, then `pit-text first-test`. Each ChronoBERT checkpoint is downloaded on first use
(about 600 MB each). Embeddings are cached in `data/fomc/processed/embeddings/` under
`(doc_id, vintage, pooling, chunk config)` and are not computed twice.

## What the first test reports

For each text measure, the table gives the out-of-sample R² for the path surprise from the decision
alone, the R² from the decision plus the text, and the gain. R² is relative to the expanding
historical mean.

| measure | text features | point-in-time? |
|---|---|---|
| `chrono` | ChronoBERT (vintage selected per event) → PCA fit on past docs | yes |
| `tfidf` | vocab + idf + SVD fit on past docs | yes |
| `lda` | dictionary + topics fit on past docs | yes |
| `unconstrained[CONTAMINATED]` | same as `chrono` with a modern encoder (`unconstrained.model`) | **no**, benchmark only |

The gap between `unconstrained[CONTAMINATED]` and `chrono` estimates what lookahead adds. The regression
is ridge, with the penalty chosen in each window. To change it, edit `RegressionSpec.make_model` in
`analysis/first_test.py`.

## Leakage probes

A checkpoint that stops in 2010 should not know who became Chair in 2018. Each probe asks a model to
choose between possible answers to a question like that. If an early checkpoint gives the right answer more often
than chance, later text may have leaked into it.

`pit-text probes --all` scores every probe in `probes.yaml` against every vintage. A probe has the fields
`id`, `template` (with one `{}`), `candidates`, `answer` and `fact_date`. The files go to
`data/fomc/processed/`. Without `--all`, their names end in `_selected`.

| File | Content |
|---|---|
| `leakage_probes.csv` | long: one row per vintage × probe, raw and prior-adjusted P(true), ranks, token counts, flag |
| `leakage_probes_matrix.csv` | vintage × probe, prior-adjusted P(true \| candidates) |
| `leakage_probes_matrix_raw.csv` | vintage × probe, raw P(true \| candidates) |
| `leakage_probes_signature.csv` | per probe: mean P(true) in vintages before vs after the fact |

The scoring method (`--mode`, prior adjustment) is described in the docstring of
`src/pit_text/leakage/probes.py`.

## Synthetic data

`pit-text smoke` runs on made-up data, to check that the code works. That data lives only under
`data/smoke/`, in files prefixed `SYNTHETIC_`, with a marker on the first line of every text and
`synthetic=True` on every record. A `Store` refuses to mix synthetic and real records, and outputs
inherit the prefix.

Git ignores the contents of `data/`, the virtual environment and the caches.
