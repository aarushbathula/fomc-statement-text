# The pit_text package

Manual for the package in `src/pit_text/`. Paths are relative to the repository root.

Point-in-time text measurement for FOMC statements. Every fitted object, from
vocabularies to ridge coefficients, sees only what was public before each event. The
package can also embed statements with chronologically consistent language models
(ChronoBERT; He, Lv, Manela & Wu 2025). The [README](../README.md) reports both.

## The FOMC run

```bash
python scripts/stage_fomc_inputs.py
```

```bash
pit-text first-test --config config_fomc.yaml
```

The staging script rebuilds the cleaned text, takes the point-in-time GSS factors, decision
controls and phrase measures saved in `fomc_phrases/outputs/`, and writes the harness inputs
under `data/fomc/`. (`pit-text fomc-ingest` does the same from a full local run of `fomc_phrases/`.) `config_fomc.yaml` holds the design (committed after a first
run; see the README timeline): `path` is the primary outcome, `abs_path` secondary, 48 training meetings
before the first prediction. Two extra measures, `revival` and `novelty`, are the
era-normalised phrase measures. Each gain comes with a block-bootstrap 95% interval
(`gain_lo`, `gain_hi`) and a Clark-West statistic (`cw_t`, `cw_p`). The file is kept
byte for byte as committed, so its comments use the package's earlier command names, and its header still says
the design was fixed before any result was seen. It was not: the README timeline is right.

Known non-point-in-time pieces: the guidance codes and cleaning rules were written with
the whole sample in view, and the phrase lemmatiser checks words against the full
corpus vocabulary. The first two reach every row of the table, including decision-only.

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

### One exception and two checks

1. **The event's own inputs.** The statement released at `t` and the decision
   regressors are dated `t`, not before it. They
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
   local meeting date, and public no later than event time +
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

`make setup` is described in the README. `make lint` runs ruff through `uvx` (not a project dependency).

## Commands

Run from the repo root.

| Command | What it does |
|---|---|
| `pit-text refresh-vintages` | Query the Hub for `manelalab` ChronoBERT checkpoints, cache to `data/interim/vintage_registry.json` |
| `pit-text ingest` | `data/raw/*` → `data/fomc/processed/documents.parquet` |
| `pit-text first-test` | Expanding-window test; writes `data/fomc/processed/first_test.csv` |
| `pit-text probes [--vintage REPO ...] [--all] [--mode l2r\|single]` | Contrastive leakage probes; default is the 1999 checkpoint only |
| `pit-text smoke [--with-unconstrained]` | End-to-end on synthetic data with the 1999 checkpoint |

(`.venv/bin/pit-text`, or activate the venv first.)

## Dropping in real data

**Documents** go in `data/raw/`, named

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

(times without an offset are read in the config's `timezone`). If unsure, err late: a
too-late `available_at` loses data, a too-early one is lookahead. Text extraction is
basic (no removal of page chrome or tables).

**Surprises** go in `data/fomc/surprises.csv` (`paths.surprises` in the config):

```
event_datetime,target,path,rate_change_bps,stance_change
2019-01-30T14:00:00-05:00,-3.1,1.7,0,looser
```

`event_datetime`, `target`, `path` are always required (`target` and `path` must be
finite numbers, not blank); `rate_change_bps` and
`stance_change` are required by the default config. `stance_change` must be one
of the levels listed in `first_test.decision_categoricals` (`none`, `tighter`,
`looser`, `ambiguous` in `config_fomc.yaml`; the first is the reference level). The levels are fixed in
config rather than read from the data, so the dummy columns do not depend on the
sample; an unlisted value is an error. You have to code `stance_change` yourself
from the stated stance; nothing here derives it. Timestamps without an offset are
read in the config's `timezone`. The configured secondary test also needs `abs_path`,
`abs_rate_change_bps` and `guidance_change`, and the `phrases` section needs
`data/fomc/phrases.csv`; remove those two config sections to run without them. Any extra numeric column can be added to
`decision_columns`.

Then: `pit-text ingest`, `pit-text first-test`. Each vintage needed is downloaded on
first use (~600 MB each); embeddings are cached in
`data/fomc/processed/embeddings/` keyed by `(doc_id, vintage, pooling, chunk config)`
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

## Leakage probes

`pit-text probes --all` scores every probe in `probes.yaml` (fields: `id`,
`template` with one `{}`, `candidates`, `answer`, `fact_date`) against every
vintage and writes, under `data/fomc/processed/` (without `--all`, file names end in
`_selected`):

| File | Content |
|---|---|
| `leakage_probes.csv` | long: one row per vintage × probe, raw and prior-adjusted P(true), ranks, token counts, flag |
| `leakage_probes_matrix.csv` | vintage × probe, prior-adjusted P(true \| candidates) |
| `leakage_probes_matrix_raw.csv` | vintage × probe, raw P(true \| candidates) |
| `leakage_probes_signature.csv` | per probe: mean P(true) in vintages before vs after the fact |

The scoring method (`--mode`, prior adjustment) is described in the docstring of
`src/pit_text/leakage/probes.py`.

## Synthetic data

Synthetic data lives only under `data/smoke/`, in files prefixed `SYNTHETIC_`,
with a marker on the first line of every text and `synthetic=True` on every record.
A `Store` refuses to mix synthetic and real records, and outputs inherit the prefix.

`data/` contents, the venv and caches are gitignored.
