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
| `pit-rbi probes [--vintage REPO ...] [--all] [--mode l2r\|single]` | Contrastive leakage probes; default is the 1999 checkpoint only |
| `pit-rbi smoke [--with-unconstrained]` | End-to-end on synthetic data with the 1999 checkpoint |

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

## FOMC no-weights baseline

For a fresh clone, use Python 3.12 and install the lightweight dependencies once:

```bash
python -m pip install -r requirements-fomc-baseline.txt
```

Then stage the real inputs and run both outcomes, the original specification and the separate sensitivity with one command:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_fomc_baseline.py
```

This works on CPU machines and GPU machines without GPU-specific software: the computation runs on the CPU and does not download or use model weights. Network access is needed for the pinned public statement and FRASER text files on the first run. Downloads are checksum-verified; an unavailable source or mismatching checksum stops the run. `python scripts/stage_fomc_inputs.py` stages inputs alone. See [input provenance](scripts/FOMC_STAGING.md).

The original raw and cleaned text snapshots were not retained. The command reconstructs text from a pinned public source and combines it with the repository's saved phrase, control and surprise snapshot. Character-count discrepancies in the cleaning audit mean this is **replacement-text data**, not a byte-identical reproduction. See the output `staging_manifest.json` for source URLs, versions, checksums, date-level discrepancies and exclusions, and `run_manifest.json` for runtime versions and checksums. Outputs are written to `reports/fomc-baseline-replacement/`: event-level predictions, summary, dropped events and provenance. The saved report explains the sample, paired block-bootstrap intervals and limitations.

The reproduction design in `config_fomc.yaml` remains unchanged: signed `path` is primary; `abs_path` is secondary; the first prediction needs 48 previously labeled meetings. Decision-only, TF-IDF, novelty and revival use identical events. The original specification retains its hand-coded stance or guidance control and saved phrase measures. The separate sensitivity uses only the mechanical signed or absolute rate-change control and rebuilds phrase features using the current and earlier statement vocabulary. It still uses fixed cleaning and rate-parsing rules developed retrospectively, and USMPD timestamps are assumed to match statement release times rather than independently verified. Inner cross-validation refits the scaler but uses a text representation fit on the full outer training window.

## Original FOMC command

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

## Leakage probes: method and what the 26-vintage run showed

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

`data/` contents, the venv and caches are gitignored.
