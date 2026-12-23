# Reproduce

Run everything from the repository root on Python 3.12. No GPU is needed.

## TF-IDF, phrase measures and the variations

These need no model weights. The first run needs network access to `raw.githubusercontent.com` and
`fraser.stlouisfed.org`.

```bash
python -m pip install -r requirements-fomc-baseline.txt
```

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_fomc_baseline.py
```

This takes about 2.5 minutes on one CPU thread. Outputs go to `reports/fomc-baseline-replacement/`,
with `staging_manifest.json` (sources, hashes, exclusions) and `run_manifest.json` (package versions,
hashes). A clean checkout reproduces every reported digit from the committed inputs. Full-precision
values can differ in the last bits (≤ 2e-15) across Python patch versions.

The runner first calls `scripts/stage_fomc_inputs.py`, which:

1. downloads the `vtasca/fed-statement-scraping` communications CSV at the commit pinned in the
   script, and the FRASER texts listed in `download_log.csv`
2. checks each file against its SHA-256 and caches it under `data/fomc/sources`
3. cleans the text with the committed rules
4. compares sentence counts, removal counts and character totals for each date with the committed
   cleaning audit. Counts must match. Character mismatches are recorded in the manifest.

Surprises, controls and phrase measures are read from `merged_fomc.csv` and not rebuilt.
`--no-fraser` skips the 1994–1999 downloads.

In `data/fomc/history.parquet`, `available_at` is empty where the snapshot has no USMPD timestamp. Do
not use those rows as intraday point-in-time records.

## All six measures

This adds ChronoBERT, LDA and ModernBERT. It needs `make setup`, the staged inputs, network access to
Hugging Face and about 15 GB for the 20 ChronoBERT checkpoints. It took about 45 minutes on 4 CPU
cores, including downloads. Outputs go to `reports/full-design/`.

```bash
make full-design
```

## Stance check

This scores ChronoBERT and DatedGPT on draft statements written by Fed staff. It needs `make setup`,
`pdfplumber` and about 35 GB of model downloads. Outputs go to `reports/stance-check/`. A full run
from an empty cache has not been timed.

```bash
.venv/bin/python scripts/stage_fomc_inputs.py --no-fraser --repair-encoding --output data/fomc-repaired
```

```bash
uv pip install --python .venv pdfplumber
```

```bash
.venv/bin/python scripts/fetch_staff_drafts.py
```

```bash
.venv/bin/python scripts/check_stance.py
```

## Figure, periods and basis points

This reads the saved results for TF-IDF, revival and novelty. It needs matplotlib.

```bash
python scripts/report_extras.py
```

## Tests

`make setup` creates `.venv` with uv on Python 3.12 and installs the project, its dev tools and
torch. Python 3.11 or later works: `make setup PYTHON=3.13`.

```bash
make setup
```

```bash
make test
```

With only the light requirements and `pytest`:

```bash
PYTHONPATH=src:fomc_phrases/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q tests/test_fomc_staging.py tests/test_fomc_baseline.py fomc_phrases/tests/test_pit_sensitivity.py
```

Two tests in `fomc_phrases/tests/` fail on a clean checkout, because they need the original local
statement files, which were not kept: `test_controls.py::test_every_pattern_is_used_and_known_decisions_hold`
and `test_merge.py::test_real_statements_are_dated_on_release`. They are not part of `make test`.

## Press-conference timings

`scripts/build_press_conferences.py` finds the time and speaker of every sentence in the FOMC press
conferences. It matches the Board's transcripts to speech recognised in the Board's recordings. Times
are seconds from the Chair's first word, not clock times.

In December 2026 it timed 95 of the 97 conferences from April 2011 to December 2026. It left out
14 June 2023, whose page serves the recording of 26 July 2023, and the emergency call of
15 March 2020, whose audio is too poor.

```bash
python -m pip install faster-whisper    # also needs ffmpeg and pdftotext
```

```bash
python scripts/build_press_conferences.py
```
