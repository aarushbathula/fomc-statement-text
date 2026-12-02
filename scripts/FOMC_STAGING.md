# Rebuilding the FOMC inputs

From the repository root, with the project dependencies installed:

```sh
python scripts/stage_fomc_inputs.py
```

This fetches the public `vtasca/fed-statement-scraping` communications CSV at the pinned commit in the script and the 1994–1999 FRASER statement text files from the URLs in the committed download log. Every downloaded file is checked against its SHA-256 before use. The script caches source files under `data/fomc/sources` and refuses to use cached bytes with a different hash. It reads, but does not overwrite, the committed phrase pipeline outputs and settings. No language model or weights are downloaded.

The command writes `data/fomc/processed/documents.parquet`, `data/fomc/surprises.csv`, and `data/fomc/phrases.csv` for the existing FOMC configuration. `data/fomc/history.parquet` also contains cleaned historical and unscheduled statements. Its `available_at` is null when the saved merged snapshot has no observed USMPD event timestamp: a release date by itself does not justify an intraday time. `data/fomc/cleaning_drops.csv` records every line or sentence removed; `data/fomc/staging_manifest.json` lists excluded snapshot rows, sources and input/output hashes.

The original local raw statements and sentence parquet were not retained. The script cleans the pinned public text using the committed cleaning rules and checks per-date kept and dropped counts and character totals against the committed cleaning audit. Sentence and removal counts must match, but character totals differ on some dates; the manifest records each mismatch. Even a matching audit is not proof of byte-identical original text. The surprise factors, controls, and phrase measures are taken from the committed `merged_fomc.csv`, not independently rebuilt from USMPD and the original phrase-history inputs. Treat the resulting dataset as a documented reconstruction, not an exact reproduction of the missing snapshot.

Use `--no-fraser` to skip historical downloads, or `--output PATH` to stage elsewhere. Outputs may depend on installed pandas and PyArrow versions even when the inputs match; their content hashes are recorded for each run. The script fails on an unavailable source or checksum mismatch rather than silently substituting data. Do not use history rows without a valid `available_at` as intraday point-in-time records.
