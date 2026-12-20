# Make the real FOMC baseline runnable without model weights

## Summary

- Stage pinned FOMC statement text with source checksums, record the saved input hashes and excluded events, and label the run as replacement text because the original raw and cleaned snapshot is unavailable.
- Reuse the expanding-window ridge harness and 48-meeting warm-up. Evaluate decision-only, TF-IDF, novelty and revival on identical events for signed `path` and secondary `abs_path`.
- Preserve the configured reproduction design and add a separately labeled sensitivity using mechanical rate controls and phrase features built from current and earlier text. Test that changing future documents does not change earlier features.
- Include the baseline report, event-level forecasts, exclusions, full-precision paired ΔR² and block-bootstrap intervals.

## Run

After installing `requirements-fomc-baseline.txt` under Python 3.12:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_fomc_baseline.py
```

The command uses CPU on CPU or GPU hosts; it fetches pinned input data but does not download model weights.

## Results and limitations

The sample contains 166 common prediction events from 2006-01-31 through 2026-10-28. For the primary signed path, all 95% paired block-bootstrap gain intervals span zero in both specifications. The saved original phrase measures, controls and GSS factors are combined with reconstructed text; 56 dates have cleaning-audit character-count discrepancies. See `fomc-baseline-report.md` and the staging manifest for the remaining limitations.

## Tests

```bash
PYTHONPATH=src:fomc_phrases/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q tests/test_fomc_staging.py tests/test_fomc_baseline.py fomc_phrases/tests/test_pit_sensitivity.py
```
