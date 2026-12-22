#!/usr/bin/env python3
"""Stage real FOMC inputs and run the no-weights baseline and sensitivity."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "fomc_phrases" / "src")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/fomc-baseline-replacement"))
    args = parser.parse_args()
    os.chdir(ROOT)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "stage_fomc_inputs.py")], check=True)
    import pandas as pd
    from fomc_phrases.config import load_config as load_phrase_config
    from fomc_phrases.pit_sensitivity import phrase_features
    from pit_text.analysis.fomc_baseline import run_baseline
    from pit_text.config import load_config
    from pit_text.ingest.documents import load_documents
    from pit_text.ingest.surprises import load_surprises

    cfg = load_config(ROOT / "config_fomc.yaml")
    history = pd.read_parquet(ROOT / "data/fomc/history.parquet").sort_values("date").reset_index(drop=True)
    history["doc_id"] = pd.to_datetime(history["date"]).dt.strftime("%Y-%m-%d") + "_statement"
    sensitivity = phrase_features(history, load_phrase_config())
    sensitivity.to_csv(ROOT / "data/fomc/phrases_pit_sensitivity.csv", index=False)
    docs = load_documents(cfg.paths.processed / "documents.parquet")
    cats = {k: v for ft in (cfg.first_test, *cfg.secondary_tests) for k, v in ft.decision_categoricals.items()}
    surprises = load_surprises(cfg.paths.surprises, cfg.label_lag, cfg.timezone, cats)
    raw = pd.read_csv(cfg.paths.surprises, dtype=str, keep_default_na=False)
    for r in pd.read_csv(ROOT / "fomc_phrases/data/manual/stance_revisions.csv", dtype=str).to_dict("records"):
        row = raw.event_datetime.str.startswith(r["date"])
        if row.sum() != 1 or raw.loc[row, "stance_change"].item() != r["from"]:
            raise ValueError(f"stance revision does not match the committed code: {r['date']}")
        raw.loc[row, "stance_change"] = r["to"]
    revised_path = ROOT / "data/fomc/surprises_stance_revised.csv"
    raw.to_csv(revised_path, index=False)
    revised = load_surprises(revised_path, cfg.label_lag, cfg.timezone, cats)
    table, preds, dropped = run_baseline(cfg, docs, surprises, pd.read_csv(cfg.phrases.table),
                                         sensitivity, args.output, revised)
    shutil.copyfile(ROOT / "data/fomc/staging_manifest.json", args.output / "staging_manifest.json")
    paths = [ROOT / "config_fomc.yaml", ROOT / "fomc_phrases/config.yaml",
             ROOT / "fomc_phrases/src/fomc_phrases/pit_sensitivity.py",
             ROOT / "fomc_phrases/src/fomc_phrases/phrases.py",
             ROOT / "fomc_phrases/src/fomc_phrases/measures.py",
             ROOT / "fomc_phrases/src/fomc_phrases/text.py",
             ROOT / "src/pit_text/analysis/fomc_baseline.py",
             ROOT / "src/pit_text/analysis/first_test.py",
             ROOT / "src/pit_text/analysis/inference.py",
             ROOT / "src/pit_text/models/expanding.py",
             ROOT / "src/pit_text/baselines/tfidf.py",
             ROOT / "src/pit_text/baselines/table.py", ROOT / "scripts/run_fomc_baseline.py",
             ROOT / "data/fomc/phrases_pit_sensitivity.csv",
             args.output / "summary.csv", args.output / "event_predictions.csv", args.output / "dropped_events.csv"]
    metadata = {"dataset": "replacement text plus saved phrase and surprise snapshot",
                "python": platform.python_version(),
                "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                             if d.metadata.get("Name")},
                "sha256": {str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path):
                           hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}}
    (args.output / "run_manifest.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(table.to_string(index=False))
    print(f"{preds.event_id.nunique()} common prediction events; {len(dropped)} excluded or warm-up events")
    print(f"Outputs: {args.output}")


if __name__ == "__main__":
    main()
