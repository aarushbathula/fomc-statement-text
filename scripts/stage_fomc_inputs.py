#!/usr/bin/env python3
"""Stage FOMC inputs from a pinned public source and saved phrase snapshot.

Run from the repository root: python scripts/stage_fomc_inputs.py
Only writes under data/fomc. Provenance and limits: README, Reproduce.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "fomc_phrases" / "src")]
from fomc_phrases.clean import clean_statement
from pit_text.ingest.fomc import build_fomc
from pit_text.ingest.documents import save_documents

REVISION = "6ee8af5dde6e87d5e17256b7cf89b016cc6c7e54"
SOURCE_URL = f"https://raw.githubusercontent.com/vtasca/fed-statement-scraping/{REVISION}/communications.csv"
SOURCE_SHA256 = "86cd92d9cba06fd0625890a823325d8cefe35820b648291b8f4c2916d40014bf"
PHRASES = ROOT / "fomc_phrases"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_checked(url: str, dest: Path, expected: str) -> Path:
    if dest.exists():
        if sha256(dest) != expected:
            raise ValueError(f"cached checksum mismatch: {dest}")
        return dest
    request = urllib.request.Request(url, headers={"User-Agent": "fomc-input-staging/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        body = response.read()
    actual = hashlib.sha256(body).hexdigest()
    if actual != expected:
        raise ValueError(f"checksum mismatch for {url}: expected {expected}, got {actual}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(body)
    return dest


def repair_encoding(text: str) -> str:
    """Undo UTF-8 that the source read as Latin-1 (an apostrophe stored as three characters)."""
    def fix(match: re.Match) -> str:
        try:
            return match.group().encode("latin-1").decode("utf-8")
        except UnicodeDecodeError:
            return match.group()
    return re.sub("[\x80-\xff]+", fix, text)


def clean_rows(rows: list[dict], cleaning: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sentences, drops, summaries = [], [], []
    for row in rows:
        kept, dropped = clean_statement(row["raw_text"], cleaning)
        sentences.extend({"date": row["date"], **part} for part in kept)
        drops.extend({"date": row["date"], **part} for part in dropped)
        summaries.append({"date": row["date"], "n_sentences_kept": len(kept),
                          "n_pieces_stripped": len(dropped),
                          "chars_kept": sum(len(part["text"]) for part in kept),
                          "chars_stripped": sum(len(part["text"]) for part in dropped)})
    return pd.DataFrame(sentences, columns=["date", "sent_idx", "para_idx", "text"]), pd.DataFrame(drops, columns=["date", "stage", "rule", "text"]), pd.DataFrame(summaries)


def stage(output: Path, include_history: bool = True, repair: bool = False) -> None:
    source_path = fetch_checked(SOURCE_URL, output / "sources" / "communications.csv", SOURCE_SHA256)
    merged_path = PHRASES / "outputs" / "merged_fomc.csv"
    summary_path = PHRASES / "outputs" / "stripped_summary.csv"
    config_path = PHRASES / "config.yaml"
    fraser_log_path = PHRASES / "data" / "external" / "fraser" / "download_log.csv"
    fraser_meetings_path = PHRASES / "data" / "external" / "fraser" / "meetings_1994_1999.csv"
    merged = pd.read_csv(merged_path, dtype={"date": str, "source_date": str})
    if merged["date"].duplicated().any() or merged["source_date"].duplicated().any():
        raise ValueError("merged snapshot contains duplicate dates")
    raw = pd.read_csv(source_path, dtype=str, keep_default_na=False)
    statements = raw.loc[raw["Type"].eq("Statement"), ["Date", "Text"]].rename(columns={"Date": "source_date", "Text": "raw_text"})
    if statements["source_date"].duplicated().any():
        raise ValueError("public source contains duplicate statement dates")
    if repair:
        statements["raw_text"] = statements["raw_text"].map(repair_encoding)
    rows = merged[["date", "source_date", "meeting_type", "in_sample", "event_datetime"]].merge(statements, on="source_date", how="left", validate="one_to_one")
    missing = rows.loc[rows["raw_text"].isna(), "date"].tolist()
    if missing:
        raise ValueError(f"source statements missing for merged snapshot: {missing}")
    with config_path.open() as handle:
        cleaning = yaml.safe_load(handle)["cleaning"]
    inputs = rows.to_dict(orient="records")
    history_sources = []
    if include_history:
        fraser_log = pd.read_csv(fraser_log_path, dtype=str, keep_default_na=False)
        meetings = pd.read_csv(fraser_meetings_path, dtype=str, keep_default_na=False)
        history = meetings.loc[meetings["statement_file"].ne("")].merge(fraser_log, left_on="end_date", right_on="date", how="left", validate="one_to_one")
        if history["sha256"].isna().any():
            raise ValueError("missing original FRASER checksums")
        for row in history.itertuples():
            print(f"Checking FRASER {row.end_date}", flush=True)
            dest = output / "sources" / "fraser" / f"{row.end_date}.txt"
            fetch_checked(row.url, dest, row.sha256)
            inputs.append({"date": row.end_date, "source_date": row.end_date, "meeting_type": row.kind,
                           "in_sample": False, "event_datetime": None, "raw_text": dest.read_text(encoding="utf-8")})
            history_sources.append({"date": row.end_date, "url": row.url, "sha256": row.sha256})
    sentences, drops, summaries = clean_rows(inputs, cleaning)
    expected = pd.read_csv(summary_path, dtype={"date": str})
    compare_cols = ["n_sentences_kept", "n_pieces_stripped", "chars_kept", "chars_stripped"]
    comparison = summaries.merge(expected[["date", *compare_cols]], on="date", how="inner", suffixes=("_rebuilt", "_saved"), validate="one_to_one")
    if len(comparison) != len(summaries):
        raise ValueError("missing dates in saved cleaning audit")
    mismatch_mask = pd.concat([comparison[f"{c}_rebuilt"].ne(comparison[f"{c}_saved"]) for c in compare_cols], axis=1).any(axis=1)
    mismatches = comparison.loc[mismatch_mask].to_dict(orient="records")
    count_cols = ["n_sentences_kept", "n_pieces_stripped"]
    if any(comparison[f"{c}_rebuilt"].ne(comparison[f"{c}_saved"]).any() for c in count_cols):
        raise ValueError("rebuilt cleaning sentence or drop counts differ from the saved audit")
    if repair and mismatches:
        raise ValueError(f"repaired text still differs from the saved audit on {len(mismatches)} dates")
    docs, surprises, phrases = build_fomc(merged, sentences)
    output.mkdir(parents=True, exist_ok=True)
    save_documents(docs, output / "processed" / "documents.parquet")
    surprises.to_csv(output / "surprises.csv", index=False)
    phrases.to_csv(output / "phrases.csv", index=False)
    drops.to_csv(output / "cleaning_drops.csv", index=False)
    grouped = sentences.sort_values(["date", "sent_idx"]).groupby("date")["text"].agg(" ".join)
    history_frame = pd.DataFrame(inputs).drop(columns="raw_text")
    history_frame["text"] = history_frame["date"].map(grouped)
    history_frame["available_at"] = pd.to_datetime(history_frame["event_datetime"], utc=True)
    history_frame["availability_basis"] = history_frame["available_at"].notna().map({True: "USMPD event timestamp from saved merged table", False: "release date only; exact time unknown"})
    history_frame = history_frame.drop(columns="event_datetime").sort_values("date")
    history_frame.to_parquet(output / "history.parquet", index=False)
    exclusions = merged.loc[~merged["in_sample"].astype(bool), ["date", "source_date", "meeting_type", "surprise_status"]].to_dict(orient="records")
    inputs_to_hash = [merged_path, summary_path, config_path, ROOT / "fomc_phrases/src/fomc_phrases/clean.py", ROOT / "src/pit_text/ingest/fomc.py", Path(__file__).resolve()]
    if include_history:
        inputs_to_hash += [fraser_log_path, fraser_meetings_path]
    outputs = ["processed/documents.parquet", "surprises.csv", "phrases.csv", "history.parquet", "cleaning_drops.csv"]
    manifest = {"statement_source": {"url": SOURCE_URL, "revision": REVISION, "sha256": SOURCE_SHA256},
                "historical_sources": history_sources,
                "local_input_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in inputs_to_hash},
                "output_sha256": {name: sha256(output / name) for name in outputs},
                "counts": {"selected": len(docs), "history_rows": len(history_frame), "cleaning_pieces_dropped": len(drops), "excluded_snapshot_rows": len(exclusions)},
                "excluded_snapshot_rows": exclusions,
                "cleaning_audit": {"summary": "Sentence and removal counts match the saved audit; character totals may differ and matching summaries do not prove byte-identical text.", "character_total_mismatch_rows": mismatches},
                "limitations": ["Phrase measures and surprise factors are the saved merged snapshot, not recomputed from upstream raw data.", "Availability timestamps are missing where the saved snapshot contains no USMPD event time; do not use those rows as intraday point-in-time documents.", "The exact original raw statement snapshot was not preserved; reconstructed text differs from saved character totals on dates listed in the cleaning audit and may differ on other dates."]}
    (output / "staging_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Staged {len(docs)} selected documents and {len(history_frame)} history rows in {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/fomc", help="staging directory")
    parser.add_argument("--no-fraser", action="store_true", help="omit 1994-1999 historical texts")
    parser.add_argument("--repair-encoding", action="store_true",
                        help="undo the source's encoding fault; the cleaning audit must then match exactly")
    args = parser.parse_args()
    stage(args.output, not args.no_fraser, args.repair_encoding)


if __name__ == "__main__":
    main()
