"""FOMC inputs for the first test, from the ``fomc_phrases`` subproject.

Reads (never writes) ``fomc_phrases``' merged table and cleaned sentences and
writes three files the existing harness can load:

* ``documents.parquet``: one cleaned statement per scheduled meeting. Cleaned
  text, because the raw files carry vote rosters and page chrome that identify
  the era. ``available_at`` is the USMPD release time, the same instant as the
  event, so a statement is never in the corpus of its own window.
* ``surprises.csv``: GSS factors plus decision regressors.
* ``phrases.csv``: the phrase measures, keyed by ``doc_id``.

Only scheduled meetings with a surprise are kept (``in_sample``).
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd

from ..schemas import Document

SURPRISE_COLUMNS = ["event_datetime", "target", "path", "abs_path", "rate_change_bps",
                    "abs_rate_change_bps", "guidance_change", "stance_change"]
PHRASE_PREFIXES = ("share_", "tfidf_dissim_prev")


def build_fomc(merged: pd.DataFrame, sentences: pd.DataFrame) -> Tuple[List[Document], pd.DataFrame, pd.DataFrame]:
    m = merged[merged["in_sample"].astype(bool)].copy()
    m["date"] = pd.to_datetime(m["date"]).dt.strftime("%Y-%m-%d")
    if not (m["event_datetime"].str[:10] == m["date"]).all():
        raise ValueError("a surprise is dated on a different ET day than its statement")
    s = sentences.assign(date=pd.to_datetime(sentences["date"]).dt.strftime("%Y-%m-%d"))
    text = s.sort_values(["date", "sent_idx"]).groupby("date")["text"].agg(" ".join)
    missing = sorted(set(m["date"]) - set(text.index))
    if missing:
        raise ValueError(f"no cleaned text for {missing}")
    m["doc_id"] = m["date"] + "_statement"
    docs = [
        Document(doc_id=r.doc_id, doc_type="statement", period=pd.Timestamp(r.date).date(),
                 text=text[r.date], available_at=pd.Timestamp(r.event_datetime).to_pydatetime(),
                 source="fomc_phrases")
        for r in m.itertuples()
    ]
    surprises = m.assign(abs_path=m["path"].abs(), abs_rate_change_bps=m["rate_change_bps"].abs())[SURPRISE_COLUMNS]
    phrases = m[["doc_id"] + [c for c in m.columns if c.startswith(PHRASE_PREFIXES)]]
    return docs, surprises.reset_index(drop=True), phrases.reset_index(drop=True)


def load_fomc(root: Path) -> Tuple[List[Document], pd.DataFrame, pd.DataFrame]:
    return build_fomc(pd.read_csv(root / "outputs" / "merged_fomc.csv"),
                      pd.read_parquet(root / "data" / "processed" / "sentences.parquet"))
