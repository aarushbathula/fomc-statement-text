"""Step 2: phrase history.

For each meeting t (in date order) and each distinct n-gram g it uses:
  first_use_date        date of the first meeting that used g (t itself if new)
  last_prior_use_date   most recent meeting before t that used g (NaT if new)
  n_prior_uses          number of earlier meetings that used g
  dormancy              meetings strictly between last prior use and t in
                        which g was not used (0 = used at the previous meeting)
Everything is computed from meetings up to t only.

Writes data/processed/tokens.parquet and data/processed/ngram_history.parquet.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from .config import load_config
from .text import Lemmatizer, ngrams, tokenize


def meeting_sequence(cfg: dict) -> pd.DataFrame:
    st = pd.read_parquet(cfg["paths"]["processed_dir"] / "statements.parquet")
    if not cfg["sequence"]["include_unscheduled"]:
        st = st[st["meeting_type"] == "scheduled"]
    return st[["date", "meeting_type"]].sort_values("date").reset_index(drop=True)


def lemmatize_sentences(sents: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    tc = cfg["text"]
    toks = [tokenize(s, tc["lowercase"], tc["mask_numbers"], tc["mask_months"]) for s in sents["text"]]
    vocab = {w for t in toks for w in t}
    lem = Lemmatizer(vocab, tc.get("lemma_irregular"), tc.get("lemma_keep") or [], tc["lemma_min_len"])
    out = sents[["date", "sent_idx"]].copy()
    out["tokens"] = [" ".join(t) for t in toks]
    out["lemmas"] = [" ".join(lem(w) for w in t) for t in toks]
    return out


def phrase_history(meeting_ngrams: list[set[str]], dates: list) -> pd.DataFrame:
    """One row per (meeting, distinct n-gram). See module docstring."""
    first: dict[str, int] = {}
    last: dict[str, int] = {}
    count: Counter = Counter()
    rows = []
    for t, grams in enumerate(meeting_ngrams):
        for g in sorted(grams):
            if g in last:
                s = last[g]
                rows.append((t, g, first[g], s, count[g], t - s - 1))
            else:
                first[g] = t
                rows.append((t, g, t, -1, 0, -1))
        for g in grams:
            last[g] = t
            count[g] += 1
    h = pd.DataFrame(rows, columns=["meeting_idx", "ngram", "first_idx", "prior_idx",
                                    "n_prior_uses", "dormancy"])
    d = np.array(dates, dtype="datetime64[D]")
    h["date"] = d[h["meeting_idx"]]
    h["first_use_date"] = d[h["first_idx"]]
    h["last_prior_use_date"] = pd.Series(d[h["prior_idx"].clip(lower=0)]).where(h["prior_idx"] >= 0)
    h["dormancy"] = h["dormancy"].where(h["prior_idx"] >= 0).astype("Int64")
    h["n"] = h["ngram"].str.count(" ") + 1
    return h[["date", "meeting_idx", "ngram", "n", "first_use_date", "last_prior_use_date",
              "n_prior_uses", "dormancy"]]


def classify(h: pd.DataFrame, cfg_ng: dict) -> pd.DataFrame:
    """Add status (new / recent / revived) and the revived dormancy bin."""
    h = h.copy()
    recent = cfg_ng["recent_max_dormancy"]
    h["status"] = np.where(h["dormancy"].isna(), "new",
                           np.where(h["dormancy"].fillna(-1) <= recent, "recent", "revived"))
    h["dormancy_bin"] = pd.Series(pd.NA, index=h.index, dtype="string")
    for b in cfg_ng["dormancy_bins"]:
        hi = np.inf if b["hi"] is None else b["hi"]
        m = (h["status"] == "revived") & (h["dormancy"].fillna(-1) >= b["lo"]) & (h["dormancy"].fillna(-1) <= hi)
        h.loc[m, "dormancy_bin"] = b["label"]
    unbinned = (h["status"] == "revived") & h["dormancy_bin"].isna()
    if unbinned.any():
        raise ValueError(f"{unbinned.sum()} revived n-grams fall outside every dormancy bin; "
                         "check ngrams.dormancy_bins against recent_max_dormancy")
    return h


def build(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    seq = meeting_sequence(cfg)
    sents = pd.read_parquet(cfg["paths"]["processed_dir"] / "sentences.parquet")
    sents = sents[sents["date"].isin(set(seq["date"]))]
    lem = lemmatize_sentences(sents, cfg)
    ng = cfg["ngrams"]
    by_date = {d: set() for d in seq["date"]}
    for d, l in zip(lem["date"], lem["lemmas"]):
        by_date[d].update(ngrams(l.split(), ng["n_min"], ng["n_max"]))
    hist = phrase_history([by_date[d] for d in seq["date"]], list(seq["date"]))
    return seq, lem, classify(hist, ng)


def main(cfg_path: str | None = None) -> None:
    cfg = load_config(cfg_path)
    seq, lem, hist = build(cfg)
    pdir = cfg["paths"]["processed_dir"]
    lem.to_parquet(pdir / "tokens.parquet", index=False)
    hist.to_parquet(pdir / "ngram_history.parquet", index=False)
    print(f"{len(seq)} meetings, {hist['ngram'].nunique()} distinct n-grams, {len(hist)} meeting-ngram rows")
    print(hist["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
