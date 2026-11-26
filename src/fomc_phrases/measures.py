"""Step 3-4: statement-level measures and the revived-phrase list.

Shares use the distinct n-grams (types, n_min..n_max pooled) of each statement
as the denominator, so share_new + share_recent + sum(share_revived_<bin>) = 1.

tfidf_dissim_prev = 1 - cosine(TF-IDF(t), TF-IDF(t-1)) on the cleaned,
lemmatised text, an Ehrmann-Talmi (2020)-style one-step baseline. With
`tfidf.idf: expanding` the IDF for pair (t-1, t) is fitted on statements up to t.

Writes outputs/measures.csv and outputs/revived_phrases.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import load_config


def chair_for(dates: pd.Series, chairs: list[dict]) -> pd.Series:
    d = pd.to_datetime(dates)
    out = pd.Series(pd.NA, index=dates.index, dtype="string")
    for c in chairs:
        out[(d >= pd.Timestamp(c["start"])) & (d <= pd.Timestamp(c["end"]))] = c["name"]
    return out


def share_measures(hist: pd.DataFrame, cfg_ng: dict) -> pd.DataFrame:
    g = hist.groupby("date")
    m = pd.DataFrame({"n_ngrams": g.size()})
    for status in ("new", "recent", "revived"):
        m[f"share_{status}"] = g["status"].apply(lambda s, st=status: (s == st).mean())
    for b in cfg_ng["dormancy_bins"]:
        m[f"share_revived_{b['label']}"] = g["dormancy_bin"].apply(
            lambda s, lab=b["label"]: (s.fillna("") == lab).mean())
    return m.reset_index()


def tfidf_dissimilarity(docs: list[str], cfg_tf: dict) -> np.ndarray:
    """1 - cos(doc_t, doc_{t-1}); NaN for the first document."""
    kw = dict(ngram_range=tuple(cfg_tf["ngram_range"]), sublinear_tf=cfg_tf["sublinear_tf"],
              min_df=cfg_tf["min_df"], token_pattern=r"\S+", lowercase=False)
    out = np.full(len(docs), np.nan)
    if cfg_tf["idf"] == "full":
        X = TfidfVectorizer(**kw).fit_transform(docs)
        for t in range(1, len(docs)):
            out[t] = 1 - cosine_similarity(X[t], X[t - 1])[0, 0]
    elif cfg_tf["idf"] == "expanding":
        for t in range(1, len(docs)):
            X = TfidfVectorizer(**kw).fit_transform(docs[: t + 1])
            out[t] = 1 - cosine_similarity(X[t], X[t - 1])[0, 0]
    else:
        raise ValueError(f"tfidf.idf must be 'expanding' or 'full', got {cfg_tf['idf']!r}")
    return out


def main(cfg_path: str | None = None) -> None:
    cfg = load_config(cfg_path)
    pdir, odir = cfg["paths"]["processed_dir"], cfg["paths"]["output_dir"]
    hist = pd.read_parquet(pdir / "ngram_history.parquet")
    toks = pd.read_parquet(pdir / "tokens.parquet")
    st = pd.read_parquet(pdir / "statements.parquet")
    st["date"] = pd.to_datetime(st["date"])
    toks["date"] = pd.to_datetime(toks["date"])
    hist["date"] = pd.to_datetime(hist["date"])

    m = share_measures(hist, cfg["ngrams"])
    m = st[["date", "meeting_type"]].merge(m, on="date", how="inner")
    m = m.sort_values("date").reset_index(drop=True)
    m.insert(1, "meeting_idx", range(len(m)))
    counts = toks.groupby("date").agg(n_sentences=("sent_idx", "size"),
                                      n_tokens=("lemmas", lambda s: s.str.split().str.len().sum()))
    m = m.merge(counts, on="date", how="left")
    m["chair"] = chair_for(m["date"], cfg["chairs"])

    docs = toks.sort_values(["date", "sent_idx"]).groupby("date")["lemmas"].apply(" ".join)
    m["tfidf_dissim_prev"] = tfidf_dissimilarity(list(docs.loc[m["date"]]), cfg["tfidf"])
    m["prev_date"] = m["date"].shift(1)
    m["is_first"] = m["meeting_idx"] == 0  # every n-gram is "new" in the first statement

    lead = ["date", "meeting_idx", "meeting_type", "chair", "prev_date", "is_first",
            "n_sentences", "n_tokens", "n_ngrams"]
    m = m[lead + [c for c in m.columns if c not in lead]]
    m["date"], m["prev_date"] = m["date"].dt.date, m["prev_date"].dt.date
    m.to_csv(odir / "measures.csv", index=False, float_format="%.6f")

    rv = hist[hist["status"] == "revived"].copy()
    rv = rv.rename(columns={"date": "revived_date", "last_prior_use_date": "prior_use_date"})
    rv = rv[["ngram", "n", "dormancy", "dormancy_bin", "prior_use_date", "revived_date",
             "first_use_date", "n_prior_uses"]].sort_values(["revived_date", "dormancy", "ngram"],
                                                            ascending=[True, False, True])
    for c in ("prior_use_date", "revived_date", "first_use_date"):
        rv[c] = pd.to_datetime(rv[c]).dt.date
    rv.to_csv(odir / "revived_phrases.csv", index=False)
    print(f"wrote measures.csv ({len(m)} rows) and revived_phrases.csv ({len(rv)} rows)")


if __name__ == "__main__":
    main()
