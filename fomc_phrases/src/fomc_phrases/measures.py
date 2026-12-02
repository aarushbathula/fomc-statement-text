"""Step 3-4: statement-level measures and the revived-phrase list.

Shares use the distinct n-grams (types, n_min..n_max pooled) of each statement
as the denominator, so share_new + share_recent + sum(share_revived_<bin>) = 1.

tfidf_dissim_prev = 1 - cosine(TF-IDF(t), TF-IDF(t-1)) on the cleaned,
lemmatised text, an Ehrmann-Talmi (2020)-style one-step baseline. With
`tfidf.idf: expanding` the IDF for pair (t-1, t) is fitted on statements up to t.
"Previous" means the previous history (scheduled) statement; unscheduled
statements are scored against it but are never anyone's "previous".
Rows before sequence.outcome_start (history-only) are dropped from the outputs.

Writes outputs/measures.csv and outputs/revived_phrases.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import load_config
from .phrases import meeting_sequence


def rolling_baseline(m: pd.DataFrame, col: str, window: int, min_periods: int) -> tuple[pd.Series, pd.Series]:
    """Mean and s.d. of `col` over the last `window` history statements strictly before t.

    Point-in-time: row t never sees its own value or any later one. Only
    history (scheduled) statements enter the window; an unscheduled statement
    is compared with the scheduled statements before it. Rows flagged
    is_first (all n-grams new by construction) are left out of the window.
    """
    vals = m[col].where(m["in_history"] & ~m["is_first"])
    hv = vals.dropna()
    mean = hv.rolling(window, min_periods=min_periods).mean().reindex(m.index).ffill().shift(1)
    std = hv.rolling(window, min_periods=min_periods).std().reindex(m.index).ffill().shift(1)
    # ffill must not carry a window across a row that has none yet
    started = vals.notna().cumsum().shift(1).fillna(0) >= min_periods
    return mean.where(started), std.where(started)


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


def tfidf_dissimilarity(docs: list[str], cfg_tf: dict, in_history: list[bool] | None = None) -> np.ndarray:
    """1 - cos(doc_t, previous history doc). NaN when there is no previous one.

    With idf=expanding the IDF is fitted on the history docs before t plus t
    itself, so score-only (unscheduled) docs never inform another doc's IDF.
    """
    in_history = [True] * len(docs) if in_history is None else list(in_history)
    kw = dict(ngram_range=tuple(cfg_tf["ngram_range"]), sublinear_tf=cfg_tf["sublinear_tf"],
              min_df=cfg_tf["min_df"], token_pattern=r"\S+", lowercase=False)
    if cfg_tf["idf"] not in ("expanding", "full"):
        raise ValueError(f"tfidf.idf must be 'expanding' or 'full', got {cfg_tf['idf']!r}")
    out = np.full(len(docs), np.nan)
    X_full = TfidfVectorizer(**kw).fit_transform(docs) if cfg_tf["idf"] == "full" else None
    hist_idx: list[int] = []
    for t in range(len(docs)):
        if hist_idx:
            prev = hist_idx[-1]
            if X_full is not None:
                out[t] = 1 - cosine_similarity(X_full[t], X_full[prev])[0, 0]
            else:
                X = TfidfVectorizer(**kw).fit_transform([docs[i] for i in hist_idx] + [docs[t]])
                out[t] = 1 - cosine_similarity(X[-1], X[len(hist_idx) - 1])[0, 0]
        if in_history[t]:
            hist_idx.append(t)
    return out


def main(cfg_path: str | None = None) -> None:
    cfg = load_config(cfg_path)
    pdir, odir = cfg["paths"]["processed_dir"], cfg["paths"]["output_dir"]
    hist = pd.read_parquet(pdir / "ngram_history.parquet")
    toks = pd.read_parquet(pdir / "tokens.parquet")
    seq = meeting_sequence(cfg)
    for df in (seq, toks, hist):
        df["date"] = pd.to_datetime(df["date"])

    m = share_measures(hist, cfg["ngrams"])
    m = seq.merge(m, on="date", how="inner").sort_values("date").reset_index(drop=True)
    m = m.merge(hist.groupby("date")["history_meetings"].first().rename("history_meetings"), on="date")
    counts = toks.groupby("date").agg(n_sentences=("sent_idx", "size"),
                                      n_tokens=("lemmas", lambda s: s.str.split().str.len().sum()))
    m = m.merge(counts, on="date", how="left")
    m["chair"] = chair_for(m["date"], cfg["chairs"])

    docs = toks.sort_values(["date", "sent_idx"]).groupby("date")["lemmas"].apply(" ".join)
    m["tfidf_dissim_prev"] = tfidf_dissimilarity(list(docs.loc[m["date"]]), cfg["tfidf"], list(m["in_history"]))
    hist_dates = m["date"].where(m["in_history"])
    m["prev_date"] = hist_dates.ffill().shift(1).where(m["history_meetings"] > 0)
    m.loc[~m["in_history"], "prev_date"] = hist_dates.ffill()[~m["in_history"]]
    m["is_first"] = m["history_meetings"] == 0  # no history: every n-gram is "new" by construction
    # A revived bin can only be non-zero once the history is long enough for its lower edge.
    for b in cfg["ngrams"]["dormancy_bins"]:
        m[f"observable_{b['label']}"] = m["history_meetings"] - 1 >= b["lo"]

    # Era normalisation: deviation from, and z-score against, a trailing
    # window of earlier scheduled statements (config `normalise`).
    nz = cfg.get("normalise") or {}
    for col in nz.get("measures", []):
        mu, sd = rolling_baseline(m, col, nz["window"], nz["min_periods"])
        m[f"{col}_dev"] = m[col] - mu
        m[f"{col}_z"] = (m[col] - mu) / sd.where(sd > 0)

    outcome_start = pd.Timestamp(cfg["sequence"]["outcome_start"])
    m = m[m["date"] >= outcome_start].reset_index(drop=True)
    m.insert(1, "meeting_idx", range(len(m)))
    lead = ["date", "meeting_idx", "meeting_type", "in_history", "chair", "prev_date", "is_first",
            "history_meetings", "n_sentences", "n_tokens", "n_ngrams"]
    m = m[lead + [c for c in m.columns if c not in lead]]
    m["date"], m["prev_date"] = m["date"].dt.date, m["prev_date"].dt.date
    m.to_csv(odir / "measures.csv", index=False, float_format="%.6f")

    rv = hist[(hist["status"] == "revived") & (hist["date"] >= outcome_start)].copy()
    rv = rv.merge(seq[["date", "meeting_type"]], on="date", how="left")
    rv = rv.rename(columns={"date": "revived_date", "last_prior_use_date": "prior_use_date"})
    rv = rv[["ngram", "n", "dormancy", "dormancy_bin", "prior_use_date", "revived_date", "meeting_type",
             "first_use_date", "n_prior_uses"]].sort_values(["revived_date", "dormancy", "ngram"],
                                                            ascending=[True, False, True])
    for c in ("prior_use_date", "revived_date", "first_use_date"):
        rv[c] = pd.to_datetime(rv[c]).dt.date
    rv.to_csv(odir / "revived_phrases.csv", index=False)
    print(f"wrote measures.csv ({len(m)} rows) and revived_phrases.csv ({len(rv)} rows)")


if __name__ == "__main__":
    main()
