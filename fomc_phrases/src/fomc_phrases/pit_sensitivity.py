"""Point-in-time sensitivity features, separate from the reproduction pipeline.

Inputs are cleaned documents in strictly increasing release order, with columns
``doc_id``, ``date``, ``text``, and ``meeting_type``.  A date identifies one
statement; same-date ties must be resolved upstream, rather than guessing an order.
The current statement is an event input.  Its surface words and earlier scheduled
surface words form the vocabulary for its lemmatisation; the resulting tokens are
frozen and never revised.  Score-only unscheduled documents do not enter vocabulary,
phrase history, TF-IDF history or normalisation.  Historical documents should be
supplied too, even when only later output rows will be evaluated.

The supplied cleaning rules, token rules and rate parsing rules are fixed inputs,
not audited historical artifacts.  Consequently this removes full-corpus vocabulary
lookahead, but does not establish that those rules existed at the event date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .clean import split_sentences
from .controls import parse_decision, rate_path
from .measures import rolling_baseline, share_measures
from .phrases import classify, phrase_history
from .text import Lemmatizer, ngrams, tokenize


def _prepare(docs: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    required = {"doc_id", "date", "text", "meeting_type"}
    missing = required - set(docs.columns)
    if missing:
        raise ValueError(f"Missing required document columns: {sorted(missing)}")
    seq = docs.copy().reset_index(drop=True)
    if seq.empty:
        raise ValueError("At least one document is required")
    if seq["doc_id"].isna().any() or seq["doc_id"].duplicated().any():
        raise ValueError("doc_id must be non-null and unique")
    seq["date"] = pd.to_datetime(seq["date"], errors="raise")
    if seq["date"].dt.tz is not None:
        seq["date"] = seq["date"].dt.tz_localize(None)
    seq["date"] = seq["date"].dt.normalize()
    if seq["date"].isna().any() or seq["date"].duplicated().any() or not seq["date"].is_monotonic_increasing:
        raise ValueError("date must be non-null, unique by day and strictly increasing")
    if not seq["text"].map(lambda x: isinstance(x, str)).all():
        raise ValueError("Every text must be a string")
    if not seq["meeting_type"].isin(["scheduled", "unscheduled"]).all():
        raise ValueError("meeting_type must be scheduled or unscheduled")
    mode = cfg["sequence"]["unscheduled"]
    if mode not in ("score_only", "exclude", "history"):
        raise ValueError("sequence.unscheduled must be score_only, exclude or history")
    if mode == "exclude":
        seq = seq[seq["meeting_type"] == "scheduled"].reset_index(drop=True)
    if seq.empty:
        raise ValueError("No documents remain after excluding unscheduled statements")
    seq["in_history"] = (seq["meeting_type"] == "scheduled") | (mode == "history")
    return seq


def _sentences(text: str, cfg: dict) -> list[str]:
    return split_sentences(text, cfg["cleaning"]["abbreviations"])


def phrase_features(docs: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Return one feature row per document, including history-only documents.

    ``docs.text`` must contain cleaned text, not raw web pages.  Sentence
    splitting uses the existing fixed splitter; n-grams stay within sentences.
    Full-sample IDF is rejected.  Vocabulary updates follow the history mode,
    and normalisation is based on prior history statements, excluding the first.
    Statements with zero n-grams get NaN shares, but still advance the history
    clock if they are in history.  See the module docstring for limitations.
    """
    seq = _prepare(docs, cfg)
    if cfg["tfidf"]["idf"] != "expanding":
        raise ValueError("Point-in-time sensitivity requires expanding TF-IDF")
    tc, ng = cfg["text"], cfg["ngrams"]
    vocab: set[str] = set()
    doc_ngrams: list[set[str]] = []
    lemma_docs: list[str] = []
    sentence_counts, token_counts = [], []
    for row in seq.itertuples():
        sentences = _sentences(row.text, cfg)
        tokens = [tokenize(s, tc["lowercase"], tc["mask_numbers"], tc["mask_months"]) for s in sentences]
        current_vocab = {word for sentence in tokens for word in sentence}
        lemmatizer = Lemmatizer(vocab | current_vocab, tc.get("lemma_irregular"),
                                tc.get("lemma_keep") or [], tc["lemma_min_len"])
        lemmas = [[lemmatizer(word) for word in sentence] for sentence in tokens]
        doc_ngrams.append({g for sentence in lemmas for g in ngrams(sentence, ng["n_min"], ng["n_max"])})
        lemma_docs.append(" ".join(word for sentence in lemmas for word in sentence))
        sentence_counts.append(len(sentences))
        token_counts.append(sum(map(len, lemmas)))
        if row.in_history:
            vocab.update(current_vocab)

    result = seq[["doc_id", "date", "meeting_type", "in_history"]].copy()
    result["history_meetings"] = result["in_history"].astype(int).cumsum() - result["in_history"].astype(int)
    result["is_first"] = result["history_meetings"] == 0
    result["n_sentences"], result["n_tokens"] = sentence_counts, token_counts
    result["n_ngrams"] = [len(grams) for grams in doc_ngrams]
    share_cols = ["share_new", "share_recent", "share_revived"] + [
        f"share_revived_{b['label']}" for b in ng["dormancy_bins"]]
    if any(doc_ngrams):
        hist = classify(phrase_history(doc_ngrams, list(seq["date"]), list(seq["in_history"])), ng)
        shares = share_measures(hist, ng)
        result = result.merge(shares, on="date", how="left", validate="one_to_one", sort=False)
    else:
        for col in share_cols:
            result[col] = np.nan
    # A prefix containing only empty documents cannot fit a vocabulary.
    tf = cfg["tfidf"]
    kwargs = dict(ngram_range=tuple(tf["ngram_range"]), sublinear_tf=tf["sublinear_tf"],
                  min_df=tf["min_df"], token_pattern=r"\S+", lowercase=False)
    dissimilarity = np.full(len(seq), np.nan)
    history_indices: list[int] = []
    for i, in_history in enumerate(seq["in_history"]):
        sample = [lemma_docs[j] for j in history_indices] + [lemma_docs[i]]
        if history_indices and any(sample):
            matrix = TfidfVectorizer(**kwargs).fit_transform(sample)
            dissimilarity[i] = 1 - cosine_similarity(matrix[-1], matrix[-2])[0, 0]
        if in_history:
            history_indices.append(i)
    result["tfidf_dissim_prev"] = dissimilarity
    for b in ng["dormancy_bins"]:
        result[f"observable_{b['label']}"] = result["history_meetings"] - 1 >= b["lo"]
    norm = cfg.get("normalise") or {}
    for col in norm.get("measures", []):
        mean, std = rolling_baseline(result, col, norm["window"], norm["min_periods"])
        result[f"{col}_dev"] = result[col] - mean
        result[f"{col}_z"] = (result[col] - mean) / std.where(std > 0)
    return result


def mechanical_rate_controls(docs: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Mechanical target-rate controls without hand-coded guidance transitions.

    Every statement, including an unscheduled one, is used in the rate path.
    ``rate_change_bps`` matches the original carry-forward convention when no
    level is detected; ``level_stated`` exposes that assumption.  The stricter
    ``rate_change_bps_observed`` is populated only if both this and the
    immediately preceding statement explicitly state an upper target rate.
    Rate regexes are fixed retrospectively developed rules, not historically
    frozen parsers.  A stated move or verb conflicting with levels raises.
    """
    # Rate controls include unscheduled statements regardless of phrase mode.
    rate_cfg = {**cfg, "sequence": {**cfg["sequence"], "unscheduled": "history"}}
    seq = _prepare(docs, rate_cfg)
    parsed = pd.DataFrame([parse_decision(_sentences(text, cfg)) for text in seq["text"]])
    out = rate_path(pd.concat([seq[["doc_id", "date"]], parsed], axis=1))
    explicit = out["level_stated"] & out["level_stated"].shift(1, fill_value=False)
    out["rate_change_bps_observed"] = out["rate_change_bps"].where(explicit)
    out["abs_rate_change_bps"] = out["rate_change_bps"].abs()
    return out.rename(columns={"lower": "target_lower", "upper": "target_upper"})[
        ["doc_id", "date", "target_lower", "target_upper", "level_stated", "rate_change_bps",
         "rate_change_bps_observed", "abs_rate_change_bps"]]
