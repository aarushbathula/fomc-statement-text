"""Point-in-time tf-idf.

A tf-idf matrix fit on the full sample leaks twice: the vocabulary contains
words that only entered RBI language later ("pandemic", "withdrawal of
accommodation"), and idf weights encode how common each word turned out to be
over the whole sample. Here both are fit, per window, on documents public
before ``t``; so is the SVD used to reduce dimension.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from ..asof import AsOf, Fitted
from ..schemas import Example


def reuse_for_schedule(last: Optional[Fitted], asof: AsOf, refit: str) -> Optional[Fitted]:
    """Yearly schedule: keep this calendar year's earlier fit instead of refitting.

    Reuse only ever means using an *older* fit (``fit_asof <= t``), so a coarser
    schedule costs information but cannot add lookahead.
    """
    if refit == "yearly" and last is not None and last.fit_asof <= asof.t and last.fit_asof.year == asof.t.year:
        return last
    return None


class TfidfTransform:
    def __init__(self, vectorizer: TfidfVectorizer, svd: Optional[TruncatedSVD]):
        self.vectorizer, self.svd = vectorizer, svd

    def __call__(self, examples: Sequence[Example]) -> np.ndarray:
        M = self.vectorizer.transform([ex.text for ex in examples])
        return self.svd.transform(M) if self.svd is not None else M.toarray()


class TfidfFeaturizer:
    name = "tfidf"

    def __init__(self, max_features: int = 5000, min_df: int = 2, svd_components: int = 8,
                 refit: str = "window", doc_types: Optional[Sequence[str]] = None):
        self.max_features, self.min_df, self.svd_components = max_features, min_df, svd_components
        self.refit, self.doc_types = refit, doc_types
        self._last: Optional[Fitted] = None

    def fit(self, asof: AsOf) -> Fitted[TfidfTransform]:
        reused = reuse_for_schedule(self._last, asof, self.refit)
        if reused is not None:
            return reused
        corpus = asof.documents(self.doc_types)
        asof.guard(corpus)
        if len(corpus) < 2:
            raise ValueError(f"{self.name}: fewer than 2 documents public before {asof.t.isoformat()}; raise min_train")
        vec = TfidfVectorizer(max_features=self.max_features, min_df=min(self.min_df, len(corpus)),
                              sublinear_tf=True, stop_words="english")
        M = vec.fit_transform([d.text for d in corpus])
        k = min(self.svd_components, M.shape[0] - 1, M.shape[1] - 1)
        svd = TruncatedSVD(n_components=k, random_state=0).fit(M) if k >= 1 else None
        self._last = asof.stamp(TfidfTransform(vec, svd), n_docs=len(corpus), vocab_size=len(vec.vocabulary_))
        return self._last
