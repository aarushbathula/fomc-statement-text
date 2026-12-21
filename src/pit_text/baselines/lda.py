"""Point-in-time LDA (gensim).

Topics estimated on the full sample are defined partly by future documents (a
"pandemic" topic exists in 2015 only with hindsight). Here the dictionary and
the topic model are both fit, per window, on documents public before ``t``.

Topic identities are not stable across refits (topic 3 in one window is not
topic 3 in the next). That is fine for the expanding regression, which refits
its coefficients in the same window, but do not compare loadings across windows.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from ..asof import AsOf, Fitted
from ..schemas import Example
from .tfidf import reuse_for_schedule


def tokenize(text: str) -> List[str]:
    from gensim.parsing.preprocessing import STOPWORDS  # fixed list, not fitted
    from gensim.utils import simple_preprocess

    return [w for w in simple_preprocess(text) if w not in STOPWORDS]


class LdaTransform:
    def __init__(self, dictionary, model, seed: int):
        self.dictionary, self.model, self.seed = dictionary, model, seed

    def __call__(self, examples: Sequence[Example]) -> np.ndarray:
        out = np.zeros((len(examples), self.model.num_topics))
        for i, ex in enumerate(examples):
            # gensim's inference draws from the model's RNG; reset it so a
            # document's topic mix does not depend on what was transformed before.
            self.model.random_state = np.random.RandomState(self.seed)
            bow = self.dictionary.doc2bow(tokenize(ex.text))
            for k, p in self.model.get_document_topics(bow, minimum_probability=0.0):
                out[i, k] = p
        return out


class LdaFeaturizer:
    name = "lda"

    def __init__(self, num_topics: int = 8, passes: int = 5, no_below: int = 2, no_above: float = 0.9,
                 seed: int = 0, refit: str = "window", doc_types: Optional[Sequence[str]] = None):
        self.num_topics, self.passes, self.no_below, self.no_above = num_topics, passes, no_below, no_above
        self.seed, self.refit, self.doc_types = seed, refit, doc_types
        self._last: Optional[Fitted] = None

    def fit(self, asof: AsOf) -> Fitted[LdaTransform]:
        from gensim.corpora import Dictionary
        from gensim.models import LdaModel

        reused = reuse_for_schedule(self._last, asof, self.refit)
        if reused is not None:
            return reused
        corpus = asof.documents(self.doc_types)
        asof.guard(corpus)
        if len(corpus) < 2:
            raise ValueError(f"{self.name}: fewer than 2 documents public before {asof.t.isoformat()}; raise min_train")
        tokens = [tokenize(d.text) for d in corpus]
        dictionary = Dictionary(tokens)
        dictionary.filter_extremes(no_below=min(self.no_below, len(corpus)), no_above=self.no_above)
        if len(dictionary) == 0:  # tiny early corpora: every word is in every doc
            dictionary = Dictionary(tokens)
        bows = [dictionary.doc2bow(t) for t in tokens]
        model = LdaModel(bows, id2word=dictionary, num_topics=self.num_topics, passes=self.passes,
                         random_state=self.seed)
        self._last = asof.stamp(LdaTransform(dictionary, model, self.seed),
                                n_docs=len(corpus), vocab_size=len(dictionary))
        return self._last
