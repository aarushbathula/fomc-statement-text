from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import WORDS, FakeEncoder, make_doc, make_world
from pit_text.asof import LookaheadError, Store
from pit_text.baselines.lda import LdaFeaturizer
from pit_text.baselines.tfidf import TfidfFeaturizer
from pit_text.baselines.unconstrained import CONTAMINATED_NAME, unconstrained_featurizer
from pit_text.chunking import ChunkConfig
from pit_text.embed import EmbeddingCache, embed_documents

DOCS, SURS = make_world(n=10, seed=2)
BASE = Store(DOCS, SURS)
texts = st.lists(st.sampled_from(WORDS + ["pandemic", "taper", "moratorium"]), min_size=3, max_size=30).map(" ".join)


@given(k=st.integers(2, 9), data=st.data())
@settings(max_examples=50, deadline=None)
def test_tfidf_at_t_is_invariant_to_data_dated_on_or_after_t(k, data):
    t = SURS[k].event_datetime
    docs = [d.model_copy(update={"text": data.draw(texts)}) if d.available_at >= t else d for d in DOCS]
    for i, hours in enumerate(data.draw(st.lists(st.integers(0, 5000), max_size=5))):
        when = t + timedelta(hours=hours)  # hours == 0: released exactly at t
        docs.append(make_doc(when, data.draw(texts), "other", available_at=when, doc_id=f"extra{i}"))
    other = Store(docs, SURS)

    a = TfidfFeaturizer(min_df=1, svd_components=3).fit(BASE.asof(t))
    b = TfidfFeaturizer(min_df=1, svd_components=3).fit(other.asof(t))
    ta, tb = a.at(t), b.at(t)
    assert ta.vectorizer.vocabulary_ == tb.vectorizer.vocabulary_
    np.testing.assert_array_equal(ta.vectorizer.idf_, tb.vectorizer.idf_)
    past = [ex for ex, _ in BASE.asof(t).training_examples()]
    np.testing.assert_array_equal(ta(past), tb(past))
    assert a.meta == b.meta


def test_tfidf_vocab_contains_no_word_first_used_later():
    docs, surs = make_world(n=6, seed=3, with_minutes=False)
    docs[4] = docs[4].model_copy(update={"text": docs[4].text + " pandemic pandemic"})
    store = Store(docs, surs)
    events = store.schedule()
    early = TfidfFeaturizer(min_df=1).fit(store.asof(events[4].event_datetime)).at(events[4].event_datetime)
    assert "pandemic" not in early.vectorizer.vocabulary_  # released AT events[4]: not yet in vocab
    late = TfidfFeaturizer(min_df=1).fit(store.asof(events[5].event_datetime)).at(events[5].event_datetime)
    assert "pandemic" in late.vectorizer.vocabulary_


def test_tfidf_fitted_refuses_earlier_use():
    events = BASE.schedule()
    fitted = TfidfFeaturizer(min_df=1).fit(BASE.asof(events[6].event_datetime))
    with pytest.raises(LookaheadError):
        fitted.at(events[3].event_datetime)


def test_yearly_schedule_reuses_within_year_and_never_a_later_fit():
    events = BASE.schedule()  # 2018-02 onwards, ~45 days apart
    feat = TfidfFeaturizer(min_df=1, refit="yearly")
    by_year = {}
    for e in events[2:]:
        f = feat.fit(BASE.asof(e.event_datetime))
        assert f.fit_asof <= e.event_datetime
        by_year.setdefault(e.event_datetime.year, set()).add(f.fit_asof)
    assert all(len(v) == 1 for v in by_year.values())  # one fit per calendar year
    # going back in time must refit rather than reuse the later fit
    assert feat.fit(BASE.asof(events[3].event_datetime)).fit_asof == events[3].event_datetime


def test_lda_is_point_in_time_and_deterministic():
    t = SURS[6].event_datetime
    docs = list(DOCS) + [make_doc(t, "pandemic moratorium taper " * 5, "other", available_at=t, doc_id="future")]
    kw = dict(num_topics=3, passes=2, no_below=1)
    a = LdaFeaturizer(**kw).fit(BASE.asof(t))
    b = LdaFeaturizer(**kw).fit(Store(docs, SURS).asof(t))
    past = [ex for ex, _ in BASE.asof(t).training_examples()]
    Xa, Xb = a.at(t)(past), b.at(t)(past)
    assert Xa.shape == (len(past), 3)
    np.testing.assert_allclose(Xa.sum(axis=1), 1.0, atol=1e-4)
    np.testing.assert_array_equal(Xa, Xb)
    np.testing.assert_array_equal(Xa[::-1], a.at(t)(past[::-1]))  # order of transform calls is irrelevant
    assert "pandemic" not in a.at(t).dictionary.token2id
    with pytest.raises(LookaheadError):
        a.at(SURS[2].event_datetime)


def test_unconstrained_is_labelled_contaminated(tmp_path):
    cache = EmbeddingCache(tmp_path)
    def embedder(ds, v):
        return embed_documents(ds, v, cache, ChunkConfig(12, 6), "mean", lambda r: FakeEncoder(r))

    feat = unconstrained_featurizer("some/modern-encoder", embedder, 3, ["statement"])
    assert feat.name == CONTAMINATED_NAME and "CONTAMINATED" in feat.name
    t = SURS[6].event_datetime
    fitted = feat.fit(BASE.asof(t))
    assert fitted.meta["point_in_time"] is False and fitted.meta["model"] == "some/modern-encoder"
    import pandas as pd
    rows = pd.concat(pd.read_parquet(p) for p in tmp_path.glob("*.parquet"))
    assert not rows["point_in_time"].any()  # the flag follows the vectors into the cache
