from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import FakeEncoder, et, make_doc
from pit_text.asof import LookaheadError
from pit_text.chunking import ChunkConfig
from pit_text.embed import EmbeddingCache, EmbeddingFeaturizer, embed_documents
from pit_text.schemas import Vintage

V1 = Vintage(repo_id="org/m-20101231", cutoff="2010-12-31")
V2 = Vintage(repo_id="org/m-20111231", cutoff="2011-12-31")
CFG = ChunkConfig(window=12, stride=6)


def docs():
    return [make_doc(et(2018, 2, 7), " ".join(f"w{i}" for i in range(35)), doc_id="a"),
            make_doc(et(2018, 4, 5), "short text here", doc_id="b")]


def test_doc_embedding_is_mean_of_chunks_with_mapping(tmp_path):
    enc = FakeEncoder()
    out = embed_documents(docs(), V1, EmbeddingCache(tmp_path), CFG, "mean", lambda r: enc)
    a = out["a"]
    assert a.chunks.shape == (len(a.spans), 6) and len(a.spans) > 1
    np.testing.assert_allclose(a.doc, a.chunks.mean(axis=0), rtol=1e-6)
    assert a.spans["token_start"].iloc[0] == 0 and a.spans["token_end"].iloc[-1] == 35
    assert out["b"].chunks.shape == (1, 6)


def test_cached_embeddings_are_never_recomputed(tmp_path):
    enc = FakeEncoder()
    first = embed_documents(docs(), V1, EmbeddingCache(tmp_path), CFG, "mean", lambda r: enc)
    assert enc.calls == 1

    def boom(repo_id):
        raise AssertionError("weights must not even be loaded on a full cache hit")

    again = embed_documents(docs(), V1, EmbeddingCache(tmp_path), CFG, "mean", boom)  # fresh cache object: from disk
    np.testing.assert_array_equal(first["a"].chunks, again["a"].chunks)
    pd.testing.assert_frame_equal(first["a"].spans, again["a"].spans, check_dtype=False)


@pytest.mark.parametrize("change", ["vintage", "pooling", "chunk_cfg", "text"])
def test_each_part_of_the_cache_key_matters(tmp_path, change):
    enc = FakeEncoder()
    cache = EmbeddingCache(tmp_path)
    embed_documents(docs(), V1, cache, CFG, "mean", lambda r: enc)
    d = docs()
    args = dict(vintage=V1, chunk_cfg=CFG, pooling="mean")
    if change == "vintage":
        args["vintage"] = V2
    elif change == "pooling":
        args["pooling"] = "cls"
    elif change == "chunk_cfg":
        args["chunk_cfg"] = ChunkConfig(window=12, stride=5)
    else:
        d[1] = make_doc(et(2018, 4, 5), "edited text here", doc_id="b")
    embed_documents(d, cache=cache, encoder_factory=lambda r: enc, **args)
    assert enc.calls == 2  # a miss: the encoder ran again


def test_only_missing_docs_are_embedded(tmp_path):
    enc = FakeEncoder()
    cache = EmbeddingCache(tmp_path)
    embed_documents(docs()[:1], V1, cache, CFG, "mean", lambda r: enc)
    seen = enc.chunks_seen
    embed_documents(docs(), V1, cache, CFG, "mean", lambda r: enc)
    assert enc.chunks_seen == seen + 1  # just doc "b"


def test_featurizer_uses_vintage_selected_asof_and_is_stamped(store, tmp_path):
    reg = [Vintage(repo_id=f"org/m-{y}1231", cutoff=f"{y}-12-31") for y in range(2015, 2021)]
    used = []
    cache = EmbeddingCache(tmp_path)

    def embedder(ds, vintage):
        used.append(vintage.repo_id)
        return embed_documents(ds, vintage, cache, CFG, "mean", lambda r: FakeEncoder(r))

    feat = EmbeddingFeaturizer("chrono", lambda asof: asof.select_vintage(reg), embedder, 3, ["statement"])
    events = store.schedule()
    e = events[10]  # mid-2019
    fitted = feat.fit(store.asof(e.event_datetime))
    assert fitted.meta["model"] == "org/m-20181231" and fitted.meta["point_in_time"]
    X = fitted.at(e.event_datetime)([store.event_inputs(e)])
    assert X.shape == (1, 3)
    assert set(used) == {"org/m-20181231"}  # train corpus and event text share one encoder
    with pytest.raises(LookaheadError):
        fitted.at(events[9].event_datetime)
