from __future__ import annotations

from conftest import FakeEncoder
from pit_text.analysis.first_test import RegressionSpec, run_first_test
from pit_text.baselines.lda import LdaFeaturizer
from pit_text.baselines.tfidf import TfidfFeaturizer
from pit_text.baselines.unconstrained import CONTAMINATED_NAME, unconstrained_featurizer
from pit_text.chunking import ChunkConfig
from pit_text.embed import EmbeddingCache, EmbeddingFeaturizer, embed_documents
from pit_text.schemas import Vintage


def test_first_test_table_has_all_measures_and_labels(store, tmp_path):
    reg = [Vintage(repo_id=f"org/m-{y}1231", cutoff=f"{y}-12-31") for y in range(2015, 2021)]
    cache = EmbeddingCache(tmp_path)
    def embedder(ds, v):
        return embed_documents(ds, v, cache, ChunkConfig(12, 6), "mean", lambda r: FakeEncoder(r))

    feats = [
        EmbeddingFeaturizer("chrono", lambda asof: asof.select_vintage(reg), embedder, 3, ["statement"]),
        TfidfFeaturizer(min_df=1, svd_components=3),
        LdaFeaturizer(num_topics=3, passes=1, no_below=1),
        unconstrained_featurizer("some/modern", embedder, 3, ["statement"]),
    ]
    table, preds = run_first_test(store, feats, RegressionSpec(("target",), min_train=8, alphas=(1.0, 10.0)))
    assert table.measure.tolist() == ["chrono", "tfidf", "lda", CONTAMINATED_NAME]
    assert (table.n_oos == 8).all() and table.synthetic_data.all()
    assert table.point_in_time.tolist() == [True, True, True, False]
    assert (table.decision == "target").all()
    assert table[["r2_decision_only", "r2_decision_plus_text", "r2_gain"]].notna().all().all()
    assert table.r2_decision_only.nunique() == 1  # same benchmark for every measure
    assert set(preds.measure) == {"decision_only", *table.measure}
    # chrono used a strictly-earlier vintage at every event
    chrono = preds[preds.measure == "chrono"]
    for when, params in zip(chrono.event_datetime, chrono.params):
        import json
        year = int(json.loads(params)["text_model"][-8:-4])
        assert year < when.year
