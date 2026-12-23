from __future__ import annotations

import json
import logging
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import WORDS, make_doc, make_world
from pit_text.asof import LookaheadError, Store
from pit_text.baselines.tfidf import TfidfFeaturizer
from pit_text.models.expanding import (
    RidgeWindowModel,
    decision_correlations,
    oos_r2,
    run_expanding,
    score,
    select_alpha,
)

N, MIN_TRAIN = 12, 4
texts = st.lists(st.sampled_from(WORDS + ["pandemic", "taper", "moratorium"]), min_size=3, max_size=30).map(" ".join)
floats = st.floats(min_value=-50, max_value=50, allow_nan=False)


def model():
    return RidgeWindowModel(["target"], TfidfFeaturizer(min_df=1, svd_components=3), alphas=(0.1, 1.0, 10.0), cv_splits=3)


def perturb(docs, surs, t, data, *, docs_from_t_inclusive, change_target_at_t):
    """Rewrite everything dated on/after t and append brand-new future documents."""
    new_docs = []
    for d in docs:
        hit = d.available_at >= t if docs_from_t_inclusive else d.available_at > t
        new_docs.append(d.model_copy(update={"text": data.draw(texts)}) if hit else d)
    for i, off in enumerate(data.draw(st.lists(st.integers(0 if docs_from_t_inclusive else 1, 400), max_size=4))):
        when = t + timedelta(minutes=off * 60)
        new_docs.append(make_doc(when, data.draw(texts), "other", available_at=when, doc_id=f"extra{i}"))
    new_surs = []
    for s in surs:
        upd = {}
        if s.available_at >= t:  # label not knowable at t
            upd["path"] = data.draw(floats)
        if s.event_datetime > t or (change_target_at_t and s.event_datetime == t):
            upd["target"] = data.draw(floats)
        new_surs.append(s.model_copy(update=upd) if upd else s)
    return new_docs, new_surs


BASE_DOCS, BASE_SURS = make_world(n=N, seed=1)
BASE_PREDS = run_expanding(Store(BASE_DOCS, BASE_SURS), model(), MIN_TRAIN)


@given(k=st.integers(MIN_TRAIN, N - 1), data=st.data())
@settings(max_examples=25, deadline=None)
def test_changing_any_data_dated_on_or_after_t_leaves_earlier_outputs_unchanged(k, data):
    t = BASE_SURS[k].event_datetime
    docs, surs = perturb(BASE_DOCS, BASE_SURS, t, data, docs_from_t_inclusive=True, change_target_at_t=True)
    preds = run_expanding(Store(docs, surs), model(), MIN_TRAIN)
    cols = ["event_id", "y_pred", "y_bench", "n_train", "params"]
    pd.testing.assert_frame_equal(
        preds[preds.event_datetime < t][cols].reset_index(drop=True),
        BASE_PREDS[BASE_PREDS.event_datetime < t][cols].reset_index(drop=True),
        check_exact=True,
    )


@given(k=st.integers(MIN_TRAIN, N - 1), data=st.data())
@settings(max_examples=25, deadline=None)
def test_prediction_at_t_ignores_its_own_label_and_everything_later(k, data):
    """The event's own text/decision are its inputs; its label and all later data are not."""
    t = BASE_SURS[k].event_datetime
    docs, surs = perturb(BASE_DOCS, BASE_SURS, t, data, docs_from_t_inclusive=False, change_target_at_t=False)
    preds = run_expanding(Store(docs, surs), model(), MIN_TRAIN)
    cols = ["event_id", "y_pred", "y_bench", "n_train", "params"]
    pd.testing.assert_frame_equal(
        preds[preds.event_datetime <= t][cols].reset_index(drop=True),
        BASE_PREDS[BASE_PREDS.event_datetime <= t][cols].reset_index(drop=True),
        check_exact=True,
    )


def test_fit_only_ever_sees_the_past(store):
    seen = []

    class Spy:
        def fit(self, asof, train, y):
            t = asof.t
            assert all(d.available_at < t for ex in train for d in ex.docs)
            assert all(ex.event_datetime < t for ex in train)
            assert all(d.available_at < t for d in asof.documents())
            assert len(train) == len(y) == len(asof.training_examples())
            seen.append(len(train))
            return asof.stamp(lambda exs: np.zeros(len(exs)))

    preds = run_expanding(store, Spy(), min_train=3)
    assert seen == list(range(3, 16))  # expanding by exactly one labelled event per step
    assert (preds.fit_asof == preds.event_datetime).all()


def test_events_before_min_train_are_skipped_and_logged(store, caplog):
    with caplog.at_level(logging.INFO, logger="pit_text.models.expanding"):
        preds = run_expanding(store, RidgeWindowModel(["target"]), min_train=10, label="x")
    assert len(preds) == 6 and preds.n_train.tolist() == list(range(10, 16))
    assert sum("skip" in r.message and "min_train" in r.message for r in caplog.records) == 10


def test_hyperparameter_is_chosen_per_window_and_recorded(store):
    preds = run_expanding(store, model(), min_train=4)
    alphas = [json.loads(p)["alpha"] for p in preds.params]
    assert set(alphas) <= {0.1, 1.0, 10.0}


def test_select_alpha_uses_only_rows_given():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(30, 3)), rng.normal(size=30)
    a = select_alpha(X[:20], y[:20], (0.1, 1.0, 10.0), 3)
    y2 = y.copy()
    y2[20:] += 100  # rows the window never passed in
    assert select_alpha(X[:20], y2[:20], (0.1, 1.0, 10.0), 3) == a
    assert select_alpha(X[:2], y[:2], (0.1, 1.0, 10.0), 3) == 1.0  # too short to split: fixed default


def test_model_refuses_future_training_rows(store):
    events = store.schedule()
    late = store.event_inputs(events[8])
    with pytest.raises(LookaheadError):
        RidgeWindowModel(["target"]).fit(store.asof(events[5].event_datetime), [late], np.array([0.0]))


def test_fitted_predictor_cannot_be_used_on_earlier_event(store):
    events = store.schedule()
    asof = store.asof(events[10].event_datetime)
    pairs = asof.training_examples()
    fitted = model().fit(asof, [e for e, _ in pairs], np.array([y for _, y in pairs]))
    fitted.at(events[10].event_datetime)([store.event_inputs(events[10])])
    with pytest.raises(LookaheadError):
        fitted.at(events[6].event_datetime)


def test_score_and_r2(store):
    scored = score(run_expanding(store, RidgeWindowModel(["target"]), min_train=4), store)
    assert scored.y_true.notna().all()
    perfect = scored.assign(y_pred=scored.y_true)
    assert oos_r2(perfect) == 1.0 and oos_r2(scored.assign(y_pred=scored.y_bench)) == 0.0


def test_warns_once_when_a_decision_column_is_orthogonal_to_the_target(caplog):
    """`target` is drawn independently of `path`: orthogonal by construction."""
    rng = np.random.default_rng(0)
    docs, surs = make_world(n=40, seed=5, with_minutes=False)
    path = rng.normal(size=40)
    path[:38] -= path[:38].mean()
    z = rng.normal(size=38)
    z -= z.mean()
    # exactly orthogonal to path on the first 38 events; zeros afterwards keep it so
    target = np.concatenate([z - (z @ path[:38]) / (path[:38] @ path[:38]) * path[:38], [0.0, 0.0]])
    surs = [s.model_copy(update={"target": float(t), "path": float(p), "extras": {"rate": float(p + 0.5 * e)}})
            for s, t, p, e in zip(surs, target, path, rng.normal(size=40))]
    store = Store(docs, surs, decision_columns=("target", "rate"))
    with caplog.at_level(logging.WARNING, logger="pit_text.models.expanding"):
        preds = run_expanding(store, RidgeWindowModel(["target", "rate"]), min_train=38)
    warnings = [r.getMessage() for r in caplog.records if "decision column" in r.getMessage()]
    assert len(warnings) == 1 and "'target'" in warnings[0] and "0.05" in warnings[0]  # once, not per window
    assert [json.loads(p)["near_orthogonal"] for p in preds.params] == ["target", "target"]


def test_constant_decision_column_is_flagged_and_correlated_one_is_not():
    X = np.column_stack([np.ones(10), np.arange(10.0)])
    y = np.arange(10.0) * 2 + 1
    r = decision_correlations(X, y, ["const", "trend"])
    assert np.isnan(r["const"]) and r["trend"] == pytest.approx(1.0)
    m = RidgeWindowModel(["const", "trend"])
    assert m._check_decision_columns(X, y) == ["const"]


def test_fit_ridge_leaves_free_columns_unpenalised():
    import numpy as np
    from sklearn.linear_model import LinearRegression

    from pit_text.models.expanding import fit_ridge
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    y = X[:, 0] - 2 * X[:, 1] + rng.normal(size=60)
    # With an overwhelming penalty on the text columns, the fit is OLS on the free columns.
    ols = LinearRegression().fit(X[:, :2], y).predict(X[:, :2])
    assert np.allclose(fit_ridge(X, y, 1e8, n_free=2)(X), ols, atol=1e-6)
    # With no free columns it is the usual scaled ridge.
    assert np.allclose(fit_ridge(X, y, 0.0, n_free=0)(X), LinearRegression().fit(X, y).predict(X), atol=1e-8)
