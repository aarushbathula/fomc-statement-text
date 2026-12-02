from copy import deepcopy

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from fomc_phrases.config import load_config
from fomc_phrases.pit_sensitivity import mechanical_rate_controls, phrase_features


@pytest.fixture
def cfg():
    config = deepcopy(load_config())
    config["normalise"]["window"] = 3
    config["normalise"]["min_periods"] = 2
    return config


def docs(texts, types=None):
    types = types or ["scheduled"] * len(texts)
    return pd.DataFrame({
        "doc_id": [f"doc-{i}" for i in range(len(texts))],
        "date": pd.date_range("2000-01-01", periods=len(texts), freq="MS"),
        "text": texts,
        "meeting_type": types,
    })


def test_future_rewrite_and_append_do_not_change_earlier_features(cfg):
    data = docs(["Policy continued steady today.", "Policy continued steady today.",
                 "A different policy stance appears.", "The policy stance returns.",
                 "Other words create new patterns.", "The market will continue rising."])
    before = phrase_features(data, cfg)
    changed = data.copy()
    changed.loc[5, "text"] = "Completely rewritten future document with continued patterns."
    future = docs(["Future future future."])
    future.loc[0, "date"] = pd.Timestamp("2001-01-01")
    future.loc[0, "doc_id"] = "later"
    after = phrase_features(pd.concat([changed, future], ignore_index=True), cfg)
    assert_frame_equal(before.iloc[:5], after.iloc[:5])
    assert_frame_equal(before.iloc[:5], phrase_features(data.iloc[:5], cfg))


def test_score_only_document_never_changes_later_phrase_features(cfg):
    data = docs(["Policy continued steady today.", "Continue policy words today.",
                 "Policy continued steady today."], ["scheduled", "unscheduled", "scheduled"])
    result = phrase_features(data, cfg)
    changed = data.copy()
    changed.loc[1, "text"] = "Entirely different emergency language."
    after = phrase_features(changed, cfg)
    assert_frame_equal(result.iloc[[2]], after.iloc[[2]])
    assert result.loc[2, "history_meetings"] == 1
    assert result.loc[2, "share_recent"] == pytest.approx(1)
    assert result.loc[2, "tfidf_dissim_prev"] == pytest.approx(0, abs=1e-12)


def test_frozen_prior_lemmas_and_partition(cfg):
    # At t0 no 'continue' exists, so 'continued' stays as-is. At t1 the
    # current document includes 'continue', but cannot retroactively change t0.
    data = docs(["Policy continued steady today.", "Policy continue steady today."])
    result = phrase_features(data, cfg)
    assert result.loc[1, "share_recent"] < 1
    for _, row in result.iterrows():
        assert row.share_new + row.share_recent + row.share_revived == pytest.approx(1)


def test_empty_ngram_statements_keep_clock_and_nan_shares(cfg):
    data = docs(["", "", "one two three four.", "one two three four."])
    result = phrase_features(data, cfg)
    assert result.loc[:1, "share_new"].isna().all()
    assert result.loc[2, "history_meetings"] == 2
    assert result.loc[2, "share_new"] == pytest.approx(1)
    assert result.loc[3, "share_recent"] == pytest.approx(1)
    assert result.loc[:1, "tfidf_dissim_prev"].isna().all()


def test_rate_controls_track_unscheduled_and_mark_unstated(cfg):
    data = docs(["The Committee decided to maintain the target for the federal funds rate at 5 percent.",
                 "The Committee decided to lower the target for the federal funds rate to 4 percent.",
                 "Markets continue to function.",
                 "The Committee decided to maintain the target for the federal funds rate at 4 percent."],
                ["scheduled", "unscheduled", "scheduled", "scheduled"])
    rate = mechanical_rate_controls(data, cfg)
    assert rate.loc[1, "rate_change_bps"] == -100
    assert rate.loc[1, "rate_change_bps_observed"] == -100
    assert not rate.loc[2, "level_stated"]
    assert pd.isna(rate.loc[2, "rate_change_bps_observed"])
    assert pd.isna(rate.loc[3, "rate_change_bps_observed"])
    amended = data.copy()
    amended.loc[3, "text"] = "Future words."
    assert_frame_equal(rate.iloc[:3], mechanical_rate_controls(amended, cfg).iloc[:3])


def test_ambiguous_order_and_full_idf_rejected(cfg):
    data = docs(["First document.", "Second document."])
    with pytest.raises(ValueError, match="strictly increasing"):
        phrase_features(data.iloc[::-1], cfg)
    data.loc[1, "date"] = data.loc[0, "date"] + pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="unique by day"):
        phrase_features(data, cfg)
    cfg["tfidf"]["idf"] = "full"
    with pytest.raises(ValueError, match="expanding"):
        phrase_features(docs(["Some document."]), cfg)
