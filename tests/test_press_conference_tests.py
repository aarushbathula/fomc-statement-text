"""The press-conference scores and market tests, on synthetic sentences and prices."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_press_conference_tests as market  # noqa: E402
import score_press_conferences as score  # noqa: E402

START = pd.Timestamp("2030-06-01 18:30", tz="UTC")


def quotes(mid):
    times = pd.date_range(START, periods=len(mid), freq="min")
    return pd.DataFrame({"ts_recv": times, "bid_px_00": np.array(mid) - 0.01, "ask_px_00": np.array(mid) + 0.01})


def test_price_changes_line_up_with_the_minute_they_happen_in():
    mid = np.full(61, 100.0)
    mid[8:] = 101.0  # quoted at the end of minute 7
    changes = market.price_changes(quotes(mid), START)
    assert np.flatnonzero(changes).tolist() == [7]
    assert changes[7] == pytest.approx(1e4 * np.log(1.01))


def test_a_minute_without_a_quote_keeps_the_last_price():
    mid = np.full(61, 100.0)
    mid[8:] = 101.0
    changes = market.price_changes(quotes(mid).drop(index=[3, 8]), START)
    assert np.isfinite(changes).all()
    assert np.flatnonzero(changes).tolist() == [8]


def test_a_thinly_quoted_conference_is_dropped():
    assert market.price_changes(quotes(np.full(61, 100.0)).iloc[:40], START) is None


def test_scores_fall_in_the_minute_their_sentence_starts():
    sentences = pd.DataFrame({"start_s": [0.0, 59.9, 60.0, 3700.0], "score": [1.0, 0.0, -1.0, 0.0],
                              "section": ["opening", "opening", "questions", "questions"]})
    path = market.total_by_minute("score")
    assert path(sentences)[:3].tolist() == [1.0, -1.0, 0.0]
    assert path(sentences, "questions")[:3].tolist() == [0.0, -1.0, 0.0]


def test_novelty_is_an_average_weighted_by_words():
    sentences = pd.DataFrame({"start_s": [0.0, 10.0, 60.0], "words": [10, 30, 40], "novelty": [1.0, 0.2, 0.4],
                              "section": "questions"})
    path = market.novelty_by_minute(sentences)
    assert path[:3] == pytest.approx([0.0, 0.0, 0.0])
    sentences["novelty"] = [1.0, 0.6, 0.3]
    assert market.novelty_by_minute(sentences)[:3] == pytest.approx([0.2, -0.2, 0.0])


def test_lags_look_back_and_the_placebo_looks_ahead():
    path = np.arange(1.0, 61.0)
    assert market.lagged(path)[5].tolist() == [6, 5, 4]
    assert market.lagged(path)[0].tolist() == [1, 0, 0]
    assert market.lagged(path, later=4)[5].tolist() == [10, 9, 8]
    assert market.lagged(path, later=4)[59].tolist() == [0, 0, 0]


def test_estimate_finds_a_planted_effect_and_not_a_shared_shape(monkeypatch):
    monkeypatch.setattr(market, "DRAWS", 499)
    rng = np.random.default_rng(0)
    shape = np.linspace(2, -2, 60)
    designs = [market.lagged(rng.normal(size=60) + shape) for _ in range(40)]
    noise = [rng.normal(size=60) for _ in designs]
    total, p, low, high = market.estimate([y + x @ [-0.1, -0.2, -0.1] for x, y in zip(designs, noise)], designs)
    assert low < -0.4 < high and total < 0 and p < 0.01
    # Prices that drift the same way in every conference: the interval is fooled, the swaps are not.
    _, p, low, _ = market.estimate([y + shape for y in noise], designs)
    assert low > 0 and p > 0.05


def test_out_of_sample_predictions_use_earlier_conferences_only():
    x = np.random.default_rng(0).normal(size=(2, 60, 3))
    x -= x.mean(axis=1, keepdims=True)
    # The effect reverses in 2016. Predicting it from 2015 doubles the error, so 1 - 2 ** 2 = -3.
    changes = [x[0].sum(1), -x[1].sum(1)]
    assert market.out_of_sample(["2015-01-01", "2016-01-01"], changes, list(x)) == pytest.approx(-3)


def test_labelled_sentences_take_the_date_of_their_only_transcript():
    transcripts = pd.DataFrame({"date": [20300101, 20300201, 20300201],
                                "text": ["Rates will rise.", "Rates will", "fall. Thank you."]})
    found = score.date_by_transcript(["rates will rise.", "Rates will fall", "rates will", "nothing"], transcripts)
    assert found == [20300101, 20300201, 0, 0]


def test_surprise_and_novelty_compare_with_the_year_before():
    said = ["inflation has moved up over the last few months", "the labor market is strong and jobs are growing"]
    before = pd.DataFrame({"text": said * 6, "score": [1.0, 0.0] * 6})
    now = pd.DataFrame({"text": [said[0], "completely unrelated words appear in here"], "score": [1.0, 0.5]})
    out = score.compare(now, before)
    assert out.novelty.tolist() == pytest.approx([0.0, 1.0])
    assert out.surprise[1] == pytest.approx(0.0)  # nothing similar: expected is the plain average
    assert abs(out.surprise[0]) < 0.2


def test_only_conferences_within_a_year_count_as_earlier():
    days = pd.to_datetime(["2030-01-01", "2030-03-01", "2030-05-01", "2030-07-01", "2032-01-01"])
    chair = pd.DataFrame({"day": days.repeat(4), "words": 7, "score": 0.0,
                          "text": [f"we will decide on rates meeting by meeting {i}" for i in range(20)]})
    assert score.compare_all(chair).day.unique().tolist() == [days[3]]


def test_saved_scores_must_belong_to_the_current_sentences(tmp_path, monkeypatch):
    monkeypatch.setattr(score, "WORK", tmp_path)
    monkeypatch.setattr(score, "BLOCK_STARTS", (2011, 2015))
    rows = pd.DataFrame({"date": [20110101, 20150101], "text": ["one", "two"], "score": [0.1, 0.2]})
    rows.iloc[:1].to_parquet(tmp_path / "scores_2011.parquet")
    with pytest.raises(FileNotFoundError):
        score.saved("scores", rows, ["date", "text"])
    rows.iloc[1:].to_parquet(tmp_path / "scores_2015.parquet")
    assert score.saved("scores", rows, ["date", "text"]).tolist() == [0.1, 0.2]
    with pytest.raises(ValueError, match="train again"):
        score.saved("scores", rows.assign(text=["one", "changed"]), ["date", "text"])
