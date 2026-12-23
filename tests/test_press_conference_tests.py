"""The press-conference scores, on synthetic sentences."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score_press_conferences as score  # noqa: E402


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
