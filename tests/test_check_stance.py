"""The stance check on made-up sentences."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_stance as check  # noqa: E402

HOLD = ("The Committee decided today to keep its target for the federal funds rate at 5-1/4 percent. "
        "Inflation pressures remain elevated in recent months. Growth has been moderate this year.")


@pytest.mark.parametrize("move", [
    "raise its target for the federal funds rate by 25 basis points to 5-1/2 percent",
    "raise the target range for the federal funds rate by 1/4 percentage point to 3-3/4 to 4 percent"])
def test_the_rate_decision_is_not_a_change_of_text(move):
    moved = HOLD.replace("keep its target for the federal funds rate at 5-1/4 percent", move)
    assert check.sentences(HOLD) == check.sentences(moved)


@pytest.mark.parametrize("hold", [
    "The Committee today reaffirmed its view that the current 0 to 1/4 percent target range for the federal funds rate "
    "remains appropriate.",
    "At this meeting, the Committee maintained the target range for the federal funds rate at 0 to 1/4 percent."])
def test_other_wordings_of_a_hold_are_removed(hold):
    assert not any("percent" in s for s in check.sentences(hold).values())


def test_guidance_in_the_decision_sentence_is_kept():
    (kept,) = check.sentences("The Committee decided today to keep the target range for the federal funds rate at 0 to 1/4 "
                              "percent and anticipates exceptionally low levels at least through mid-2013.").values()
    assert "exceptionally low levels" in kept and "0 to 1/4" not in kept


def test_shift_has_the_right_sign_and_centring_removes_length():
    short = "Growth has been moderate this year."
    long = short + " Inflation pressures remain elevated now."
    growth, inflation = check.sentences(long).values()
    tone, flat = {growth: -1.0, inflation: 1.0}, {growth: -0.3, inflation: -0.3}
    for centred in (False, True):
        assert check.shift(tone, short, long, centred) > 0 > check.shift(tone, long, short, centred)
        assert check.shift(tone, long, long, centred) == 0
    assert check.shift(flat, long, short, False) > 0
    assert check.shift(flat, long, short, True) == pytest.approx(0)


@pytest.mark.parametrize("model", check.MODELS)
def test_later_labels_and_editions_are_not_used(monkeypatch, model):
    editions = []

    def embed(_, edition, texts):
        editions.append(edition)
        return np.array([[len(t), t.count("e"), t.count("a")] for t in texts], float)
    monkeypatch.setattr(check, "embed", embed)
    rng = np.random.default_rng(0)
    labels = pd.DataFrame({"text": ["".join(rng.choice(list("abcde"), 9)) for _ in range(120)],
                           "y": np.tile([1, -1, 0], 40), "year": np.repeat([2010, 2016], 60)})
    later = labels.assign(y=np.where(labels.year == 2016, -labels.y, labels.y))
    assert check.score_year(model, 2016, labels, [HOLD]) == check.score_year(model, 2016, later, [HOLD])
    assert check.score_year(model, 2017, labels, [HOLD]) != check.score_year(model, 2017, later, [HOLD])
    check.score_year(model, 2026, labels, [HOLD])
    assert editions == [2015, 2015, 2016, 2016, 2024]


def test_share_above_counts_ties_as_half():
    assert check.share_above(np.ones(40), 0.95) == (1, 1, 1)
    assert check.share_above(np.zeros(40), 0.95) == (0.5, 0.5, 0.5)
    share, low, high = check.share_above(np.tile([1.0, -1.0, 0.0, 1.0], 10), 0.95)
    assert low <= share <= high and share == 0.625
