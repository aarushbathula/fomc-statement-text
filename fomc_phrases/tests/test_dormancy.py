import pandas as pd
import pytest

from fomc_phrases.config import load_config
from fomc_phrases.measures import share_measures
from fomc_phrases.phrases import classify, phrase_history
from fomc_phrases.text import Lemmatizer, ngrams, tokenize

NG = load_config()["ngrams"]
DATES = [pd.Timestamp(f"2020-0{i}-01").date() for i in range(1, 8)]


def hist_for(sets):
    return classify(phrase_history(sets, DATES[: len(sets)]), NG)


def row(h, t, g):
    r = h[(h.meeting_idx == t) & (h.ngram == g)]
    assert len(r) == 1
    return r.iloc[0]


def test_first_use_is_new_with_no_prior():
    h = hist_for([{"a b c"}])
    r = row(h, 0, "a b c")
    assert r.status == "new" and r.n_prior_uses == 0 and pd.isna(r.dormancy)
    assert pd.isna(r.last_prior_use_date) and r.first_use_date == pd.Timestamp(DATES[0])


def test_consecutive_reuse_is_recent_with_zero_dormancy():
    h = hist_for([{"g"}, {"g"}])
    r = row(h, 1, "g")
    assert r.dormancy == 0 and r.status == "recent" and r.n_prior_uses == 1


def test_dormancy_counts_meetings_skipped():
    # used at 0, absent at 1-4, back at 5 -> 4 meetings skipped
    sets = [{"g"}, set(), set(), set(), set(), {"g"}, {"g"}]
    h = hist_for(sets)
    r = row(h, 5, "g")
    assert r.dormancy == 4 and r.status == "revived" and r.dormancy_bin == "1_4"
    assert r.last_prior_use_date == pd.Timestamp(DATES[0]) and r.first_use_date == pd.Timestamp(DATES[0])
    r6 = row(h, 6, "g")
    assert r6.dormancy == 0 and r6.n_prior_uses == 2 and r6.last_prior_use_date == pd.Timestamp(DATES[5])


@pytest.mark.parametrize("gap,bin_", [(1, "1_4"), (4, "1_4"), (5, "5_12"), (12, "5_12"), (13, "13p"), (40, "13p")])
def test_dormancy_bin_edges(gap, bin_):
    sets = [{"g"}] + [set()] * gap + [{"g"}]
    dates = [pd.Timestamp("2000-01-01").date() + pd.Timedelta(days=i).to_pytimedelta() for i in range(len(sets))]
    h = classify(phrase_history(sets, dates), NG)
    r = h[(h.meeting_idx == gap + 1)].iloc[0]
    assert r.dormancy == gap and r.dormancy_bin == bin_


def test_history_uses_only_the_past():
    # an n-gram first appearing at t=2 is "new" at t=2 regardless of later use
    h = hist_for([{"x"}, {"x"}, {"y"}, {"y"}])
    assert row(h, 2, "y").status == "new"
    assert row(h, 3, "y").n_prior_uses == 1


def test_shares_sum_to_one():
    h = hist_for([{"a", "b"}, {"a", "c"}, {"b", "c", "d"}])
    m = share_measures(h, NG)
    tot = m.share_new + m.share_recent + sum(m[f"share_revived_{b['label']}"] for b in NG["dormancy_bins"])
    assert (tot.round(9) == 1).all()
    # meeting 2: b revived (dormancy 1), c recent, d new
    r = m.iloc[2]
    assert r.share_new == pytest.approx(1 / 3) and r.share_recent == pytest.approx(1 / 3)
    assert r.share_revived_1_4 == pytest.approx(1 / 3)


def test_tokenize_masks_numbers_and_months_and_lemmatizer():
    toks = tokenize("Since the Committee met in May, rates rose to 1-1/4 percent; inflation may rise.")
    assert toks == ["since", "the", "committee", "met", "in", "<month>", "rates", "rose", "to",
                    "<num>", "percent", "inflation", "may", "rise"]
    lem = Lemmatizer({"rate", "continue", "expand", "policy", "news"}, {"rose": "rise"}, ["news"])
    assert [lem(w) for w in ["rates", "rose", "continued", "expanding", "policies", "news", "series"]] == \
        ["rate", "rise", "continue", "expand", "policy", "news", "series"]


def test_ngrams_stay_within_sentence_and_range():
    assert ngrams("a b c d".split(), 3, 5) == ["a b c", "b c d", "a b c d"]
    assert ngrams("a b".split(), 3, 5) == []


def test_score_only_meeting_does_not_enter_history():
    # 0 scheduled, 1 unscheduled (different text), 2 scheduled back to template
    sets = [{"tmpl"}, {"repo"}, {"tmpl", "repo"}]
    h = classify(phrase_history(sets, DATES[:3], [True, False, True]), NG)
    # the template phrase is "recent" at 2: the unscheduled statement does not break the run
    r = row(h, 2, "tmpl")
    assert r.status == "recent" and r.dormancy == 0 and r.last_prior_use_date == pd.Timestamp(DATES[0])
    # the unscheduled statement's own phrase never entered the history
    assert row(h, 2, "repo").status == "new"
    # the unscheduled statement is itself scored against the scheduled history
    assert row(h, 1, "repo").status == "new" and row(h, 1, "repo").history_meetings == 1


def test_score_only_dormancy_counts_history_meetings_only():
    # g used at 0; scheduled 1, 2 skip it; unscheduled 3 uses it; scheduled 4 uses it
    sets = [{"g"}, set(), set(), {"g"}, {"g"}]
    h = classify(phrase_history(sets, DATES[:5], [True, True, True, False, True]), NG)
    assert row(h, 3, "g").dormancy == 2   # scored: 2 scheduled meetings skipped
    r = row(h, 4, "g")
    assert r.dormancy == 2 and r.n_prior_uses == 1 and r.status == "revived"


def test_tfidf_previous_is_previous_history_doc():
    from fomc_phrases.measures import tfidf_dissimilarity
    cfg = load_config()["tfidf"]
    docs = ["rate hold steady", "swap line liquidity", "rate hold steady"]
    d = tfidf_dissimilarity(docs, cfg, [True, False, True])
    assert pd.isna(d[0]) and d[1] > 0.9 and d[2] == pytest.approx(0.0, abs=1e-9)


def test_rolling_baseline_is_point_in_time_and_skips_unscheduled():
    from fomc_phrases.measures import rolling_baseline
    m = pd.DataFrame({
        "x":          [9.0, 1.0, 2.0, 3.0, 100.0, 4.0, 5.0],
        "in_history": [True, True, True, True, False, True, True],
        "is_first":   [True, False, False, False, False, False, False],
    })
    mu, sd = rolling_baseline(m, "x", window=2, min_periods=2)
    # row 0 is_first and excluded; row 1, 2 have < 2 earlier history values
    assert mu[:3].isna().all()
    assert mu[3] == pytest.approx(1.5)      # mean of rows 1, 2 (never row 3 itself)
    assert mu[4] == pytest.approx(2.5)      # unscheduled: rows 2, 3
    assert mu[5] == pytest.approx(2.5)      # row 4 (unscheduled, 100) never enters
    assert mu[6] == pytest.approx(3.5)      # rows 3, 5
    assert sd[6] == pytest.approx(pd.Series([3.0, 4.0]).std())
    # changing a later value never changes an earlier baseline
    m2 = m.copy(); m2.loc[6, "x"] = -50
    assert rolling_baseline(m2, "x", 2, 2)[0][:7].equals(mu[:7])
