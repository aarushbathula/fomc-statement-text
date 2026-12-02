from datetime import date

import pandas as pd
import pytest

from fomc_phrases.config import load_config
from fomc_phrases.load import apply_date_corrections, load_statements
from fomc_phrases.merge import merge_measures

T = pd.Timestamp


def _stmts():
    d = [date(2008, 1, 21), date(2008, 1, 30)]
    return pd.DataFrame({"date": d, "release_date": d})


def test_correction_moves_date_and_keeps_source():
    out = apply_date_corrections(_stmts(), {date(2008, 1, 21): date(2008, 1, 22)})
    assert out["date"].tolist() == [date(2008, 1, 22), date(2008, 1, 30)]
    assert out["release_date"].tolist() == out["date"].tolist()
    assert out["source_date"].tolist() == [date(2008, 1, 21), date(2008, 1, 30)]


@pytest.mark.parametrize("bad", [{date(1999, 1, 1): date(1999, 1, 2)},      # no such statement
                                 {date(2008, 1, 21): date(2008, 1, 30)}])   # collides with another
def test_bad_corrections_raise(bad):
    with pytest.raises(ValueError):
        apply_date_corrections(_stmts(), bad)


def test_real_statements_are_dated_on_release():
    df, audit = load_statements(load_config())
    assert (df["date"] == df["release_date"]).all()
    noted = {n["source_date"] for n in audit["minutes_notes"] if n["issue"] == "date mismatch"}
    assert noted <= set(audit["date_corrections"])


def test_merge_keeps_every_statement_and_only_joins_release_dates():
    m = pd.DataFrame({"date": [T("2019-10-11"), T("2019-10-30")], "meeting_type": ["unscheduled", "scheduled"]})
    src = pd.DataFrame({"date": m["date"], "source_date": [T("2019-10-04"), T("2019-10-30")]})
    gss = pd.DataFrame({"date": [T("2019-10-04"), T("2019-10-30")], "path": [0.1, 0.2]})
    out, unmatched = merge_measures(m, gss, src, T("2000-01-01"))
    assert len(out) == 2 and pd.isna(out["path"][0]) and out["path"][1] == 0.2
    assert out["in_sample"].tolist() == [False, True]
    assert unmatched["date"].tolist() == [T("2019-10-04")]


def test_duplicate_events_on_one_day_raise():
    m = pd.DataFrame({"date": [T("2019-10-30")], "meeting_type": ["scheduled"]})
    gss = pd.DataFrame({"date": [T("2019-10-30")] * 2, "path": [0.1, 0.2]})
    with pytest.raises(pd.errors.MergeError):
        merge_measures(m, gss, m[["date"]].assign(source_date=m["date"]), T("2000-01-01"))
