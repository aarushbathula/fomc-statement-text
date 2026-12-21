from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from pit_text.ingest.gss import FUTURES, fit_gss, full_sample_gss, pit_gss


def _events(n: int = 80, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    target, path = rng.normal(0, 0.05, n), rng.normal(0, 0.05, n)
    loads = np.array([[1.0, 0.0], [0.9, 0.2], [0.7, 0.6], [0.6, 0.8], [0.5, 0.9]])
    fut = np.column_stack([target, path]) @ loads.T + rng.normal(0, 0.005, (n, 5))
    df = pd.DataFrame(fut, columns=FUTURES)
    df.insert(0, "event_datetime", pd.date_range("2000-01-01 14:00", periods=n, freq="45D", tz="America/New_York"))
    return df


def _coefs(y, a, b):
    X = np.column_stack([np.ones(len(a)), a, b])
    return np.linalg.lstsq(X, y, rcond=None)[0][1:]


def test_full_sample_normalisations_match_gss():
    ev = _events()
    out = full_sample_gss(ev)
    mp1 = _coefs(ev["MP1"].to_numpy(), out["target"], out["path"])
    ed4 = _coefs(ev["ED4"].to_numpy(), out["target"], out["path"])
    assert np.allclose(mp1, [1.0, 0.0], atol=1e-10)  # target moves MP1 1-for-1, path does not move it
    assert np.isclose(ed4[0], ed4[1])  # same effect on ED4
    assert abs(np.corrcoef(out["target"], out["path"])[0, 1]) < 1e-10


def test_fit_is_invariant_to_row_order():
    fut = _events()[FUTURES].to_numpy()
    a, b = fit_gss(fut), fit_gss(fut[::-1])
    assert np.allclose(a.transform(fut), b.transform(fut))


def test_each_event_uses_only_strictly_earlier_events():
    ev = _events()
    out = pit_gss(ev, min_train=30)
    assert (out["n_train"] == np.arange(30, len(ev))).all()
    assert (out["fit_through"] < out["event_datetime"]).all()
    # an event's own futures moves are projected, not fit: changing them moves only its own factors
    i = 50
    bumped = ev.copy()
    bumped.loc[i, FUTURES] += 0.1
    cols = ["target", "path"]
    a, b = out.set_index("event_datetime")[cols], pit_gss(bumped, min_train=30).set_index("event_datetime")[cols]
    t = ev["event_datetime"][i]
    assert (a[a.index < t].to_numpy() == b[b.index < t].to_numpy()).all()
    assert not np.allclose(a.loc[t].to_numpy(float), b.loc[t].to_numpy(float))


@settings(max_examples=20, deadline=None)
@given(cut=st.integers(35, 79), seed=st.integers(0, 10_000))
def test_rewriting_the_future_leaves_the_past_bit_identical(cut, seed):
    ev = _events()
    rewritten = ev.copy()
    rewritten.loc[cut:, FUTURES] = _events(seed=seed + 1)[FUTURES].iloc[cut:].to_numpy() * 7
    t = ev["event_datetime"][cut]
    a = pit_gss(ev, min_train=30)
    b = pit_gss(rewritten, min_train=30)
    pd.testing.assert_frame_equal(a[a["event_datetime"] < t], b[b["event_datetime"] < t], check_exact=True)


def test_fomc_gss_creates_a_missing_output_folder(tmp_path, monkeypatch):
    from pit_text import cli

    monkeypatch.setattr(cli, "load_usmpd_statements", lambda _: _events())
    out = tmp_path / "not" / "yet"
    cli.fomc_gss(usmpd=tmp_path / "unused.xlsx", out_dir=out, min_train=40)
    assert (out / "fomc_gss_pit.csv").exists()
    assert (out / "fomc_gss_fullsample_CONTAMINATED.csv").exists()
