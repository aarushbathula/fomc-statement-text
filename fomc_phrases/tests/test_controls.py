import pandas as pd
import pytest

from fomc_phrases.config import load_config
from fomc_phrases.controls import build, guidance_path, match_regime, parse_decision, parse_num, rate_path


@pytest.mark.parametrize("s,v", [("5-1/4", 5.25), ("1 3/4", 1.75), ("1/4", 0.25), ("2", 2.0)])
def test_parse_num(s, v):
    assert parse_num(s) == v


@pytest.mark.parametrize("text,lo,hi,bps,verb", [
    ("The Federal Open Market Committee decided today to raise its target for the federal funds rate "
     "by 25 basis points to 1-1/4 percent.", 1.25, 1.25, 25, "raise"),
    ("The Committee decided today to keep its target for the federal funds rate unchanged at 1 3/4 percent.",
     1.75, 1.75, None, "keep"),
    ("The Committee decided to lower the target range for the federal funds rate by 1/2 percentage point, "
     "to 1 to 1-1/4 percent.", 1.0, 1.25, 50, "lower"),
    ("The Committee will maintain the 0 to 1/4 percent target range for the federal funds rate.", 0, 0.25, None, None),
])
def test_parse_decision(text, lo, hi, bps, verb):
    assert parse_decision([text]) == {"lower": lo, "upper": hi, "stated_bps": bps, "verb": verb}


def test_conditional_raise_is_not_a_decision():
    d = parse_decision(["The Committee expects it will soon be appropriate to raise the target range "
                        "for the federal funds rate."])
    assert d["verb"] is None and d["upper"] is None


def _dec(verb, bps, hi):
    return pd.DataFrame({"date": ["a", "b"], "lower": [1.0, hi], "upper": [1.0, hi],
                         "stated_bps": [None, bps], "verb": [None, verb]})


def test_conflicting_text_raises():
    assert rate_path(_dec("raise", 25, 1.25))["rate_change_bps"][1] == 25
    with pytest.raises(ValueError):
        rate_path(_dec("lower", 25, 1.25))
    with pytest.raises(ValueError):
        rate_path(_dec("raise", 50, 1.25))


def test_guidance_table_must_match_detected_changes():
    st = pd.DataFrame({"date": ["1", "2", "3"], "guidance_regime": ["a", None, "b"]})
    t = pd.DataFrame({"date": ["3"], "from": ["a"], "to": ["b"], "direction": ["looser"]})
    out = guidance_path(st, t)
    assert out["stance_change"].tolist() == ["none", "none", "looser"]
    with pytest.raises(ValueError):
        guidance_path(st, t.iloc[:0])


def test_every_pattern_is_used_and_known_decisions_hold():
    cfg = load_config()
    out = build(cfg).set_index("date")
    # 1999 wording is only in the seed window, before the outcome period
    names = {g["name"] for g in cfg["controls"]["guidance_regimes"]} - {"symmetric_1999"}
    assert names == set(out["guidance_regime"])
    bps = out["rate_change_bps"]
    known = {"2001-01-03": -50, "2004-06-30": 25, "2008-01-22": -75, "2008-12-16": -75, "2015-12-16": 25,
             "2020-03-15": -100, "2022-06-15": 75, "2024-09-18": -50, "2007-08-10": 0, "2019-10-11": 0}
    assert {d: bps[d] for d in known} == known
    assert out[["target_upper", "rate_change_bps", "stance_change"]].notna().all().all()
    # cumulated changes reproduce the level
    assert (5.5 + bps.cumsum() / 100 - out["target_upper"]).abs().max() < 1e-9


def test_first_match_wins():
    r = [{"name": "narrow", "pattern": "further gradual"}, {"name": "broad", "pattern": "gradual"}]
    assert match_regime("some FURTHER gradual increases", r) == "narrow"
    assert match_regime("gradual increases", r) == "broad"
    assert match_regime("none", r) is None
