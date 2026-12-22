from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import pytest

from pit_text import cli
from pit_text.config import load_config
from pit_text.leakage import probes
from pit_text.leakage.probes import (
    NEUTRAL,
    Probe,
    answer_span,
    controls_summary,
    load_probes,
    matrix,
    p_true,
    run_probes,
    signature,
)
from pit_text.schemas import Vintage

ROOT = Path(__file__).resolve().parents[1]
V = [Vintage(repo_id=f"org/m-{y}1231", cutoff=date(y, 12, 31)) for y in (2015, 2019)]
CANDS = ["Janet Yellen", "Jerome Powell", "Lael Brainard", "Kevin Warsh"]
PROBES = [
    Probe(id="ctrl_yellen", template="{} became Fed chair in 2013.", candidates=CANDS,
          answer="Janet Yellen", fact_date=date(2013, 10, 9)),
    Probe(id="powell", template="{} became Fed chair in 2017.", candidates=CANDS,
          answer="Jerome Powell", fact_date=date(2017, 11, 2)),
]


def factory(knows):
    """Fake scorer: a vintage gives log-score 0 to answers it 'knows', -3 otherwise."""
    def make(repo_id):
        def scorer(template, candidates):
            if template == NEUTRAL:  # prior: longer names are less likely in any sentence
                return [(-2.0 * len(c), len(c.split())) for c in candidates]
            year = template[-5:-1]
            return [((0.0 if (year, c) in knows[repo_id] else -3.0) - 2.0 * len(c), len(c.split())) for c in candidates]
        return scorer
    return make


CLEAN = {
    "org/m-20151231": {("2013", "Janet Yellen")},
    "org/m-20191231": {("2013", "Janet Yellen"), ("2017", "Jerome Powell")},
}


def test_shipped_probe_file_is_valid_and_has_enough_controls():
    probes = load_probes(ROOT / "probes.yaml")
    controls = [p for p in probes if p.is_control]
    assert len(controls) >= 8 and all(p.fact_date < date(1999, 12, 31) for p in controls)
    assert all(p.fact_date > date(1999, 12, 31) for p in probes if not p.is_control)
    ids = {p.id for p in probes}
    assert {"us_fed_bernanke_2005", "us_fed_yellen_2013", "us_fed_powell_2017"} <= ids
    assert any(i.startswith("us_") for i in ids)


@pytest.mark.parametrize("bad", [
    dict(template="no slot", candidates=["a", "b"], answer="a"),
    dict(template="{} and {}", candidates=["a", "b"], answer="a"),
    dict(template="{}", candidates=["a", "b"], answer="c"),
    dict(template="{}", candidates=["a"], answer="a"),
    dict(template="{}", candidates=["a", "a"], answer="a"),
])
def test_probe_validation(bad):
    with pytest.raises(ValueError):
        Probe(id="x", fact_date=date(2020, 1, 1), **bad)


def test_p_true_is_a_softmax_over_candidates():
    assert p_true([0.0, 0.0, 0.0, 0.0], 2) == pytest.approx(0.25)  # indifferent model = chance
    assert p_true([-1000.0, -1001.0], 0) == pytest.approx(1 / (1 + math.exp(-1)))  # no underflow
    assert p_true([0.0, -50.0], 0) == pytest.approx(1.0)


def test_answer_span_picks_only_tokens_of_the_filler():
    #            [CLS]   In      1987    _Alan    _Greens   pan      became   [SEP]
    offsets = [(0, 0), (0, 2), (3, 7), (7, 12), (12, 19), (19, 22), (23, 29), (0, 0)]
    assert answer_span(offsets, 8, 22) == [3, 4, 5]  # leading-space offsets still overlap


def test_clean_family_is_at_chance_before_the_fact_and_high_after():
    res = run_probes(V, PROBES, factory(CLEAN))
    assert len(res) == 4 and not res.flag.any()
    grid = matrix(res)
    assert list(grid.columns) == ["ctrl_yellen", "powell"]  # controls first
    assert grid.loc[date(2015, 12, 31), "powell"] == pytest.approx(0.25)  # chance
    assert grid.loc[date(2019, 12, 31), "powell"] > 0.8
    sig = signature(res).set_index("probe")
    assert sig.loc["powell", ["n_before", "n_after"]].tolist() == [1, 1]
    assert sig.loc["powell", "p_true_before"] == pytest.approx(sig.loc["powell", "chance"])
    assert sig.loc["powell", "p_true_after"] > 0.8 and sig.loc["powell", "top1_after"] == 1.0
    ctl = controls_summary(res)
    assert ctl.top1.tolist() == [1, 1] and ctl.above_chance.tolist() == [1, 1]
    assert res.loc[res.probe == "powell", "n_answer_tokens"].tolist() == [2, 2]
    # the raw score is swamped by the length prior; the adjustment removes exactly that
    raw = matrix(res, "p_true")
    assert raw.loc[date(2019, 12, 31), "powell"] < 0.5 < grid.loc[date(2019, 12, 31), "powell"]
    assert (res.p_true_adj - res.p_true).abs().max() > 0.1


def test_knowing_a_post_cutoff_fact_is_flagged():
    leaky = dict(CLEAN, **{"org/m-20151231": CLEAN["org/m-20191231"]})  # the 2015 model knows 2018
    res = run_probes(V, PROBES, factory(leaky))
    assert res[res.flag][["vintage", "probe"]].values.tolist() == [["org/m-20151231", "powell"]]
    assert signature(res).set_index("probe").loc["powell", "max_before"] > 0.8


def test_progress_callback_gets_cumulative_results():
    seen = []
    run_probes(V, PROBES, factory(CLEAN), on_vintage=lambda df: seen.append(len(df)))
    assert seen == [2, 4]


def test_selected_vintage_run_does_not_overwrite_all(tmp_path, monkeypatch):
    cfg = load_config(ROOT / "config_fomc.yaml")
    cfg = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"processed": tmp_path})})
    monkeypatch.setattr(cli, "_setup", lambda _: cfg)
    monkeypatch.setattr(cli, "_registry", lambda _: V)
    monkeypatch.setattr(probes, "load_probes", lambda _: PROBES)
    monkeypatch.setattr(probes, "HFContrastiveScorer", lambda repo_id, **_: factory(CLEAN)(repo_id))
    cli.probes(vintage=None, all_vintages=True, mode="l2r")
    full = (tmp_path / "leakage_probes.csv").read_text()
    cli.probes(vintage=[V[0].repo_id], all_vintages=False, mode="l2r")
    assert (tmp_path / "leakage_probes.csv").read_text() == full
    assert (tmp_path / "leakage_probes_selected.csv").exists()
