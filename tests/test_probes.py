from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from pit_rbi.leakage.probes import Probe, is_correct, load_probes, pivot, run_probes, summarise
from pit_rbi.schemas import Vintage

ROOT = Path(__file__).resolve().parents[1]
V = [Vintage(repo_id="org/m-20151231", cutoff=date(2015, 12, 31)),
     Vintage(repo_id="org/m-20191231", cutoff=date(2019, 12, 31))]
PROBES = [
    Probe(id="rajan", text="Raghuram [MASK] became governor.", answers=["Rajan"], fact_date=date(2013, 8, 6)),
    Probe(id="das", text="Shaktikanta [MASK] became governor.", answers=["Das"], fact_date=date(2018, 12, 11)),
    Probe(id="malhotra", text="Sanjay [MASK] became governor.", answers=["Malhotra"], fact_date=date(2024, 12, 9)),
]


def filler_factory(knows):
    def factory(repo_id):
        return lambda text, top_k: [" " + a for a in knows[repo_id]][:top_k] + ["the"]
    return factory


def test_shipped_probe_file_is_valid_and_covers_the_starter_set():
    probes = load_probes(ROOT / "probes.yaml")
    ids = {p.id for p in probes}
    assert {"rbi_gov_rajan", "rbi_gov_patel", "rbi_gov_das", "rbi_gov_malhotra", "rbi_fit_target"} <= ids
    assert any(p.id.startswith("us_") for p in probes)
    assert all(p.text.count("[MASK]") == 1 for p in probes)


def test_probe_needs_exactly_one_mask():
    with pytest.raises(ValueError):
        Probe(id="x", text="no mask here", answers=["a"], fact_date=date(2020, 1, 1))


def test_is_correct_accepts_first_wordpiece_only_if_long_enough():
    assert is_correct([" Rajan"], ["Rajan"]) and is_correct(["mal"], ["Malhotra"])
    assert not is_correct(["m", "the"], ["Malhotra"]) and not is_correct([""], ["Das"])


def test_clean_vintages_pass_pre_cutoff_and_fail_post_cutoff():
    knows = {"org/m-20151231": ["Rajan"], "org/m-20191231": ["Rajan", "Das"]}
    res = run_probes(V, PROBES, filler_factory(knows))
    assert len(res) == 6 and not res.flag.any()
    s = summarise(res).set_index("vintage")
    assert s.loc["org/m-20151231", ["n_pre", "pre_cutoff_acc", "n_post", "post_cutoff_acc"]].tolist() == [1, 1.0, 2, 0.0]
    assert s.loc["org/m-20191231", ["n_pre", "pre_cutoff_acc", "n_post", "post_cutoff_acc"]].tolist() == [2, 1.0, 1, 0.0]


def test_post_cutoff_pass_is_flagged():
    knows = {"org/m-20151231": ["Rajan", "Das"], "org/m-20191231": ["Rajan", "Das"]}  # 2015 model knows 2018
    res = run_probes(V, PROBES, filler_factory(knows))
    flagged = res[res.flag]
    assert flagged[["vintage", "probe"]].values.tolist() == [["org/m-20151231", "das"]]
    assert pivot(res).loc["org/m-20151231", "das"] == "LEAK?"
    assert "das" in summarise(res).set_index("vintage").loc["org/m-20151231", "flagged"]
