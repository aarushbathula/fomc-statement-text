from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pit_text import cli
from pit_text.analysis.inference import gain_inference
from pit_text.asof import Store
from pit_text.baselines.table import TableFeaturizer
from pit_text.config import load_config
from pit_text.ingest.documents import load_documents, save_documents
from pit_text.ingest.fomc import build_fomc
from pit_text.ingest.surprises import decision_feature_names, load_surprises, require_decision_columns
from pit_text.models.expanding import RidgeWindowModel, oos_r2, run_expanding

CFG = load_config(Path(__file__).parents[1] / "config_fomc.yaml")


def _inputs(n=30, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.date_range("2001-02-01", periods=n, freq="45D")
    m = pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "in_sample": True,
                      "event_datetime": [x.tz_localize("America/New_York").replace(hour=14).isoformat(sep=" ") for x in d],
                      "target": rng.normal(size=n), "path": rng.normal(size=n),
                      "rate_change_bps": rng.choice([-25.0, 0.0, 25.0], n), "guidance_change": rng.integers(0, 2, n),
                      "stance_change": rng.choice(["none", "tighter", "looser", "ambiguous"], n),
                      "share_new_dev": rng.normal(size=n)})
    s = pd.DataFrame({"date": np.repeat(d.date, 2), "sent_idx": [1, 0] * n,
                      "text": [f"{w} {i}." for i in range(n) for w in ("second", "first")]})
    return m, s


def _store(tmp_path, m, s):
    docs, sur, ph = build_fomc(m, s)
    save_documents(docs, tmp_path / "d.parquet")
    sur.to_csv(tmp_path / "s.csv", index=False)
    ph.to_csv(tmp_path / "p.csv", index=False)
    ft = CFG.first_test
    names = decision_feature_names(ft.decision_columns, ft.decision_categoricals)
    surprises = load_surprises(tmp_path / "s.csv", CFG.label_lag, CFG.timezone, ft.decision_categoricals)
    require_decision_columns(surprises, names)
    return Store(load_documents(tmp_path / "d.parquet"), surprises, target_column=ft.target, decision_columns=names,
                 input_doc_types=CFG.events.input_doc_types, input_tolerance=CFG.input_tolerance,
                 local_tz=CFG.timezone), names


def test_each_event_gets_only_its_own_statement_and_never_in_its_corpus(tmp_path):
    m, s = _inputs()
    m.loc[3, "in_sample"] = False
    store, names = _store(tmp_path, m, s)
    assert len(store.schedule()) == 29
    assert names == ["rate_change_bps", "stance_change=tighter", "stance_change=looser", "stance_change=ambiguous"]
    for e in store.schedule():
        (doc,) = store.event_inputs(e).docs
        assert doc.available_at == e.event_datetime
        assert doc.text.startswith("first") and "second" in doc.text
        assert doc.doc_id not in {d.doc_id for d in store.asof(e.event_datetime).documents()}


def test_date_mismatch_and_missing_text_raise():
    m, s = _inputs()
    bad = m.copy()
    bad.loc[0, "date"] = "2001-02-02"
    with pytest.raises(ValueError):
        build_fomc(bad, s)
    with pytest.raises(ValueError):
        build_fomc(m, s.iloc[2:])


def test_table_measure_runs_and_future_rows_do_not_change_the_past(tmp_path):
    m, s = _inputs()
    store, names = _store(tmp_path, m, s)

    def run(path):
        f = TableFeaturizer.from_csv("novelty", path, ["share_new_dev"])
        return run_expanding(store, RidgeWindowModel(names, f), 12)

    a = run(tmp_path / "p.csv")
    ph = pd.read_csv(tmp_path / "p.csv")
    ph.loc[20:, "share_new_dev"] *= -50
    ph.to_csv(tmp_path / "p2.csv", index=False)
    b = run(tmp_path / "p2.csv")
    assert len(a) == 18
    assert (a["y_pred"][:8] == b["y_pred"][:8]).all() and a["y_pred"][8] != b["y_pred"][8]


def test_table_rejects_missing_values_and_columns(tmp_path):
    pd.DataFrame({"doc_id": ["a"], "x": [np.nan]}).to_csv(tmp_path / "p.csv", index=False)
    for col in ("x", "y"):
        with pytest.raises(ValueError):
            TableFeaturizer.from_csv("t", tmp_path / "p.csv", [col])


def _preds(y, p):
    n = len(y)
    return pd.DataFrame({"event_id": range(n), "event_datetime": pd.date_range("2000", periods=n),
                         "y_true": y, "y_pred": p, "y_bench": 0.0})


def test_gain_inference():
    rng = np.random.default_rng(0)
    y = rng.normal(size=160)
    base = _preds(y, np.zeros(160))
    good = gain_inference(base, _preds(y, 0.5 * y))
    assert np.isclose(good["gain"], oos_r2(_preds(y, 0.5 * y)) - oos_r2(base))
    assert 0 < good["gain_lo"] < good["gain"] < good["gain_hi"] and good["cw_p"] < 0.01
    noise = gain_inference(base, _preds(y, 0.3 * rng.normal(size=160)))
    assert noise["gain_lo"] < 0 and noise["cw_p"] > 0.01
    same = gain_inference(base, base)
    assert same["gain"] == 0 and same["gain_lo"] == same["gain_hi"] == 0


def test_every_configured_test_runs_through_the_cli_path(tmp_path, monkeypatch):
    m, s = _inputs()
    docs, sur, ph = build_fomc(m, s)
    save_documents(docs, tmp_path / "d.parquet")
    sur.to_csv(tmp_path / "s.csv", index=False)
    ph.to_csv(tmp_path / "p.csv", index=False)
    paths = CFG.paths.model_copy(update={"surprises": tmp_path / "s.csv", "processed": tmp_path})
    cfg = CFG.model_copy(update={
        "paths": paths,
        "expanding": CFG.expanding.model_copy(update={"min_train": 20}),
        "unconstrained": CFG.unconstrained.model_copy(update={"enabled": False}),
        "phrases": CFG.phrases.model_copy(update={"table": tmp_path / "p.csv",
                                                  "measures": {"novelty": ["share_new_dev"]}}),
    })
    monkeypatch.setattr(cli, "_registry", lambda cfg: [])
    monkeypatch.setattr(cli, "EmbeddingFeaturizer", lambda *a: TableFeaturizer.from_csv(
        "chrono", tmp_path / "p.csv", ["share_new_dev"]))
    for ft in (cfg.first_test, *cfg.secondary_tests):
        t = cli._first_test(cfg, tmp_path / "d.parquet", ft, f"_{ft.target}")
        assert (t["target"] == ft.target).all() and t["r2_gain"].notna().all()


def test_smoke_config_has_no_phrases():
    assert CFG.phrases is not None
    assert CFG.for_smoke().phrases is None
