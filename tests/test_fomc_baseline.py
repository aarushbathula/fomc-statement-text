from pathlib import Path

import numpy as np
import pandas as pd

from pit_text.analysis.fomc_baseline import common_events, run_baseline
from pit_text.config import load_config
from pit_text.ingest.fomc import build_fomc
from pit_text.ingest.surprises import load_surprises


def inputs(tmp_path):
    cfg = load_config(Path(__file__).parents[1] / "config_fomc.yaml")
    cfg = cfg.model_copy(update={"expanding": cfg.expanding.model_copy(update={"min_train": 8})})
    dates = pd.date_range("2001-01-01", periods=13, freq="45D")
    rng = np.random.default_rng(9)
    merged = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "in_sample": True,
        "event_datetime": [d.tz_localize("America/New_York").replace(hour=14).isoformat() for d in dates],
        "target": rng.normal(size=len(dates)), "path": rng.normal(size=len(dates)),
        "rate_change_bps": rng.choice([-25., 0., 25.], len(dates)),
        "guidance_change": rng.integers(0, 2, len(dates)), "stance_change": "none"})
    cols = [c for values in cfg.phrases.measures.values() for c in values]
    for c in cols:
        merged[c] = rng.normal(size=len(dates))
    sentences = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "sent_idx": 0,
                              "text": [f"economy inflation employment rates {['hawkish', 'dovish', 'steady'][i % 3]}"
                                       for i in range(len(dates))]})
    docs, sur, phrases = build_fomc(merged, sentences)
    path = tmp_path / "surprises.csv"
    sur.to_csv(path, index=False)
    surprises = load_surprises(path, cfg.label_lag, cfg.timezone, cfg.first_test.decision_categoricals)
    return cfg, docs, surprises, phrases, cols


def test_common_filter_records_missing_feature(tmp_path):
    cfg, docs, surprises, phrases, cols = inputs(tmp_path)
    bad = phrases.copy()
    bad.loc[0, cols[0]] = np.nan
    kept, dropped = common_events(cfg, docs, surprises, [(phrases, cols), (bad, cols)])
    assert len(kept) == len(surprises) - 1
    assert dropped[0]["reason"] == "nonfinite_phrase_features"


def test_all_measures_and_designs_use_identical_events(tmp_path):
    cfg, docs, surprises, phrases, cols = inputs(tmp_path)
    table, preds, dropped = run_baseline(cfg, docs, surprises, phrases, phrases, tmp_path / "result")
    expected = set(preds.event_id)
    assert len(expected) == 5
    assert all(set(group.event_id) == expected for _, group in preds.groupby(["design", "target", "measure"]))
    assert set(dropped.reason) == {"fewer_than_8_available_training_labels"}
    assert len(dropped) == 8
    assert set(table.target) == {"path", "abs_path"}
    assert set(table.measure) == {"tfidf", "novelty", "revival"}
    assert set(table.design) == {"original_spec", "posthoc_controls_only", "posthoc_text_pit_only",
                                 "posthoc_controls_unpenalised"}
    assert set(table.loc[table.post_hoc, "design"]) == {"posthoc_controls_only", "posthoc_text_pit_only",
                                                       "posthoc_controls_unpenalised"}
    assert (tmp_path / "result" / "event_predictions.csv").exists()


def test_each_posthoc_design_changes_one_thing(tmp_path):
    cfg, docs, surprises, phrases, cols = inputs(tmp_path)
    rebuilt = phrases.copy()
    rebuilt[cols] = rebuilt[cols] * -1.0 + 0.5
    table, preds, _ = run_baseline(cfg, docs, surprises, phrases, rebuilt, tmp_path / "result")
    t = table.set_index(["design", "target", "measure"])
    for target in ("path", "abs_path"):
        orig, ctrl, text = (t.loc[(d, target)] for d in
                            ("original_spec", "posthoc_controls_only", "posthoc_text_pit_only"))
        # Text construction only: same controls, so the decision-only fit and TF-IDF are unchanged.
        assert (text["decision"] == orig["decision"]).all()
        assert np.allclose(text["r2_decision_only"], orig["r2_decision_only"])
        assert np.isclose(text.loc["tfidf", "r2_gain"], orig.loc["tfidf", "r2_gain"])
        # Controls only: fewer decision columns, same text features.
        assert (ctrl["decision"] != orig["decision"]).all()
        assert ctrl["decision"].str.count(r"\+").eq(0).all()


def test_stance_revised_design_runs_on_signed_path_only(tmp_path):
    cfg, docs, surprises, phrases, cols = inputs(tmp_path)
    table, preds, _ = run_baseline(cfg, docs, surprises, phrases, phrases, tmp_path / "result", surprises)
    revised = table[table.design == "posthoc_stance_revised"]
    assert set(revised.target) == {"path"} and revised.post_hoc.all()
    orig = table[(table.design == "original_spec") & (table.target == "path")].set_index("measure")
    # Identical codes give identical results.
    assert np.allclose(revised.set_index("measure").loc[orig.index, "r2_gain"], orig["r2_gain"])
