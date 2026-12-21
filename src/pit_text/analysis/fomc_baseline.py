"""FOMC baseline designs on the expanding-window harness, without model weights.

Three designs, all scored on the same eligible meetings:

- ``original_spec`` (primary, as fixed in config_fomc.yaml): the configured
  decision controls (rate change plus hand-coded stance / guidance change) and
  the saved phrase measures.
- ``posthoc_controls_only``: rate change only (signed or absolute); text
  features exactly as in the original design. Changes one thing: the controls.
- ``posthoc_text_pit_only``: the configured controls; revival and novelty
  rebuilt from current and earlier text only. Changes one thing: phrase
  construction. TF-IDF is built from the text in every design, so its row here
  is identical to the original by construction.
- ``posthoc_stance_revised``: the original design with the stance codes revised on
  review (``fomc_phrases/data/manual/stance_revisions.csv``); signed path only,
  since the absolute-path controls do not use the stance code.
- ``posthoc_controls_unpenalised``: the original design with the ridge penalty
  applied to the text features only. Changes one thing: the controls are no
  longer shrunk when text is added.

The post-hoc designs were added after the primary results had been seen.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..asof import Store
from ..baselines.table import TableFeaturizer
from ..baselines.tfidf import TfidfFeaturizer
from ..config import load_config
from ..ingest.documents import load_documents
from ..ingest.surprises import decision_feature_names, load_surprises
from .first_test import RegressionSpec, run_first_test
from .inference import gain_inference


def _store(cfg, docs, surprises, target, decision):
    return Store(docs, surprises, target_column=target, decision_columns=decision,
                 input_doc_types=cfg.events.input_doc_types,
                 input_tolerance=cfg.input_tolerance, local_tz=cfg.timezone)


def common_events(cfg, docs, surprises, tables):
    """Apply one feature-availability filter before fitting any specification."""
    store = _store(cfg, docs, surprises, cfg.first_test.target,
                   decision_feature_names(cfg.first_test.decision_columns, cfg.first_test.decision_categoricals))
    indexes = []
    for table, columns in tables:
        if table.doc_id.duplicated().any():
            raise ValueError("duplicate doc_id in feature table")
        absent = set(columns) - set(table.columns)
        if absent:
            raise ValueError(f"missing phrase features: {sorted(absent)}")
        indexes.append((table.set_index("doc_id"), columns))
    keep, dropped = [], []
    by_id = {s.event_id: s for s in surprises}
    for event in store.schedule():
        docset = store.event_inputs(event).docs
        reasons = []
        if len(docset) != 1:
            reasons.append("no_event_document" if not docset else "multiple_event_documents")
        if len(docset) == 1:
            doc_id = docset[0].doc_id
            for frame, columns in indexes:
                if doc_id not in frame.index:
                    reasons.append("missing_phrase_row")
                elif not np.isfinite(frame.loc[doc_id, list(columns)].to_numpy(dtype=float)).all():
                    reasons.append("nonfinite_phrase_features")
        if reasons:
            dropped.append({"event_id": event.event_id, "event_datetime": event.event_datetime,
                            "reason": ";".join(sorted(set(reasons)))})
        else:
            keep.append(by_id[event.event_id])
    return keep, dropped


def run_baseline(cfg, docs, surprises, original, sensitivity, output_dir, revised=None):
    """Run both outcomes and both designs on exactly the same event population."""
    groups = cfg.phrases.measures
    all_columns = list(dict.fromkeys(c for cols in groups.values() for c in cols))
    selected, dropped = common_events(cfg, docs, surprises,
                                      [(original, all_columns), (sensitivity, all_columns)])
    if len(selected) <= cfg.expanding.min_train:
        raise ValueError("not enough common events for the configured warm-up")
    summary, predictions, event_sets = [], [], []
    targets = (cfg.first_test, *cfg.secondary_tests)
    designs = [("original_spec", original, True, "full_corpus_vocabulary", False, True, selected, targets),
               ("posthoc_controls_only", original, False, "full_corpus_vocabulary", True, True, selected, targets),
               ("posthoc_text_pit_only", sensitivity, True, "current_and_past_vocabulary", True, True, selected,
                targets),
               ("posthoc_controls_unpenalised", original, True, "full_corpus_vocabulary", True, False, selected,
                targets)]
    if revised is not None:
        by_id = {s.event_id: s for s in revised}
        designs.append(("posthoc_stance_revised", original, True, "full_corpus_vocabulary", True, True,
                        [by_id[s.event_id] for s in selected], (cfg.first_test,)))
    for design, features, configured_controls, normalization, post_hoc, penalize_decision, events, fts in designs:
        indexed = features.set_index("doc_id")
        for ft in fts:
            print(f"Evaluating {design}: {ft.target}", flush=True)
            if configured_controls:
                decision = decision_feature_names(ft.decision_columns, ft.decision_categoricals)
            else:
                decision = ["rate_change_bps" if ft.target == "path" else "abs_rate_change_bps"]
            store = _store(cfg, docs, events, ft.target, decision)
            phrase = [TableFeaturizer(name, {idx: row.to_numpy(dtype=float)
                                            for idx, row in indexed[cols].iterrows()})
                      for name, cols in groups.items()]
            tf = cfg.tfidf
            featurizers = [TfidfFeaturizer(tf.max_features, tf.min_df, tf.svd_components, tf.refit)] + phrase
            spec = RegressionSpec(tuple(decision), tuple(cfg.expanding.alphas), cfg.expanding.cv_splits,
                                  cfg.expanding.min_train, ft.orthogonality_warn_below, penalize_decision)
            table, preds = run_first_test(store, featurizers, spec)
            by_measure = {name: set(frame.event_id) for name, frame in preds.groupby("measure")}
            expected = by_measure["decision_only"]
            if any(ids != expected for ids in by_measure.values()) or not expected:
                raise ValueError(f"unequal or empty prediction events: {design}, {ft.target}")
            if preds.duplicated(["measure", "event_id"]).any():
                raise ValueError("duplicate prediction for a measure and event")
            if not np.isfinite(preds[["y_true", "y_pred", "y_bench"]].to_numpy(dtype=float)).all():
                raise ValueError("nonfinite outcome, prediction or historical-mean forecast")
            base = preds[preds.measure == "decision_only"]
            for name, frame in preds[preds.measure != "decision_only"].groupby("measure"):
                paired = base.merge(frame, on="event_id", suffixes=("_base", "_full"), validate="one_to_one")
                for col in ("event_datetime", "y_true", "y_bench"):
                    if not (paired[f"{col}_base"] == paired[f"{col}_full"]).all():
                        raise ValueError(f"paired {col} differs for {name}")
                gain = gain_inference(base, frame)["gain"]
                reported = table.loc[table.measure == name, "r2_gain"].iloc[0]
                if not np.isclose(gain, reported, rtol=1e-12, atol=1e-12):
                    raise ValueError(f"paired gain does not match reported gain for {name}")
            event_sets.append(expected)
            # point_in_time is False for every design: the cleaning rules are retrospective.
            summary.append(table.assign(design=design, post_hoc=post_hoc, point_in_time=False,
                                        phrase_normalization=normalization))
            predictions.append(preds.assign(design=design, target=ft.target))
    if any(ids != event_sets[0] for ids in event_sets):
        raise ValueError("outcomes/designs did not use identical out-of-sample events")
    all_predictions = pd.concat(predictions, ignore_index=True)
    warmup = {s.event_id: s for s in selected if s.event_id not in event_sets[0]}
    for s in warmup.values():
        dropped.append({"event_id": s.event_id, "event_datetime": s.event_datetime,
                        "reason": f"fewer_than_{cfg.expanding.min_train}_available_training_labels"})
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_df = pd.concat(summary, ignore_index=True)
    summary_df.to_csv(output_dir / "summary.csv", index=False)
    all_predictions.to_csv(output_dir / "event_predictions.csv", index=False)
    pd.DataFrame(dropped, columns=["event_id", "event_datetime", "reason"]).to_csv(
        output_dir / "dropped_events.csv", index=False)
    return summary_df, all_predictions, pd.DataFrame(dropped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config_fomc.yaml"))
    parser.add_argument("--sensitivity", type=Path, default=Path("data/fomc/phrases_pit_sensitivity.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/fomc/baseline"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    docs = load_documents(cfg.paths.processed / "documents.parquet")
    categoricals = {k: v for ft in (cfg.first_test, *cfg.secondary_tests)
                    for k, v in ft.decision_categoricals.items()}
    surprises = load_surprises(cfg.paths.surprises, cfg.label_lag, cfg.timezone, categoricals)
    result, predictions, dropped = run_baseline(cfg, docs, surprises, pd.read_csv(cfg.phrases.table),
                                                pd.read_csv(args.sensitivity), args.output)
    print(result.to_string(index=False))
    print(f"\n{predictions.event_id.nunique()} common prediction events; {len(dropped)} excluded or warm-up events")
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
