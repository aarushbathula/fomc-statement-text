"""STUB of the first real test.

Question: do text measures of the announcement explain the OIS *path* surprise
beyond the rate decision itself?

For each text measure, two expanding-window regressions of the path surprise:

  (a) decision regressors only            (``spec.decision_columns``)
  (b) decision regressors + text features

and the out-of-sample R² gain of (b) over (a). Both are scored against the
expanding historical mean on the same events. Every number in the table is out
of sample: featurizers, scalers, penalties and coefficients are refit per
window from ``AsOf(t)``, so the gain cannot come from lookahead, except for the
row explicitly labelled CONTAMINATED, whose encoder has seen the future. The
Chrono-vs-CONTAMINATED difference is the contamination estimate.

To change the regression, edit ``RegressionSpec`` / ``make_model``; the harness
does not care what the model is as long as it fits through ``AsOf``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import pandas as pd

from ..asof import Store
from ..models.expanding import Featurizer, RidgeWindowModel, WindowModel, oos_r2, run_expanding, score


@dataclass(frozen=True)
class RegressionSpec:
    decision_columns: Tuple[str, ...] = ("target",)
    alphas: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
    cv_splits: int = 3
    min_train: int = 24

    def make_model(self, featurizer: Optional[Featurizer]) -> WindowModel:
        return RidgeWindowModel(self.decision_columns, featurizer, self.alphas, self.cv_splits)


def run_first_test(store: Store, featurizers: Sequence[Featurizer], spec: RegressionSpec) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (summary table, long frame of all OOS predictions)."""
    base = score(run_expanding(store, spec.make_model(None), spec.min_train, "decision_only"), store)
    preds = [base.assign(measure="decision_only")]
    rows = []
    for f in featurizers:
        full = score(run_expanding(store, spec.make_model(f), spec.min_train, f.name), store)
        preds.append(full.assign(measure=f.name))
        common = base[base.event_id.isin(full.event_id)]
        r2_a, r2_b = oos_r2(common), oos_r2(full)
        rows.append(
            {
                "measure": f.name,
                "target": store.target_column,
                "n_oos": len(full),
                "r2_decision_only": r2_a,
                "r2_decision_plus_text": r2_b,
                "r2_gain": r2_b - r2_a,
                "point_in_time": "CONTAMINATED" not in f.name,
                "synthetic_data": store.synthetic,
            }
        )
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)
