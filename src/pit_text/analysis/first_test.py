"""The first test.

Question: do text measures of the announcement explain the *path* surprise
beyond the rate decision itself? The surprise is the GSS path factor from
USMPD fed funds and Eurodollar/SOFR futures.

For each text measure, two expanding-window regressions of the path surprise:

  (a) decision regressors only            (``spec.decision_columns``)
  (b) decision regressors + text features

and the out-of-sample R² gain of (b) over (a). Both are scored against the
expanding historical mean on the same events. Every number in the table is out
of sample: featurizers, scalers, penalties and coefficients are refit per
window from ``AsOf(t)``, so the gain cannot come from lookahead, except for the
row explicitly labelled CONTAMINATED, whose encoder has seen the future. The
Chrono-vs-CONTAMINATED difference is the contamination estimate.

The decision regressors come from the surprise CSV and are set in config_fomc.yaml
(``first_test.decision_columns`` / ``decision_categoricals``). The default is
the actual policy-rate change plus a stance-change categorical. The *target
surprise* is deliberately not the default: the path factor is orthogonal to the
target factor by construction, so "beyond the target surprise" would be an
empty hurdle. The model warns when a decision column is near-orthogonal to the
dependent variable on a training window.

To change the regression, edit ``RegressionSpec`` / ``make_model``; the harness
does not care what the model is as long as it fits through ``AsOf``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import pandas as pd

from ..asof import Store
from ..models.expanding import Featurizer, RidgeWindowModel, WindowModel, oos_r2, run_expanding, score
from .inference import gain_inference


@dataclass(frozen=True)
class RegressionSpec:
    # Names of decision regressors on each event (see
    # ingest.surprises.decision_feature_names). No default on purpose: "the
    # rate decision" is a modelling choice that should be visible at the call.
    decision_columns: Tuple[str, ...]
    alphas: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
    cv_splits: int = 3
    min_train: int = 24
    orthogonality_warn_below: float = 0.05
    penalize_decision: bool = True

    def make_model(self, featurizer: Optional[Featurizer]) -> WindowModel:
        return RidgeWindowModel(self.decision_columns, featurizer, self.alphas, self.cv_splits,
                                self.orthogonality_warn_below, self.penalize_decision)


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
                "decision": "+".join(spec.decision_columns),
                "n_oos": len(full),
                "r2_decision_only": r2_a,
                "r2_decision_plus_text": r2_b,
                "r2_gain": r2_b - r2_a,
                **{k: v for k, v in gain_inference(base, full).items() if k != "gain"},
                "point_in_time": "CONTAMINATED" not in f.name,
                "synthetic_data": store.synthetic,
            }
        )
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)
