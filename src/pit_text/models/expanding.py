"""Expanding-window fit/predict harness.

For each event ``t`` in order: open ``AsOf(t)``, fit on everything whose label
was known before ``t``, predict at ``t`` from the event's own inputs, record the
out-of-sample prediction. There is no code path that fits once on the full
sample, and hyperparameters are chosen *inside* each window by time-series CV
on the past only, so there is no full-sample tuning to leak through either.

The harness never touches realised outcomes for the event it predicts; scoring
happens afterwards in ``score`` via ``Store.realised_for_evaluation``.
"""
from __future__ import annotations

import json
import logging
from typing import Callable, List, Optional, Protocol, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..asof import AsOf, Fitted, Store
from ..schemas import Example

log = logging.getLogger(__name__)

Transform = Callable[[Sequence[Example]], np.ndarray]
Predictor = Callable[[Sequence[Example]], np.ndarray]


class Featurizer(Protocol):
    """Text -> numbers. ``fit`` pulls its own corpus through ``asof``."""

    name: str

    def fit(self, asof: AsOf) -> Fitted[Transform]: ...


class WindowModel(Protocol):
    def fit(self, asof: AsOf, train: Sequence[Example], y: np.ndarray) -> Fitted[Predictor]: ...


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float, n_free: int = 0):
    """Standardise, then ridge with the first ``n_free`` columns and the intercept unpenalised."""
    if n_free == 0:
        pipe = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(X, y)
        return pipe.predict
    scaler = StandardScaler().fit(X)

    def augment(Z: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(Z)), scaler.transform(Z)])

    A = augment(X)
    penalty = np.diag([0.0] * (1 + n_free) + [alpha] * (X.shape[1] - n_free))
    beta = np.linalg.lstsq(A.T @ A + penalty, A.T @ y, rcond=None)[0]
    return lambda Z: augment(Z) @ beta


def select_alpha(X: np.ndarray, y: np.ndarray, alphas: Sequence[float], n_splits: int, n_free: int = 0) -> float:
    """Pick the ridge penalty by time-series CV on the rows given (the past).

    Folds are ordered in time (train on earlier rows, validate on later ones),
    and the scaler is refit inside each fold. With too few rows to split, fall
    back to the middle of the grid, a choice that does not depend on any data.
    """
    n_splits = min(n_splits, len(y) - 1)
    if n_splits < 2 or len(alphas) == 1:
        return float(alphas[len(alphas) // 2])
    sse = np.zeros(len(alphas))
    for tr, va in TimeSeriesSplit(n_splits=n_splits).split(X):
        for i, a in enumerate(alphas):
            predict = fit_ridge(X[tr], y[tr], a, n_free)
            sse[i] += float(np.sum((predict(X[va]) - y[va]) ** 2))
    return float(alphas[int(np.argmin(sse))])


class RidgeWindowModel:
    """Ridge on [decision regressors | text features], everything fit per window.

    Per window, in order: featurizer (vocab / topics / PCA basis / encoder
    choice) -> scaler -> penalty by time-series CV -> coefficients. Each uses
    only rows from ``AsOf(t)``. ``featurizer=None`` gives the decision-only
    benchmark through the identical code path.
    """

    def __init__(
        self,
        decision_columns: Sequence[str],
        featurizer: Optional[Featurizer] = None,
        alphas: Sequence[float] = (0.01, 0.1, 1.0, 10.0, 100.0),
        cv_splits: int = 3,
        orthogonality_warn_below: float = 0.05,
        penalize_decision: bool = True,
    ):
        if not decision_columns and featurizer is None:
            raise ValueError("model has no regressors")
        self.orthogonality_warn_below = orthogonality_warn_below
        self._warned: set = set()
        self.decision_columns = tuple(decision_columns)
        self.featurizer = featurizer
        self.alphas = tuple(alphas)
        self.cv_splits = cv_splits
        self.n_free = 0 if penalize_decision else len(self.decision_columns)

    def fit(self, asof: AsOf, train: Sequence[Example], y: np.ndarray) -> Fitted[Predictor]:
        asof.guard(train)
        t = asof.t
        text = self.featurizer.fit(asof) if self.featurizer is not None else None

        def design(examples: Sequence[Example]) -> np.ndarray:
            parts = []
            if self.decision_columns:
                parts.append(np.array([ex.decision_vector(self.decision_columns) for ex in examples], dtype=float))
            if text is not None:
                parts.append(np.asarray(text.at(t)(examples), dtype=float))
            return np.hstack(parts)

        X = design(train)
        weak = self._check_decision_columns(X, y)
        alpha = select_alpha(X, y, self.alphas, self.cv_splits, self.n_free)
        predict = fit_ridge(X, y, alpha, self.n_free)
        meta = {"alpha": alpha, "n_features": int(X.shape[1]), "near_orthogonal": ",".join(weak)}
        if text is not None:
            meta.update({f"text_{k}": v for k, v in text.meta.items()})
        return asof.stamp(lambda examples: predict(design(examples)), **meta)

    def _check_decision_columns(self, X: np.ndarray, y: np.ndarray) -> List[str]:
        """Flag decision columns that cannot act as a control for ``y``.

        A regressor that is orthogonal to the dependent variable *by construction*
        (the target factor vs the path factor) makes "text explains y beyond the
        decision" trivially true. The check uses the training window only, so it
        is itself point-in-time. Logged once per column; every window's flags are
        in the prediction's ``params``.
        """
        weak = []
        for c, r in decision_correlations(X, y, self.decision_columns).items():
            if abs(r) >= self.orthogonality_warn_below:
                continue
            weak.append(c)
            if c not in self._warned:
                self._warned.add(c)
                what = "is constant" if r != r else f"has |corr| = {abs(r):.3f} < {self.orthogonality_warn_below}"
                log.warning(
                    "decision column %r %s with the dependent variable on the training window (n=%d). "
                    "If it is orthogonal to the target by construction it is not a usable control.",
                    c, what, len(y),
                )
        return weak


def decision_correlations(X: np.ndarray, y: np.ndarray, columns: Sequence[str]) -> dict:
    """corr(column, y) on the rows given; NaN when either side is constant."""
    out = {}
    for j, c in enumerate(columns):
        x = X[:, j]
        out[c] = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
    return out


def run_expanding(store: Store, model: WindowModel, min_train: int, label: str = "") -> pd.DataFrame:
    """One out-of-sample prediction per event with at least ``min_train`` past labels.

    ``y_bench`` is the mean of the training labels, i.e. the expanding
    historical-mean forecast, recorded here because it too must be computed
    from the past only.
    """
    rows: List[dict] = []
    for event in store.schedule():
        t = event.event_datetime
        asof = store.asof(t)
        x_t = store.event_inputs(event)
        if not x_t.docs:
            log.warning("[%s] skip %s: no input documents", label, event.event_id)
            continue
        pairs = [(ex, y) for ex, y in asof.training_examples() if ex.docs]
        if len(pairs) < min_train:
            log.info("[%s] skip %s: %d labelled past events < min_train=%d", label, event.event_id, len(pairs), min_train)
            continue
        train = [ex for ex, _ in pairs]
        y = np.array([v for _, v in pairs], dtype=float)
        fitted = model.fit(asof, train, y)
        rows.append(
            {
                "event_id": event.event_id,
                "event_datetime": t,
                "y_pred": float(fitted.at(t)([x_t])[0]),
                "y_bench": float(y.mean()),
                "n_train": len(y),
                "fit_asof": fitted.fit_asof,
                "params": json.dumps(fitted.meta, sort_keys=True, default=str),
            }
        )
    return pd.DataFrame(rows, columns=["event_id", "event_datetime", "y_pred", "y_bench", "n_train", "fit_asof", "params"])


def score(preds: pd.DataFrame, store: Store) -> pd.DataFrame:
    """Attach realised outcomes. Evaluation only; runs after all predictions exist."""
    realised = store.realised_for_evaluation()
    return preds.assign(y_true=preds["event_id"].map(realised))


def oos_r2(scored: pd.DataFrame) -> float:
    """1 - SSE(model) / SSE(expanding historical mean)."""
    if scored.empty:
        return float("nan")
    sse = float(((scored["y_true"] - scored["y_pred"]) ** 2).sum())
    sse_bench = float(((scored["y_true"] - scored["y_bench"]) ** 2).sum())
    return 1.0 - sse / sse_bench if sse_bench > 0 else float("nan")
