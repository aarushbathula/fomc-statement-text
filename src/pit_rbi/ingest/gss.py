"""Point-in-time Gürkaynak-Sack-Swanson (2005) target and path factors for FOMC
statements, from the SF Fed's U.S. Monetary Policy Event-Study Database (USMPD).

The factor math is a port of the SF Fed's ``gss.R`` (Bauer, 2026): standardise
the five futures surprises MP1, MP2, ED2, ED3, ED4; take the first two
principal components; rotate them so the second has no effect on MP1; scale the
target factor to move MP1 one-for-one and the path factor to have the same
effect on ED4 as the target factor.

``gss.R`` fits all of that on the full sample, so a 2005 path surprise depends
on loadings estimated with data up to today. ``pit_gss`` instead gives each
event the factors from a fit on events *strictly before it*: means, standard
deviations, principal components, rotation and both scale factors. The event's
own futures moves are only projected onto those loadings, never used to fit
them. ``full_sample_gss`` reproduces ``gss.R`` and is for comparison only.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FUTURES = ["MP1", "MP2", "ED2", "ED3", "ED4"]
USMPD_TZ = "America/New_York"


def load_usmpd_statements(path: Path) -> pd.DataFrame:
    """The ``Statements`` sheet: one row per statement, ``event_datetime`` in ET
    with offset, and the five futures surprises (percentage points)."""
    df = pd.read_excel(path, sheet_name="Statements")
    out = pd.DataFrame({"event_datetime": pd.to_datetime(df["date_time"]).dt.tz_localize(USMPD_TZ)})
    out["unscheduled"] = df["Unscheduled"].astype(int)
    out[FUTURES] = df[FUTURES].astype(float)
    out = out.dropna(subset=FUTURES).sort_values("event_datetime").reset_index(drop=True)
    if out["event_datetime"].duplicated().any():
        raise ValueError(f"{path}: duplicate statement timestamps")
    return out


@dataclass(frozen=True)
class GSSFit:
    mean: np.ndarray
    sd: np.ndarray
    projection: np.ndarray  # standardised futures -> rotated factors (Z), 5 x 2
    target_scale: float
    path_scale: float

    def transform(self, futures: np.ndarray) -> np.ndarray:
        """(n, 5) futures surprises -> (n, 2) [target, path]."""
        z = ((np.atleast_2d(futures) - self.mean) / self.sd) @ self.projection
        return np.column_stack([z[:, 0] * self.target_scale, z[:, 1] * self.path_scale])


def _ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0]


def fit_gss(futures: np.ndarray) -> GSSFit:
    """Fit the GSS rotation on an (n, 5) array ordered as ``FUTURES``."""
    fut = np.asarray(futures, dtype=float)
    mean, sd = fut.mean(axis=0), fut.std(axis=0, ddof=1)
    if np.any(sd == 0):
        raise ValueError("a futures series is constant on the fitting sample")
    std = (fut - mean) / sd
    vals, vecs = np.linalg.eigh(np.cov(std, rowvar=False))
    order = np.argsort(vals)[::-1][:2]
    to_f = vecs[:, order] / np.sqrt(vals[order])  # F = std @ to_f, unit-variance PCs

    mp1, ed4 = fut[:, 0], fut[:, 4]
    g = _ols(mp1, std @ to_f)  # MP1 ~ F - 1
    if g[0] < 0:  # sign convention: target positively related to MP1
        to_f, g = -to_f, -g
    a1 = 1 / np.sqrt(1 + (g[1] / g[0]) ** 2)
    a2 = a1 * g[1] / g[0]
    b1 = 1 / np.sqrt(1 + (a1 / a2) ** 2)
    b2 = -a1 / a2 * b1
    projection = to_f @ np.array([[a1, b1], [a2, b2]])
    z = std @ projection

    ones = np.ones(len(fut))
    target_scale = _ols(mp1, np.column_stack([ones, z[:, 0]]))[1]
    target = z[:, 0] * target_scale
    c = _ols(ed4, np.column_stack([ones, target, z[:, 1]]))
    return GSSFit(mean, sd, projection, float(target_scale), float(c[2] / c[1]))


def full_sample_gss(events: pd.DataFrame) -> pd.DataFrame:
    """``gss.R``'s output: every event uses loadings fit on all events.
    Contains lookahead; never use as a label."""
    fit = fit_gss(events[FUTURES].to_numpy())
    tp = fit.transform(events[FUTURES].to_numpy())
    return pd.DataFrame({"event_datetime": events["event_datetime"], "target": tp[:, 0], "path": tp[:, 1]})


def pit_gss(events: pd.DataFrame, min_train: int = 40) -> pd.DataFrame:
    """Factors for each event from a fit on events with an earlier timestamp.
    Events with fewer than ``min_train`` earlier events are dropped."""
    events = events.sort_values("event_datetime").reset_index(drop=True)
    times = events["event_datetime"]
    fut = events[FUTURES].to_numpy()
    rows = []
    for i, t in enumerate(times):
        train = (times < t).to_numpy()
        if train.sum() < min_train:
            continue
        fit = fit_gss(fut[train])
        target, path = fit.transform(fut[i])[0]
        rows.append({
            "event_datetime": t,
            "target": target,
            "path": path,
            "n_train": int(train.sum()),
            "fit_through": times[train].max(),
        })
    return pd.DataFrame(rows)
