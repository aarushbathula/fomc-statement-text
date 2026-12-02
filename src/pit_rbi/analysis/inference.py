"""Uncertainty for an out-of-sample R² gain. Evaluation only.

Compares two sets of scored out-of-sample predictions on the same events. The
interval is a circular moving-block bootstrap over events (blocks keep nearby
meetings together). ``cw_t`` is the Clark-West (2007) statistic for nested
models: under the null the larger model pays for estimating useless
coefficients, so a raw gain of zero is too strict a hurdle. It was derived for
least squares; with ridge treat it as approximate.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import norm


def gain_inference(base: pd.DataFrame, full: pd.DataFrame, block: int = 8, n_boot: int = 5000,
                   seed: int = 0) -> Dict[str, float]:
    """Gain of ``full`` over ``base`` in R² (vs base's expanding-mean benchmark)."""
    m = base.merge(full, on="event_id", suffixes=("_0", "_1"), validate="one_to_one").sort_values("event_datetime_0")
    if len(m) < 2:
        return {k: float("nan") for k in ("gain", "gain_lo", "gain_hi", "cw_t", "cw_p")}
    y = m["y_true_0"].to_numpy()
    y0, y1 = m["y_pred_0"].to_numpy(), m["y_pred_1"].to_numpy()
    d = (y - y0) ** 2 - (y - y1) ** 2
    b = (y - m["y_bench_0"].to_numpy()) ** 2
    n, block = len(m), min(block, len(m))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, -(-n // block)))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]
    boot = d[idx].sum(1) / b[idx].sum(1)
    f = d + (y0 - y1) ** 2
    se = f.std(ddof=1) / np.sqrt(n)
    t = float(f.mean() / se) if se > 0 else float("nan")
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"gain": float(d.sum() / b.sum()), "gain_lo": float(lo), "gain_hi": float(hi),
            "cw_t": t, "cw_p": float(norm.sf(t))}
