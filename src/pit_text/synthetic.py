"""SYNTHETIC smoke-test data. Not real data. Not for research use.

Generates tiny fake "statements", fake "minutes" and a fake surprise CSV so the
plumbing can be run end to end. Three independent markers keep it from being
mistaken for real data: every filename starts with ``SYNTHETIC_``, every text
starts with ``MARKER``, and every record has ``synthetic=True`` (a ``Store``
refuses to mix synthetic and real records, and output files inherit the prefix).

The fake path surprise is built to depend on a hidden "tone" that also drives
word choice, so a working pipeline should find *some* text signal. That is a
property of the generator and says nothing about the real world.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

MARKER = "[SYNTHETIC SMOKE-TEST TEXT - NOT REAL DATA]"

HAWKISH = [
    "Inflation risks are tilted to the upside and warrant continued vigilance.",
    "The committee remains focused on withdrawal of accommodation.",
    "Price pressures are broad based and persistent.",
    "Further tightening may be needed to anchor expectations.",
]
DOVISH = [
    "Growth impulses remain weak and need continued policy support.",
    "The committee will remain accommodative as long as necessary.",
    "Inflation is expected to ease, opening space to support the recovery.",
    "Ample liquidity will be maintained to revive demand.",
]
NEUTRAL = [
    "The committee reviewed domestic and global macroeconomic conditions.",
    "Monsoon outcomes and food prices will be monitored closely.",
    "Credit growth and transmission were discussed by members.",
    "The outlook is subject to the usual uncertainties.",
]


def generate(data_dir: Path, start_year: int = 2017, end_year: int = 2024, seed: int = 0,
             tz: str = "America/New_York") -> None:
    """Write 4 fake meetings per year into ``data_dir/raw`` and ``data_dir/surprises``."""
    rng = np.random.default_rng(seed)
    raw, sur = Path(data_dir) / "raw", Path(data_dir) / "surprises"
    raw.mkdir(parents=True, exist_ok=True)
    sur.mkdir(parents=True, exist_ok=True)
    for old in raw.glob("SYNTHETIC_*"):
        old.unlink()
    zone, rows = ZoneInfo(tz), []
    for year in range(start_year, end_year + 1):
        for month in (2, 5, 8, 11):
            when = datetime(year, month, int(rng.integers(3, 9)), 10, 0, tzinfo=zone)
            tone = float(rng.uniform(-1, 1))  # >0 hawkish
            p = [0.25 + 0.2 * tone, 0.25 - 0.2 * tone, 0.5]

            def body(n: int) -> str:
                pools = rng.choice(3, size=n, p=p)
                return " ".join(str(rng.choice([HAWKISH, DOVISH, NEUTRAL][k])) for k in pools)

            (raw / f"SYNTHETIC_{when:%Y-%m-%d}_statement.txt").write_text(f"{MARKER}\n{body(14)}\n")
            (raw / f"SYNTHETIC_{when:%Y-%m-%d}_minutes.txt").write_text(f"{MARKER}\n{body(24)}\n")
            # Fake decision: the rate moves with tone, the stated stance changes at
            # the extremes. The fake target surprise is independent noise, i.e.
            # orthogonal to the fake path surprise, as the real factors are.
            rate_change = 25 * int(np.clip(round(1.5 * tone + float(rng.normal(0, 0.5))), -2, 2))
            stance = "tighter" if tone > 0.6 else "looser" if tone < -0.6 else "none"
            rows.append(
                {
                    "event_datetime": when.isoformat(),
                    "target": round(float(rng.normal(0, 5)), 3),
                    "path": round(4.0 * tone + 0.02 * rate_change + float(rng.normal(0, 1.5)), 3),
                    "rate_change_bps": rate_change,
                    "stance_change": stance,
                    "synthetic": True,
                }
            )
    pd.DataFrame(rows).to_csv(sur / "SYNTHETIC_surprises.csv", index=False)
