"""Load the high-frequency surprise CSV into ``Surprise`` records.

Expected columns: ``event_datetime``, ``target``, ``path``. Any further numeric
columns are kept as ``extras`` (usable as decision regressors). An optional
boolean ``synthetic`` column marks generated smoke-test data.

``available_at`` is set to ``event_datetime + label_lag``: a surprise is a
market move measured over a window *after* the announcement, so it cannot be a
training label for anything until that window has closed.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import List
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import BaseModel, ConfigDict

from ..schemas import Surprise


class SurpriseRow(BaseModel):
    """One CSV row as written by the researcher, before timezone handling."""

    model_config = ConfigDict(extra="allow")

    event_datetime: datetime
    target: float
    path: float
    synthetic: bool = False


def load_surprises(path: Path, label_lag: timedelta, tz: str = "Asia/Kolkata") -> List[Surprise]:
    """Timestamps without a UTC offset are read as local time in ``tz`` (IST)."""
    df = pd.read_csv(path)
    missing = {"event_datetime", "target", "path"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing required columns {sorted(missing)}")
    zone = ZoneInfo(tz)
    out = []
    for raw in df.to_dict(orient="records"):
        row = SurpriseRow.model_validate(raw)
        when = row.event_datetime if row.event_datetime.tzinfo else row.event_datetime.replace(tzinfo=zone)
        extras = {k: float(v) for k, v in (row.model_extra or {}).items()}
        out.append(
            Surprise(
                event_id=f"{when.astimezone(zone):%Y-%m-%dT%H%M}",
                event_datetime=when,
                target=row.target,
                path=row.path,
                extras=extras,
                available_at=when + label_lag,
                synthetic=row.synthetic,
            )
        )
    return out
