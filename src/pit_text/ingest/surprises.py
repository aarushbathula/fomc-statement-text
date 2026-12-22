"""Load the high-frequency surprise CSV into ``Surprise`` records.

Expected columns: ``event_datetime``, ``target``, ``path``. Any further numeric
columns are kept as ``extras`` (usable as decision regressors). Categorical
columns named in ``categoricals`` are one-hot encoded into extras called
``<column>=<level>``. An optional boolean ``synthetic`` column marks generated
smoke-test data.

Why the levels of a categorical come from config and not from the data: the
set of levels seen in the full CSV is itself full-sample information (a level
first used in 2022 would create a dummy column for 2018 windows). A fixed,
researcher-declared list keeps the encoding independent of the sample; a value
outside the list is an error, not a new column.

``available_at`` is set to ``event_datetime + label_lag``: a surprise is a
market move measured over a window *after* the announcement, so it cannot be a
training label for anything until that window has closed.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import BaseModel, ConfigDict, FiniteFloat

from ..schemas import Surprise


class SurpriseRow(BaseModel):
    """One CSV row as written by the researcher, before timezone handling."""

    model_config = ConfigDict(extra="allow")

    event_datetime: datetime
    target: FiniteFloat
    path: FiniteFloat
    synthetic: bool = False


def decision_feature_names(columns: Sequence[str], categoricals: Optional[Dict[str, List[str]]] = None) -> List[str]:
    """Regressor names as stored on each Surprise: numeric columns, then one
    dummy per non-reference level (the first listed level is the reference)."""
    names = list(columns)
    for col, levels in (categoricals or {}).items():
        names += [f"{col}={level}" for level in levels[1:]]
    return names


def load_surprises(
    path: Path,
    label_lag: timedelta,
    tz: str = "America/New_York",
    categoricals: Optional[Dict[str, List[str]]] = None,
) -> List[Surprise]:
    """Timestamps without a UTC offset are read as local time in ``tz``."""
    categoricals = categoricals or {}
    df = pd.read_csv(path, dtype={c: str for c in categoricals}, keep_default_na=False, na_values=[""])
    missing = ({"event_datetime", "target", "path"} | set(categoricals)) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing required columns {sorted(missing)}")
    zone = ZoneInfo(tz)
    out = []
    for raw in df.to_dict(orient="records"):
        row = SurpriseRow.model_validate(raw)
        when = row.event_datetime if row.event_datetime.tzinfo else row.event_datetime.replace(tzinfo=zone)
        extras = {}
        for k, v in (row.model_extra or {}).items():
            if k in categoricals:
                if v not in categoricals[k]:
                    raise ValueError(f"{path}: {k}={v!r} at {when} is not one of {categoricals[k]}")
                extras.update({f"{k}={level}": float(v == level) for level in categoricals[k][1:]})
                continue
            try:
                extras[k] = float(v)
            except (TypeError, ValueError):
                raise ValueError(
                    f"{path}: column {k!r} has non-numeric value {v!r} at {when}; "
                    "declare it under first_test.decision_categoricals or remove it"
                ) from None
            if extras[k] != extras[k]:
                raise ValueError(f"{path}: column {k!r} is empty at {when}")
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


def require_decision_columns(surprises: Sequence[Surprise], names: Sequence[str]) -> None:
    """Fail early, with the fix, if the CSV lacks a configured decision regressor."""
    for s in surprises:
        absent = [n for n in names if n not in ("target", "path") and n not in s.extras]
        if absent:
            raise ValueError(
                f"surprise CSV has no column for decision regressor(s) {absent}. Add the column(s) "
                "(e.g. rate_change_bps, stance_change) or change first_test.decision_columns in config_fomc.yaml"
            )
