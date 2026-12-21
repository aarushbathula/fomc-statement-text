"""Precomputed statement measures as a featurizer.

Nothing is fit here, so there is nothing to look ahead with *in this class*.
The guarantee rests on the table: row ``d`` must have been computed from
statement ``d`` and earlier ones only. ``fomc_phrases`` builds its measures that
way, with one known exception: its lemmatiser checks candidate lemmas against
the whole corpus' vocabulary, which affects how a word form is normalised.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Sequence

import numpy as np
import pandas as pd

from ..asof import AsOf, Fitted
from ..schemas import Example


class TableFeaturizer:
    def __init__(self, name: str, values: Dict[str, np.ndarray]):
        self.name = name
        self._values = values

    @classmethod
    def from_csv(cls, name: str, path: Path, columns: Sequence[str]) -> "TableFeaturizer":
        df = pd.read_csv(path)
        absent = [c for c in columns if c not in df.columns]
        if absent:
            raise ValueError(f"{path}: no columns {absent}")
        X = df[list(columns)].to_numpy(dtype=float)
        if not np.isfinite(X).all() or df["doc_id"].duplicated().any():
            raise ValueError(f"{path}: missing values or duplicate doc_id")
        return cls(name, dict(zip(df["doc_id"], X)))

    def fit(self, asof: AsOf) -> Fitted[Callable[[Sequence[Example]], np.ndarray]]:
        def transform(examples: Sequence[Example]) -> np.ndarray:
            return np.stack([np.mean([self._values[d.doc_id] for d in ex.docs], axis=0) for ex in examples])

        return asof.stamp(transform)
