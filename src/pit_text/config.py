"""Typed configuration, loaded from ``config_fomc.yaml``.

Nothing here is data-dependent: every value is a fixed choice made by the
researcher before looking at outcomes. Anything that *is* chosen from data
(ridge penalties, vocabularies, PCA bases) is deliberately absent from this
file and is selected inside each expanding window instead.
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .schemas import DocType


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Paths(_Cfg):
    raw: Path
    interim: Path
    processed: Path
    surprises: Path
    registry_cache: Path
    probes: Path


class ReleaseDefault(_Cfg):
    days_after: int = Field(ge=0)
    time: str  # "HH:MM" local


class IngestCfg(_Cfg):
    release_defaults: Dict[str, ReleaseDefault]  # keyed by doc type; extra keys are ignored
    label_lag_hours: float = Field(gt=0)


class EventsCfg(_Cfg):
    input_doc_types: List[DocType]
    input_tolerance_minutes: float = Field(ge=0)


class VintagesCfg(_Cfg):
    org: str
    pattern: str
    confirmed: str
    override: Optional[str] = None


class ChunkingCfg(_Cfg):
    window: int = Field(gt=2)
    stride: int = Field(gt=0)


class EmbeddingCfg(_Cfg):
    pooling: Literal["mean", "cls"]
    batch_size: int = Field(gt=0)
    pca_components: int = Field(gt=0)


class TfidfCfg(_Cfg):
    max_features: int
    min_df: int
    svd_components: int
    refit: Literal["window", "yearly"]


class LdaCfg(_Cfg):
    num_topics: int
    passes: int
    no_below: int
    no_above: float
    seed: int
    refit: Literal["window", "yearly"]


class UnconstrainedCfg(_Cfg):
    enabled: bool
    model: str


class ExpandingCfg(_Cfg):
    min_train: int = Field(gt=1)
    cv_splits: int = Field(gt=1)
    alphas: List[float]


class FirstTestCfg(_Cfg):
    target: str
    decision_columns: List[str]
    decision_categoricals: Dict[str, List[str]] = Field(default_factory=dict)
    orthogonality_warn_below: float = Field(default=0.05, ge=0)


class PhrasesCfg(_Cfg):
    """Precomputed measures: a CSV keyed by doc_id, and named column groups."""

    table: Path
    measures: Dict[str, List[str]]


class SmokeCfg(_Cfg):
    data_dir: Path
    vintage_override: str
    min_train: int
    unconstrained_enabled: bool


class Config(_Cfg):
    timezone: str
    device: str
    paths: Paths
    ingest: IngestCfg
    events: EventsCfg
    vintages: VintagesCfg
    chunking: ChunkingCfg
    embedding: EmbeddingCfg
    tfidf: TfidfCfg
    lda: LdaCfg
    unconstrained: UnconstrainedCfg
    expanding: ExpandingCfg
    first_test: FirstTestCfg
    secondary_tests: List[FirstTestCfg] = Field(default_factory=list)
    phrases: Optional[PhrasesCfg] = None
    smoke: SmokeCfg

    @property
    def label_lag(self) -> timedelta:
        return timedelta(hours=self.ingest.label_lag_hours)

    @property
    def input_tolerance(self) -> timedelta:
        return timedelta(minutes=self.events.input_tolerance_minutes)

    def for_smoke(self) -> "Config":
        """Config for the synthetic smoke run: separate data dir, one checkpoint."""
        d = self.smoke.data_dir
        return self.model_copy(
            update={
                "paths": self.paths.model_copy(
                    update={
                        "raw": d / "raw",
                        "interim": d / "interim",
                        "processed": d / "processed",
                        "surprises": d / "surprises" / "SYNTHETIC_surprises.csv",
                    }
                ),
                "phrases": None,  # smoke never builds the phrase table
                "vintages": self.vintages.model_copy(update={"override": self.smoke.vintage_override}),
                "expanding": self.expanding.model_copy(update={"min_train": self.smoke.min_train}),
                "unconstrained": self.unconstrained.model_copy(
                    update={"enabled": self.smoke.unconstrained_enabled}
                ),
            }
        )


def load_config(path: Path = Path("config_fomc.yaml")) -> Config:
    with open(path) as fh:
        return Config.model_validate(yaml.safe_load(fh))
