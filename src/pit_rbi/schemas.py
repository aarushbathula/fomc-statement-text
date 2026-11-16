"""Record types. Every piece of data carries ``available_at``.

Why two dates: ``period`` / ``event_datetime`` say what a record is *about*;
``available_at`` says when the public could first have seen it. Lookahead is
defined only in terms of ``available_at``. MPC minutes are the canonical trap:
they are about the meeting but are published about two weeks later, so using
the meeting date would leak two weeks of future text into every window.

All datetimes must be timezone-aware and are normalised to UTC on
construction, so comparisons can never silently mix local and UTC clocks.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Annotated, Dict, Literal, Optional, Tuple

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

DocType = Literal["statement", "minutes", "governor_statement", "other"]


def to_utc(dt: datetime) -> datetime:
    """Normalise to UTC; reject naive datetimes rather than guess their zone."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"naive datetime {dt!r}: every timestamp must be timezone-aware")
    return dt.astimezone(timezone.utc)


UTCDatetime = Annotated[datetime, AfterValidator(to_utc)]


class Record(BaseModel):
    """Base for anything the pipeline can read. Immutable once created."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    available_at: UTCDatetime
    # True only for generated smoke-test data. A Store refuses to mix the two.
    synthetic: bool = False


class Document(Record):
    doc_id: str
    doc_type: DocType
    period: date  # local (IST) date of the meeting the document refers to
    text: str = Field(min_length=1)
    source: Optional[str] = None


class Event(Record):
    """A policy announcement. ``decision`` holds regressors known at the event
    (e.g. the target surprise); it never contains the outcome being predicted."""

    event_id: str
    event_datetime: UTCDatetime
    decision: Dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _available_at_event(self) -> "Event":
        if self.available_at != self.event_datetime:
            raise ValueError("an Event becomes available exactly at event_datetime")
        return self


class Surprise(Record):
    """High-frequency surprise for one event. ``available_at`` is when the
    measurement window has closed, so it is strictly after the event: a label
    cannot be known at the instant of the announcement it measures."""

    event_id: str
    event_datetime: UTCDatetime
    target: float
    path: float
    extras: Dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _label_after_event(self) -> "Surprise":
        if self.available_at <= self.event_datetime:
            raise ValueError("a surprise must become available strictly after its event")
        return self

    def value(self, column: str) -> float:
        if column in ("target", "path"):
            return float(getattr(self, column))
        return float(self.extras[column])


class Vintage(BaseModel):
    """A model checkpoint. ``cutoff`` is the last day of text it was trained on.

    ``point_in_time=False`` marks the unconstrained benchmark encoder, which has
    no cutoff and is contaminated by construction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    repo_id: str
    cutoff: Optional[date] = None
    point_in_time: bool = True

    @model_validator(mode="after")
    def _cutoff_iff_pit(self) -> "Vintage":
        if self.point_in_time and self.cutoff is None:
            raise ValueError("a point-in-time vintage needs a cutoff date")
        return self


@dataclass(frozen=True)
class Example:
    """Inputs for one event: its own documents plus decision regressors.

    Deliberately has no label field, so an Example can be handed to a fitted
    pipeline at prediction time without any way of carrying the outcome."""

    event_id: str
    event_datetime: datetime
    docs: Tuple[Document, ...]
    decision: Tuple[Tuple[str, float], ...]

    @property
    def text(self) -> str:
        return "\n\n".join(d.text for d in self.docs)

    def decision_vector(self, columns) -> list:
        d = dict(self.decision)
        return [d[c] for c in columns]
