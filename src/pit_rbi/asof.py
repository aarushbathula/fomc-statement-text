"""The point-in-time guard. All data access goes through here.

Invariant: for an event at datetime ``t``, nothing that shapes the prediction
at ``t`` may depend on information with ``available_at >= t``.

How it is enforced rather than assumed:

* ``Store`` keeps its records private. The only read paths are
  ``store.asof(t)`` (strictly-before-``t`` views), ``store.schedule()`` (event
  times only), ``store.event_inputs(event)`` and, for scoring after the fact,
  ``store.realised_for_evaluation()``.
* ``AsOf(t)`` filters listings to ``available_at < t`` and *raises*
  ``LookaheadError`` on any direct request for something later.
* Anything fitted is wrapped by ``asof.stamp(obj)`` into a ``Fitted``. The
  wrapped object can only be retrieved with ``fitted.at(t_use)``, which raises
  if ``t_use < fit_asof``. A vocabulary fitted in 2020 therefore cannot be used
  to featurise a 2018 event, even by accident.

The one sanctioned exception, ``Store.event_inputs``: the announcement's own
text and decision regressors are released *at* ``t``. They are the object being
measured, so they are passed to a pipeline whose every parameter was fitted
before ``t``. They are never available for fitting at ``t`` (training examples
come from ``AsOf.training_examples``, which needs the *label* to predate ``t``).
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, Generic, Iterable, List, Optional, Sequence, Tuple, TypeVar
from zoneinfo import ZoneInfo

from .schemas import Document, Event, Example, Surprise, Vintage, to_utc

T = TypeVar("T")


class LookaheadError(RuntimeError):
    """Raised when something tries to use information from the future."""


class Fitted(Generic[T]):
    """A fitted object stamped with the as-of time of the data it was fit on.

    Why: fitting is where lookahead usually sneaks in (full-sample scalers,
    vocabularies, tuned hyperparameters). Forcing every use to declare its time
    turns that mistake into an exception instead of a silently better R².
    """

    __slots__ = ("_obj", "fit_asof", "meta")

    def __init__(self, obj: T, fit_asof: datetime, meta: Optional[Dict[str, Any]] = None):
        self._obj = obj
        self.fit_asof = to_utc(fit_asof)
        self.meta = dict(meta or {})

    def at(self, t: datetime) -> T:
        """Return the fitted object for use on data dated ``t``."""
        t = to_utc(t)
        if t < self.fit_asof:
            raise LookaheadError(
                f"object fit as of {self.fit_asof.isoformat()} used at earlier time {t.isoformat()}"
            )
        return self._obj

    def __repr__(self) -> str:
        return f"Fitted({type(self._obj).__name__}, fit_asof={self.fit_asof.isoformat()})"


class Store:
    """Holds all records; hands them out only through point-in-time views."""

    def __init__(
        self,
        documents: Iterable[Document],
        surprises: Iterable[Surprise],
        *,
        target_column: str = "path",
        decision_columns: Sequence[str] = ("target",),
        input_doc_types: Sequence[str] = ("statement", "governor_statement"),
        input_tolerance: timedelta = timedelta(hours=1),
        local_tz: str = "Asia/Kolkata",
    ):
        docs = sorted(documents, key=lambda d: (d.available_at, d.doc_id))
        surs = sorted(surprises, key=lambda s: (s.event_datetime, s.event_id))
        if len({d.doc_id for d in docs}) != len(docs):
            raise ValueError("duplicate doc_id")
        if len({s.event_id for s in surs}) != len(surs):
            raise ValueError("duplicate event_id")
        flags = {r.synthetic for r in [*docs, *surs]}
        if len(flags) > 1:
            raise ValueError("refusing to mix synthetic smoke-test records with real data")
        if target_column in decision_columns:
            raise ValueError("the target column cannot also be a decision regressor")

        self.synthetic: bool = flags.pop() if flags else False
        self.target_column = target_column
        self.decision_columns = tuple(decision_columns)
        self._tz = ZoneInfo(local_tz)
        self.__docs: List[Document] = docs
        self.__surprises: Dict[str, Surprise] = {s.event_id: s for s in surs}
        self.__events: List[Event] = [
            Event(
                event_id=s.event_id,
                event_datetime=s.event_datetime,
                available_at=s.event_datetime,
                decision={c: s.value(c) for c in self.decision_columns},
                synthetic=s.synthetic,
            )
            for s in surs
        ]
        # An event's own documents: right type, same local meeting date, and
        # public by event time (+ tolerance). The last condition is what keeps
        # minutes (same `period`, published ~14 days later) out of the inputs.
        self.__inputs: Dict[str, Tuple[Document, ...]] = {}
        for e in self.__events:
            local_date = e.event_datetime.astimezone(self._tz).date()
            self.__inputs[e.event_id] = tuple(
                d
                for d in docs
                if d.doc_type in input_doc_types
                and d.period == local_date
                and d.available_at <= e.event_datetime + input_tolerance
            )

    # -- read paths ---------------------------------------------------------
    def asof(self, t: datetime) -> "AsOf":
        return AsOf(self, t)

    def schedule(self) -> List[Event]:
        """Event times in order, for the harness loop. Carries no labels."""
        return list(self.__events)

    def event_inputs(self, event: Event) -> Example:
        """The sanctioned exception (see module docstring): what was released
        at the event itself. Use only as input to an already-fitted pipeline."""
        return Example(
            event_id=event.event_id,
            event_datetime=event.event_datetime,
            docs=self.__inputs[event.event_id],
            decision=tuple(sorted(event.decision.items())),
        )

    def realised_for_evaluation(self) -> Dict[str, float]:
        """Realised targets for *scoring* out-of-sample predictions after the
        run. Never call this from anything that fits or predicts."""
        return {k: s.value(self.target_column) for k, s in self.__surprises.items()}

    # -- used by AsOf only --------------------------------------------------
    def _documents(self) -> List[Document]:
        return self.__docs

    def _surprise(self, event_id: str) -> Surprise:
        return self.__surprises[event_id]


class AsOf:
    """Everything knowable strictly before ``t``."""

    def __init__(self, store: Store, t: datetime):
        self._store = store
        self.t = to_utc(t)

    # -- guards -------------------------------------------------------------
    def guard(self, records: Iterable[Any]) -> None:
        """Raise if any record (or Example) is not strictly in the past.

        Fit functions call this on their inputs as a second line of defence, so
        a caller that bypassed the filtered views still cannot fit on the future.
        """
        for r in records:
            if isinstance(r, Example):
                self.guard(r.docs)
                continue
            if r.available_at >= self.t:
                raise LookaheadError(
                    f"{type(r).__name__} available at {r.available_at.isoformat()} "
                    f"requested as of {self.t.isoformat()}"
                )

    def stamp(self, obj: T, **meta: Any) -> Fitted[T]:
        """Mark ``obj`` as fitted on data available before ``t``."""
        return Fitted(obj, self.t, meta)

    # -- views --------------------------------------------------------------
    def documents(self, doc_types: Optional[Sequence[str]] = None) -> List[Document]:
        """All documents public before ``t`` (by release time, not meeting date)."""
        return [
            d
            for d in self._store._documents()
            if d.available_at < self.t and (doc_types is None or d.doc_type in doc_types)
        ]

    def get_document(self, doc_id: str) -> Document:
        for d in self._store._documents():
            if d.doc_id == doc_id:
                self.guard([d])
                return d
        raise KeyError(doc_id)

    def events(self) -> List[Event]:
        return [e for e in self._store.schedule() if e.event_datetime < self.t]

    def surprises(self) -> List[Surprise]:
        """Surprises whose measurement window closed before ``t``."""
        out = [self._store._surprise(e.event_id) for e in self.events()]
        return [s for s in out if s.available_at < self.t]

    def get_surprise(self, event_id: str) -> Surprise:
        s = self._store._surprise(event_id)
        self.guard([s])
        return s

    def training_examples(self) -> List[Tuple[Example, float]]:
        """(inputs, label) for every past event whose label is already known.

        An event that happened before ``t`` but whose surprise is not yet
        available is excluded: its inputs are public but its label is not.
        """
        out = []
        by_id = {e.event_id: e for e in self.events()}
        for s in self.surprises():
            ex = self._store.event_inputs(by_id[s.event_id])
            self.guard([ex])
            out.append((ex, s.value(self._store.target_column)))
        return out

    def select_vintage(self, registry: Sequence[Vintage], override: Optional[str] = None) -> Vintage:
        from .vintages import select_vintage

        return select_vintage(self.t, registry, override=override)
