from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from conftest import ist, make_doc, make_world
from pit_rbi.asof import Fitted, LookaheadError, Store
from pit_rbi.schemas import Document, Surprise


def test_naive_datetimes_rejected():
    with pytest.raises(ValueError):
        Document(doc_id="x", doc_type="statement", period=datetime(2020, 1, 1).date(),
                 text="a", available_at=datetime(2020, 1, 1, 10))


def test_timestamps_stored_in_utc():
    d = make_doc(ist(2020, 2, 6, 10, 0), "text")
    assert d.available_at.utcoffset() == timedelta(0)
    assert (d.available_at.hour, d.available_at.minute) == (4, 30)


def test_surprise_cannot_be_available_at_event_time():
    when = ist(2020, 2, 6)
    with pytest.raises(ValueError):
        Surprise(event_id="e", event_datetime=when, target=0, path=0, available_at=when)


def test_listing_is_strictly_before_t(store):
    events = store.schedule()
    t = events[5].event_datetime
    asof = store.asof(t)
    assert all(d.available_at < t for d in asof.documents())
    assert all(s.available_at < t for s in asof.surprises())
    assert all(e.event_datetime < t for e in asof.events())
    # the statement released exactly at t is not in the past
    assert events[5].event_id not in {e.event_id for e in asof.events()}
    assert len(asof.documents(["statement"])) == 5


def test_direct_future_access_raises(store):
    events = store.schedule()
    t = events[5].event_datetime
    asof = store.asof(t)
    doc_at_t = store.event_inputs(events[5]).docs[0]
    with pytest.raises(LookaheadError):
        asof.get_document(doc_at_t.doc_id)  # available_at == t is already too late
    with pytest.raises(LookaheadError):
        asof.get_surprise(events[5].event_id)
    with pytest.raises(LookaheadError):
        asof.get_surprise(events[9].event_id)
    with pytest.raises(LookaheadError):
        asof.guard([doc_at_t])
    asof.get_document(store.event_inputs(events[4]).docs[0].doc_id)  # past is fine


def test_label_not_usable_until_its_window_closes():
    """An event that already happened still has no label until label_lag passes."""
    docs, surs = make_world(n=4, with_minutes=False)
    store = Store(docs, surs)
    e2 = store.schedule()[2]
    just_after = e2.event_datetime + timedelta(hours=1)
    asof = store.asof(just_after)
    assert e2.event_id in {e.event_id for e in asof.events()}
    assert e2.event_id not in {ex.event_id for ex, _ in asof.training_examples()}
    later = store.asof(e2.event_datetime + timedelta(hours=25))
    assert e2.event_id in {ex.event_id for ex, _ in later.training_examples()}


def test_minutes_available_at_is_release_not_meeting_date(store):
    """Minutes share the meeting's `period` but are public ~14 days later."""
    events = store.schedule()
    meeting = events[3]
    minutes = [d for d in store.asof(events[-1].event_datetime).documents(["minutes"])
               if d.period == meeting.event_datetime.astimezone(ist(2020, 1, 1).tzinfo).date()][0]
    assert minutes.available_at.date() != minutes.period
    # one week after the meeting the minutes are not yet visible...
    week_later = store.asof(meeting.event_datetime + timedelta(days=7))
    assert minutes.doc_id not in {d.doc_id for d in week_later.documents()}
    with pytest.raises(LookaheadError):
        week_later.get_document(minutes.doc_id)
    # ...three weeks after, they are
    assert minutes.doc_id in {d.doc_id for d in store.asof(meeting.event_datetime + timedelta(days=21)).documents()}
    # and they are never part of the event's own inputs
    assert all(d.doc_type != "minutes" for d in store.event_inputs(meeting).docs)


def test_event_inputs_carry_no_label(store):
    ex = store.event_inputs(store.schedule()[0])
    assert dict(ex.decision).keys() == {"target"}
    assert not hasattr(ex, "path")


def test_target_cannot_be_a_decision_column(world):
    with pytest.raises(ValueError):
        Store(*world, target_column="path", decision_columns=("target", "path"))


def test_store_refuses_to_mix_synthetic_and_real(world):
    docs, surs = world
    real = docs[0].model_copy(update={"doc_id": "real", "synthetic": False})
    with pytest.raises(ValueError, match="synthetic"):
        Store([*docs, real], surs)


def test_fitted_refuses_use_before_fit_asof(store):
    events = store.schedule()
    fitted = store.asof(events[5].event_datetime).stamp({"vocab": 1})
    assert isinstance(fitted, Fitted)
    assert fitted.at(events[5].event_datetime) == {"vocab": 1}
    assert fitted.at(events[8].event_datetime) == {"vocab": 1}
    with pytest.raises(LookaheadError):
        fitted.at(events[4].event_datetime)
    with pytest.raises(LookaheadError):
        fitted.at(events[5].event_datetime - timedelta(seconds=1))
    with pytest.raises(ValueError):
        fitted.at(datetime(2030, 1, 1))  # naive time is never accepted
