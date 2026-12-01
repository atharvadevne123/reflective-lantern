"""Tests for the event_sourcing module."""

from __future__ import annotations

import pytest

from app.event_sourcing import (
    CommandDispatcher,
    Event,
    EventStore,
    Projection,
)

# ---------------------------------------------------------------------------
# Event
# ---------------------------------------------------------------------------


def test_event_auto_id_generated() -> None:
    e = Event(event_type="test", aggregate_id="agg-1")
    assert len(e.event_id) == 36  # UUID4 string


def test_event_immutable() -> None:
    e = Event(event_type="test", aggregate_id="agg-1")
    with pytest.raises((AttributeError, TypeError)):
        e.event_type = "changed"  # type: ignore[misc]


def test_event_to_dict_keys() -> None:
    e = Event(event_type="meter_reading", aggregate_id="meter-42", payload={"kwh": 1.5})
    d = e.to_dict()
    assert set(d.keys()) == {
        "event_id",
        "event_type",
        "aggregate_id",
        "version",
        "timestamp",
        "payload",
    }


def test_event_payload_in_dict() -> None:
    e = Event(event_type="x", aggregate_id="y", payload={"a": 1})
    assert e.to_dict()["payload"] == {"a": 1}


def test_event_default_version_is_1() -> None:
    e = Event(event_type="x", aggregate_id="y")
    assert e.version == 1


# ---------------------------------------------------------------------------
# EventStore
# ---------------------------------------------------------------------------


@pytest.fixture()
def store() -> EventStore:
    return EventStore()


def test_store_starts_empty(store) -> None:
    assert store.total_events == 0


def test_store_append_increments_count(store) -> None:
    store.append(Event(event_type="x", aggregate_id="a1"))
    assert store.total_events == 1


def test_store_load_returns_aggregate_events(store) -> None:
    e1 = Event(event_type="a", aggregate_id="agg-1")
    e2 = Event(event_type="b", aggregate_id="agg-1")
    e3 = Event(event_type="c", aggregate_id="agg-2")
    for e in [e1, e2, e3]:
        store.append(e)
    result = store.load("agg-1")
    assert len(result) == 2
    assert result[0].event_type == "a"


def test_store_load_unknown_aggregate_returns_empty(store) -> None:
    assert store.load("nonexistent") == []


def test_store_load_all_returns_all(store) -> None:
    for i in range(5):
        store.append(Event(event_type="t", aggregate_id=f"a{i}"))
    assert len(store.load_all()) == 5


def test_store_load_all_filtered_by_type(store) -> None:
    store.append(Event(event_type="alpha", aggregate_id="x"))
    store.append(Event(event_type="beta", aggregate_id="x"))
    store.append(Event(event_type="alpha", aggregate_id="y"))
    result = store.load_all(event_type="alpha")
    assert len(result) == 2


def test_store_aggregate_ids_sorted(store) -> None:
    for agg in ["z-agg", "a-agg", "m-agg"]:
        store.append(Event(event_type="t", aggregate_id=agg))
    ids = store.aggregate_ids()
    assert ids == sorted(ids)


def test_store_events_in_append_order(store) -> None:
    for i in range(3):
        store.append(Event(event_type="t", aggregate_id="agg", payload={"i": i}))
    events = store.load("agg")
    assert [e.payload["i"] for e in events] == [0, 1, 2]


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------


class _MeterProjection(Projection):
    def __init__(self) -> None:
        super().__init__()
        self.totals: dict[str, float] = {}
        self.register("reading", self._on_reading)

    def _on_reading(self, event: Event) -> None:
        agg = event.aggregate_id
        self.totals[agg] = self.totals.get(agg, 0.0) + event.payload.get("kwh", 0.0)


def test_projection_replay_builds_state() -> None:
    proj = _MeterProjection()
    events = [
        Event(event_type="reading", aggregate_id="m1", payload={"kwh": 1.0}),
        Event(event_type="reading", aggregate_id="m1", payload={"kwh": 2.0}),
        Event(event_type="reading", aggregate_id="m2", payload={"kwh": 5.0}),
    ]
    proj.replay(events)
    assert proj.totals["m1"] == 3.0
    assert proj.totals["m2"] == 5.0


def test_projection_unregistered_type_ignored() -> None:
    proj = _MeterProjection()
    proj.replay([Event(event_type="unknown_type", aggregate_id="m1", payload={"kwh": 99.0})])
    assert "m1" not in proj.totals


def test_projection_apply_single_event() -> None:
    proj = _MeterProjection()
    proj.apply(Event(event_type="reading", aggregate_id="m3", payload={"kwh": 7.0}))
    assert proj.totals["m3"] == 7.0


def test_projection_replay_empty_list() -> None:
    proj = _MeterProjection()
    proj.replay([])
    assert proj.totals == {}


# ---------------------------------------------------------------------------
# CommandDispatcher
# ---------------------------------------------------------------------------


def _record_reading_handler(payload: dict, store: EventStore) -> list[Event]:
    event = Event(
        event_type="reading",
        aggregate_id=payload["meter_id"],
        payload={"kwh": payload["kwh"]},
    )
    return [event]


@pytest.fixture()
def dispatcher(store) -> CommandDispatcher:
    d = CommandDispatcher(store=store)
    d.register("record_reading", _record_reading_handler)
    return d


def test_dispatcher_dispatch_produces_events(dispatcher, store) -> None:
    events = dispatcher.dispatch("record_reading", {"meter_id": "m1", "kwh": 3.5})
    assert len(events) == 1
    assert store.total_events == 1


def test_dispatcher_events_persisted_in_store(dispatcher, store) -> None:
    dispatcher.dispatch("record_reading", {"meter_id": "m2", "kwh": 1.0})
    loaded = store.load("m2")
    assert len(loaded) == 1
    assert loaded[0].payload["kwh"] == 1.0


def test_dispatcher_unknown_command_raises(dispatcher) -> None:
    with pytest.raises(KeyError, match="no handler registered"):
        dispatcher.dispatch("unknown_cmd", {})


def test_dispatcher_multiple_dispatches_accumulate(dispatcher, store) -> None:
    for i in range(3):
        dispatcher.dispatch("record_reading", {"meter_id": "m3", "kwh": float(i)})
    assert len(store.load("m3")) == 3


# ---------------------------------------------------------------------------
# Extra coverage
# ---------------------------------------------------------------------------


def test_event_to_dict_has_all_keys() -> None:
    ev = Event("meter_read", "agg1", payload={"kwh": 1.5})
    d = ev.to_dict()
    assert set(d) == {"event_id", "event_type", "aggregate_id", "version", "timestamp", "payload"}


def test_event_store_aggregate_ids_sorted() -> None:
    store = EventStore()
    store.append(Event("t", "z_agg"))
    store.append(Event("t", "a_agg"))
    ids = store.aggregate_ids()
    assert ids == sorted(ids)


def test_event_store_load_all_no_filter() -> None:
    store = EventStore()
    store.append(Event("type_a", "agg1"))
    store.append(Event("type_b", "agg2"))
    assert store.total_events == 2
    assert len(store.load_all()) == 2


def test_event_store_load_all_with_type_filter() -> None:
    store = EventStore()
    store.append(Event("type_a", "agg1"))
    store.append(Event("type_b", "agg2"))
    assert len(store.load_all("type_a")) == 1


def test_projection_ignores_unknown_event_type() -> None:
    proj = Projection()
    seen = []
    proj.register("known", lambda e: seen.append(e))
    proj.apply(Event("unknown", "agg1"))
    assert seen == []
