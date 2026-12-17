"""Extended tests for app.event_sourcing – EventStore, Projection, CommandDispatcher."""

from __future__ import annotations

import pytest

from app.event_sourcing import CommandDispatcher, Event, EventStore, Projection


def _make_event(etype: str = "created", agg_id: str = "agg-1", payload: dict | None = None) -> Event:
    return Event(event_type=etype, aggregate_id=agg_id, payload=payload or {})


class TestEventStoreAppendGet:
    def test_append_and_get_all(self) -> None:
        store = EventStore()
        store.append(_make_event("created", "A"))
        store.append(_make_event("updated", "A"))
        events = store.get_events("A")
        assert len(events) == 2

    def test_get_events_different_aggregates_isolated(self) -> None:
        store = EventStore()
        store.append(_make_event("created", "A"))
        store.append(_make_event("created", "B"))
        assert len(store.get_events("A")) == 1
        assert len(store.get_events("B")) == 1

    def test_get_events_unknown_aggregate_empty(self) -> None:
        store = EventStore()
        assert store.get_events("nobody") == []

    def test_event_stores_payload(self) -> None:
        store = EventStore()
        store.append(_make_event("logged", payload={"user": "alice"}))
        events = store.get_events("agg-1")
        assert events[0].payload["user"] == "alice"

    @pytest.mark.parametrize("n", [1, 5, 10])
    def test_total_event_count(self, n: int) -> None:
        store = EventStore()
        for i in range(n):
            store.append(_make_event("evt", f"agg-{i}"))
        total = sum(len(store.get_events(f"agg-{i}")) for i in range(n))
        assert total == n


class TestProjection:
    def test_projection_applies_handler(self) -> None:
        proj = Projection()
        state: dict = {}

        def handle_created(event: Event) -> None:
            state["created"] = True

        proj.register("created", handle_created)
        proj.apply(_make_event("created"))
        assert state.get("created") is True

    def test_projection_ignores_unregistered_event(self) -> None:
        proj = Projection()
        proj.apply(_make_event("unknown"))  # should not raise

    def test_projection_replay_from_store(self) -> None:
        store = EventStore()
        store.append(_make_event("created", "agg-1"))
        store.append(_make_event("created", "agg-1"))
        proj = Projection()
        counts = [0]
        proj.register("created", lambda e: counts.__setitem__(0, counts[0] + 1))
        for ev in store.get_events("agg-1"):
            proj.apply(ev)
        assert counts[0] == 2


class TestCommandDispatcher:
    def test_dispatch_calls_handler(self) -> None:
        dispatcher = CommandDispatcher()
        called: list = []
        dispatcher.register("DoSomething", lambda cmd: called.append(cmd))
        dispatcher.dispatch("DoSomething", {"value": 42})
        assert called[0]["value"] == 42

    def test_dispatch_unregistered_raises(self) -> None:
        dispatcher = CommandDispatcher()
        with pytest.raises((KeyError, ValueError, NotImplementedError)):
            dispatcher.dispatch("UnknownCommand", {})
