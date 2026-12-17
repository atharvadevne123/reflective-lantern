"""Extended tests for app.event_bus – pub/sub, wildcards, error isolation."""

from __future__ import annotations

from app.event_bus import EventBus, get_bus, reset_bus


class TestEventBusSubscribePublish:
    def test_handler_called_on_publish(self) -> None:
        bus = EventBus()
        received: list = []
        bus.subscribe("order.created", lambda e, p: received.append(p))
        bus.publish("order.created", {"id": 1})
        assert received == [{"id": 1}]

    def test_multiple_handlers_all_called(self) -> None:
        bus = EventBus()
        counts = [0, 0]
        bus.subscribe("evt", lambda e, p: counts.__setitem__(0, counts[0] + 1))
        bus.subscribe("evt", lambda e, p: counts.__setitem__(1, counts[1] + 1))
        bus.publish("evt")
        assert counts == [1, 1]

    def test_publish_returns_handler_count(self) -> None:
        bus = EventBus()
        bus.subscribe("x", lambda e, p: None)
        bus.subscribe("x", lambda e, p: None)
        assert bus.publish("x") == 2

    def test_no_subscribers_returns_zero(self) -> None:
        bus = EventBus()
        assert bus.publish("unknown.event") == 0

    def test_different_events_isolated(self) -> None:
        bus = EventBus()
        received: list = []
        bus.subscribe("a", lambda e, p: received.append("a"))
        bus.subscribe("b", lambda e, p: received.append("b"))
        bus.publish("a")
        assert received == ["a"]


class TestEventBusWildcard:
    def test_wildcard_receives_all_events(self) -> None:
        bus = EventBus()
        received: list = []
        bus.subscribe("*", lambda e, p: received.append(e))
        bus.publish("event.one")
        bus.publish("event.two")
        assert "event.one" in received
        assert "event.two" in received

    def test_wildcard_and_specific_both_fire(self) -> None:
        bus = EventBus()
        log: list = []
        bus.subscribe("test", lambda e, p: log.append("specific"))
        bus.subscribe("*", lambda e, p: log.append("wildcard"))
        bus.publish("test")
        assert "specific" in log
        assert "wildcard" in log


class TestEventBusUnsubscribe:
    def test_unsubscribe_stops_delivery(self) -> None:
        bus = EventBus()
        received: list = []

        def handler(e: str, p: object) -> None:
            received.append(p)

        bus.subscribe("ev", handler)
        bus.unsubscribe("ev", handler)
        bus.publish("ev", "data")
        assert received == []

    def test_unsubscribe_nonexistent_returns_false(self) -> None:
        bus = EventBus()
        assert bus.unsubscribe("ev", lambda e, p: None) is False


class TestEventBusErrorIsolation:
    def test_failing_handler_does_not_block_others(self) -> None:
        bus = EventBus()
        received: list = []
        bus.subscribe("ev", lambda e, p: (_ for _ in ()).throw(RuntimeError("boom")))
        bus.subscribe("ev", lambda e, p: received.append("ok"))
        bus.publish("ev")
        assert received == ["ok"]


class TestGlobalBus:
    def test_get_bus_returns_event_bus(self) -> None:
        reset_bus()
        bus = get_bus()
        assert isinstance(bus, EventBus)

    def test_reset_bus_gives_fresh_instance(self) -> None:
        bus1 = get_bus()
        reset_bus()
        bus2 = get_bus()
        assert bus1 is not bus2
