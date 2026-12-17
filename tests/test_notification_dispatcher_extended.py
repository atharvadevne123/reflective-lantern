"""Extended tests for notification_dispatcher module."""

from __future__ import annotations

from app.notification_dispatcher import (
    Channel,
    Notification,
    NotificationDispatcher,
    Severity,
)


def test_severity_values() -> None:
    assert Severity.INFO == "info"
    assert Severity.WARNING == "warning"
    assert Severity.ERROR == "error"
    assert Severity.CRITICAL == "critical"


def test_notification_defaults() -> None:
    n = Notification(title="Test", body="Hello")
    assert n.severity == Severity.INFO
    assert n.tags == []


def test_channel_creation() -> None:
    ch = Channel(name="email", send=lambda n: None, min_severity=Severity.WARNING)
    assert ch.name == "email"
    assert ch.enabled is True


def test_dispatcher_register_and_send() -> None:
    received = []
    dispatcher = NotificationDispatcher()
    ch = Channel(name="log", send=lambda n: received.append(n), min_severity=Severity.INFO)
    dispatcher.register(ch)
    n = Notification(title="Alert", body="Something happened", severity=Severity.WARNING)
    dispatcher.dispatch(n)
    assert len(received) == 1
    assert received[0].title == "Alert"


def test_dispatcher_severity_filter() -> None:
    received = []
    dispatcher = NotificationDispatcher()
    ch = Channel(name="critical_only", send=lambda n: received.append(n), min_severity=Severity.CRITICAL)
    dispatcher.register(ch)
    dispatcher.dispatch(Notification(title="info", body="ok", severity=Severity.INFO))
    assert len(received) == 0
    dispatcher.dispatch(Notification(title="crit", body="boom", severity=Severity.CRITICAL))
    assert len(received) == 1


def test_dispatcher_disabled_channel() -> None:
    received = []
    dispatcher = NotificationDispatcher()
    ch = Channel(name="off", send=lambda n: received.append(n), enabled=False)
    dispatcher.register(ch)
    dispatcher.dispatch(Notification(title="x", body="y"))
    assert len(received) == 0


def test_dispatcher_unregister() -> None:
    dispatcher = NotificationDispatcher()
    ch = Channel(name="ch1", send=lambda n: None)
    dispatcher.register(ch)
    dispatcher.unregister("ch1")
    received = []
    dispatcher._channels["ch1"] = Channel(name="ch1", send=lambda n: received.append(n))
    dispatcher.unregister("ch1")
    assert "ch1" not in dispatcher._channels


def test_dispatcher_multiple_channels() -> None:
    log1 = []
    log2 = []
    dispatcher = NotificationDispatcher()
    dispatcher.register(Channel(name="a", send=lambda n: log1.append(n)))
    dispatcher.register(Channel(name="b", send=lambda n: log2.append(n)))
    dispatcher.dispatch(Notification(title="x", body="y"))
    assert len(log1) == 1
    assert len(log2) == 1


def test_dispatcher_error_in_channel_isolated() -> None:
    received = []

    def failing(n: Notification) -> None:
        raise RuntimeError("boom")

    dispatcher = NotificationDispatcher()
    dispatcher.register(Channel(name="bad", send=failing))
    dispatcher.register(Channel(name="good", send=lambda n: received.append(n)))
    dispatcher.dispatch(Notification(title="x", body="y"))
    assert len(received) == 1
