"""Extended tests for notifications module."""

from __future__ import annotations

from app.notifications import (
    Alert,
    AlertQueue,
    deduplicate_alerts,
    filter_alerts_by_severity,
    format_alert_text,
    group_alerts_by_severity,
    highest_severity,
)


def _alert(severity: str = "info", message: str = "msg", source: str = "sys") -> Alert:
    return Alert(severity=severity, message=message, source=source)


def test_alert_to_dict() -> None:
    a = _alert("warning", "disk high", "monitor")
    d = a.to_dict()
    assert d["severity"] == "warning"
    assert d["source"] == "monitor"
    assert "created_at" in d


def test_alert_queue_push_and_size() -> None:
    q = AlertQueue(max_size=5)
    for i in range(5):
        q.push(_alert("info", f"msg{i}"))
    assert len(q._alerts) == 5


def test_alert_queue_evicts_oldest() -> None:
    q = AlertQueue(max_size=3)
    for i in range(4):
        q.push(_alert("info", f"msg{i}"))
    assert len(q._alerts) == 3
    assert q._alerts[0].message == "msg1"


def test_alert_queue_filter_by_severity() -> None:
    q = AlertQueue()
    q.push(_alert("info"))
    q.push(_alert("warning"))
    q.push(_alert("critical"))
    result = q.filter_by_severity("warning")
    assert all(a.severity in ("warning", "critical") for a in result)
    assert len(result) == 2


def test_alert_queue_filter_by_tag() -> None:
    q = AlertQueue()
    a1 = Alert(severity="info", message="x", tags=["disk"])
    a2 = Alert(severity="warning", message="y", tags=["net"])
    q.push(a1)
    q.push(a2)
    result = q.filter_by_tag("disk")
    assert len(result) == 1
    assert result[0].message == "x"


def test_alert_queue_clear() -> None:
    q = AlertQueue()
    q.push(_alert())
    q.clear()
    assert len(q._alerts) == 0


def test_filter_alerts_by_severity_basic() -> None:
    alerts = [_alert("info"), _alert("warning"), _alert("critical")]
    result = filter_alerts_by_severity(alerts, "warning")
    assert all(a.severity in ("warning", "critical") for a in result)


def test_group_alerts_by_severity() -> None:
    alerts = [_alert("info"), _alert("info"), _alert("critical")]
    groups = group_alerts_by_severity(alerts)
    assert groups.get("info") is not None
    assert len(groups["info"]) == 2


def test_highest_severity_basic() -> None:
    alerts = [_alert("info"), _alert("critical"), _alert("warning")]
    result = highest_severity(alerts)
    assert result == "critical"


def test_highest_severity_empty() -> None:
    result = highest_severity([])
    assert result is None or result == ""


def test_deduplicate_alerts_basic() -> None:
    alerts = [_alert("info", "disk full"), _alert("info", "disk full"), _alert("warning", "net down")]
    deduped = deduplicate_alerts(alerts)
    messages = [a.message for a in deduped]
    assert messages.count("disk full") == 1


def test_format_alert_text_basic() -> None:
    a = _alert("critical", "sensor overload", "pump_1")
    text = format_alert_text(a)
    assert isinstance(text, str)
    assert "critical" in text.lower() or "overload" in text
