"""Extended tests for notification_formatter module."""

from __future__ import annotations

import pytest

from app.notification_formatter import (
    AlertNotification,
    DriftNotification,
    NotificationChannel,
    SummaryNotification,
    format_alert,
    format_daily_summary,
    format_drift_report,
)


def test_notification_channel_values() -> None:
    assert NotificationChannel.PLAIN == "plain"
    assert NotificationChannel.HTML == "html"
    assert NotificationChannel.MARKDOWN == "markdown"


def test_format_alert_basic() -> None:
    alert = {
        "metric": "consumption",
        "value": 150.0,
        "threshold": 100.0,
        "severity": "high",
    }
    result = format_alert(alert, site_name="TestSite")
    assert isinstance(result, AlertNotification)
    assert result.subject
    assert "TestSite" in result.plain or "TestSite" in result.html


def test_format_alert_contains_value() -> None:
    alert = {"metric": "kwh", "value": 999.0, "threshold": 500.0}
    result = format_alert(alert)
    assert "999" in result.plain or "999.0" in result.plain or "999" in result.html


def test_alert_notification_for_channel_plain() -> None:
    n = AlertNotification(subject="s", plain="plain body", html="<b>html</b>", markdown="**md**")
    assert n.for_channel("plain") == "plain body"


def test_alert_notification_for_channel_html() -> None:
    n = AlertNotification(subject="s", plain="p", html="<b>h</b>", markdown="**m**")
    assert n.for_channel("html") == "<b>h</b>"


def test_alert_notification_for_channel_markdown() -> None:
    n = AlertNotification(subject="s", plain="p", html="h", markdown="**md**")
    assert n.for_channel("markdown") == "**md**"


def test_alert_notification_for_channel_invalid() -> None:
    n = AlertNotification(subject="s", plain="p", html="h", markdown="m")
    with pytest.raises(ValueError):
        n.for_channel("telegram")


def test_format_drift_report_basic() -> None:
    drift = {
        "feature": "temperature",
        "psi": 0.3,
        "threshold": 0.2,
        "status": "drifted",
    }
    result = format_drift_report(drift, site_name="GridSite")
    assert isinstance(result, DriftNotification)
    assert result.subject


def test_format_drift_report_contains_feature() -> None:
    drift = {"feature": "wind_speed", "psi": 0.5}
    result = format_drift_report(drift)
    assert "wind_speed" in result.plain or "wind_speed" in result.html


def test_format_daily_summary_basic() -> None:
    summary = {
        "date": "2026-12-17",
        "total_kwh": 1234.5,
        "peak_kw": 45.0,
        "alerts": 2,
    }
    result = format_daily_summary(summary, site_name="MySite")
    assert isinstance(result, SummaryNotification)
    assert result.subject


def test_format_daily_summary_contains_total() -> None:
    summary = {"date": "2026-12-17", "total_kwh": 500.0}
    result = format_daily_summary(summary)
    assert "500" in result.plain or "500.0" in result.plain or "500" in result.html
