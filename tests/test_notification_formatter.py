"""Tests for the notification_formatter module."""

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

SAMPLE_ALERT = {
    "name": "high_cpu",
    "metric": "cpu_pct",
    "value": 95.0,
    "threshold": 90.0,
    "severity": "critical",
    "message": "CPU is very high",
}

SAMPLE_DRIFT = {
    "status": "drift_detected",
    "features": {
        "distance_km": {"drift_detected": True, "p_value": 0.01},
        "weight_kg": {"drift_detected": False, "p_value": 0.5},
    },
}

SAMPLE_SUMMARY = {
    "date": "2024-01-15",
    "total_kwh": 450.5,
    "peak_kw": 85.0,
    "predictions": 1200,
    "alerts": 3,
}


# ---------------------------------------------------------------------------
# format_alert
# ---------------------------------------------------------------------------


def test_format_alert_subject_contains_name() -> None:
    n = format_alert(SAMPLE_ALERT)
    assert "high_cpu" in n.subject


def test_format_alert_subject_contains_severity() -> None:
    n = format_alert(SAMPLE_ALERT)
    assert "CRITICAL" in n.subject


def test_format_alert_plain_contains_metric() -> None:
    n = format_alert(SAMPLE_ALERT)
    assert "cpu_pct" in n.plain


def test_format_alert_plain_contains_value() -> None:
    n = format_alert(SAMPLE_ALERT)
    assert "95.0" in n.plain


def test_format_alert_html_contains_name() -> None:
    n = format_alert(SAMPLE_ALERT)
    assert "high_cpu" in n.html


def test_format_alert_html_is_html() -> None:
    n = format_alert(SAMPLE_ALERT)
    assert "<" in n.html and ">" in n.html


def test_format_alert_markdown_header() -> None:
    n = format_alert(SAMPLE_ALERT)
    assert "## high_cpu" in n.markdown


def test_format_alert_site_name_in_subject() -> None:
    n = format_alert(SAMPLE_ALERT, site_name="My Site")
    assert "My Site" in n.subject


def test_format_alert_for_channel_plain() -> None:
    n = format_alert(SAMPLE_ALERT)
    assert n.for_channel("plain") == n.plain


def test_format_alert_for_channel_html() -> None:
    n = format_alert(SAMPLE_ALERT)
    assert n.for_channel("html") == n.html


def test_format_alert_for_channel_markdown() -> None:
    n = format_alert(SAMPLE_ALERT)
    assert n.for_channel("markdown") == n.markdown


def test_format_alert_for_channel_invalid_raises() -> None:
    n = format_alert(SAMPLE_ALERT)
    with pytest.raises(ValueError, match="unsupported channel"):
        n.for_channel("sms")


@pytest.mark.parametrize("channel", ["plain", "html", "markdown"])
def test_format_alert_all_channels_non_empty(channel) -> None:
    n = format_alert(SAMPLE_ALERT)
    assert len(n.for_channel(channel)) > 0


# ---------------------------------------------------------------------------
# format_drift_report
# ---------------------------------------------------------------------------


def test_format_drift_subject_detected_when_drift() -> None:
    n = format_drift_report(SAMPLE_DRIFT)
    assert "Detected" in n.subject


def test_format_drift_plain_mentions_drifted_feature() -> None:
    n = format_drift_report(SAMPLE_DRIFT)
    assert "distance_km" in n.plain


def test_format_drift_plain_no_drift_when_all_ok() -> None:
    drift = {"status": "ok", "features": {"weight_kg": {"drift_detected": False}}}
    n = format_drift_report(drift)
    assert "OK" in n.subject


def test_format_drift_html_non_empty() -> None:
    n = format_drift_report(SAMPLE_DRIFT)
    assert len(n.html) > 0


def test_format_drift_markdown_non_empty() -> None:
    n = format_drift_report(SAMPLE_DRIFT)
    assert len(n.markdown) > 0


def test_format_drift_for_channel_plain() -> None:
    n = format_drift_report(SAMPLE_DRIFT)
    assert n.for_channel("plain") == n.plain


def test_format_drift_for_channel_invalid_raises() -> None:
    n = format_drift_report(SAMPLE_DRIFT)
    with pytest.raises(ValueError):
        n.for_channel("telegram")


# ---------------------------------------------------------------------------
# format_daily_summary
# ---------------------------------------------------------------------------


def test_format_summary_subject_contains_date() -> None:
    n = format_daily_summary(SAMPLE_SUMMARY)
    assert "2024-01-15" in n.subject


def test_format_summary_plain_contains_kwh() -> None:
    n = format_daily_summary(SAMPLE_SUMMARY)
    assert "450" in n.plain


def test_format_summary_plain_contains_peak() -> None:
    n = format_daily_summary(SAMPLE_SUMMARY)
    assert "85" in n.plain


def test_format_summary_html_has_table() -> None:
    n = format_daily_summary(SAMPLE_SUMMARY)
    assert "<table" in n.html


def test_format_summary_markdown_has_pipe_table() -> None:
    n = format_daily_summary(SAMPLE_SUMMARY)
    assert "|" in n.markdown


def test_format_summary_for_channel_all_channels() -> None:
    n = format_daily_summary(SAMPLE_SUMMARY)
    for channel in ("plain", "html", "markdown"):
        body = n.for_channel(channel)
        assert len(body) > 0


@pytest.mark.parametrize(
    "total_kwh,peak_kw",
    [
        (0.0, 0.0),
        (10000.0, 500.0),
        (1.5, 0.1),
    ],
)
def test_format_summary_various_values(total_kwh: float, peak_kw: float) -> None:
    summary = {**SAMPLE_SUMMARY, "total_kwh": total_kwh, "peak_kw": peak_kw}
    n = format_daily_summary(summary)
    assert isinstance(n, SummaryNotification)
    assert len(n.plain) > 0
