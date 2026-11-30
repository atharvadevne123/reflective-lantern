"""Notification message formatters for energy alerts and reports.

Provides template-based formatters that render alert dicts, drift detection
results, and daily summaries as plain text, HTML, and Markdown strings.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "NotificationChannel",
    "AlertNotification",
    "DriftNotification",
    "SummaryNotification",
    "format_alert",
    "format_drift_report",
    "format_daily_summary",
]


class NotificationChannel(str, Enum):
    """Supported output channels."""

    PLAIN = "plain"
    HTML = "html"
    MARKDOWN = "markdown"


@dataclass
class AlertNotification:
    """Rendered alert notification in multiple formats.

    Attributes:
        subject: Short subject line.
        plain: Plain-text body.
        html: HTML body.
        markdown: Markdown body.
    """

    subject: str
    plain: str
    html: str
    markdown: str

    def for_channel(self, channel: str) -> str:
        """Return the body for a given :class:`NotificationChannel`.

        Args:
            channel: One of ``'plain'``, ``'html'``, or ``'markdown'``.

        Returns:
            The formatted body string.

        Raises:
            ValueError: If *channel* is not recognised.
        """
        if channel == NotificationChannel.PLAIN:
            return self.plain
        if channel == NotificationChannel.HTML:
            return self.html
        if channel == NotificationChannel.MARKDOWN:
            return self.markdown
        raise ValueError(f"unsupported channel: {channel!r}")


@dataclass
class DriftNotification:
    """Rendered drift-detection notification."""

    subject: str
    plain: str
    html: str
    markdown: str

    def for_channel(self, channel: str) -> str:
        """Return the body for the given channel."""
        mapping = {
            NotificationChannel.PLAIN: self.plain,
            NotificationChannel.HTML: self.html,
            NotificationChannel.MARKDOWN: self.markdown,
        }
        if channel not in mapping:
            raise ValueError(f"unsupported channel: {channel!r}")
        return mapping[channel]


@dataclass
class SummaryNotification:
    """Rendered daily/weekly summary notification."""

    subject: str
    plain: str
    html: str
    markdown: str

    def for_channel(self, channel: str) -> str:
        """Return the body for the given channel."""
        mapping = {
            NotificationChannel.PLAIN: self.plain,
            NotificationChannel.HTML: self.html,
            NotificationChannel.MARKDOWN: self.markdown,
        }
        if channel not in mapping:
            raise ValueError(f"unsupported channel: {channel!r}")
        return mapping[channel]


def format_alert(
    alert: dict[str, Any],
    site_name: str = "Energy Monitor",
) -> AlertNotification:
    """Render an alert dict as a multi-channel notification.

    Args:
        alert: Dict with keys ``name``, ``metric``, ``value``, ``threshold``,
            ``severity``, and optional ``message``.
        site_name: Name of the monitored site for the subject line.

    Returns:
        An :class:`AlertNotification` with plain, HTML, and Markdown variants.
    """
    name = alert.get("name", "alert")
    metric = alert.get("metric", "metric")
    value = alert.get("value", 0.0)
    threshold = alert.get("threshold", 0.0)
    severity = str(alert.get("severity", "warning")).upper()
    message = alert.get("message", f"{metric} exceeded threshold")

    subject = f"[{severity}] {name} — {site_name}"

    plain = (
        f"ALERT: {name}\n"
        f"Site: {site_name}\n"
        f"Severity: {severity}\n"
        f"Metric: {metric}\n"
        f"Value: {value}\n"
        f"Threshold: {threshold}\n"
        f"Detail: {message}\n"
    )

    html = (
        f"<h2 style='color:{'red' if severity == 'CRITICAL' else 'orange'}'>{name}</h2>"
        f"<p><b>Site:</b> {site_name}</p>"
        f"<p><b>Severity:</b> {severity}</p>"
        f"<p><b>Metric:</b> {metric} = <code>{value}</code> (threshold: {threshold})</p>"
        f"<p>{message}</p>"
    )

    markdown = (
        f"## {name}\n\n"
        f"**Site:** {site_name}  \n"
        f"**Severity:** `{severity}`  \n"
        f"**Metric:** `{metric}` = `{value}` (threshold: `{threshold}`)  \n\n"
        f"{message}\n"
    )

    logger.debug("Formatted alert notification: %s", name)
    return AlertNotification(subject=subject, plain=plain, html=html, markdown=markdown)


def format_drift_report(
    drift: dict[str, Any],
    site_name: str = "Energy Monitor",
) -> DriftNotification:
    """Render a drift-detection result as a multi-channel notification.

    Args:
        drift: Dict typically produced by ``run_drift_check``.
        site_name: Name of the monitored site.

    Returns:
        A :class:`DriftNotification` with plain, HTML, and Markdown variants.
    """
    status = drift.get("status", "unknown")
    features = drift.get("features", {})
    drifted = [k for k, v in features.items() if v.get("drift_detected")]

    subject = f"Drift {'Detected' if drifted else 'OK'} — {site_name}"

    plain = (
        f"Drift Check: {status}\n"
        f"Site: {site_name}\n"
        f"Drifted features: {', '.join(drifted) if drifted else 'none'}\n"
    )

    html_rows = "".join(
        f"<li style='color:red'>{f}</li>" if f in drifted else f"<li>{f}</li>"
        for f in features
    )
    html = (
        f"<h2>Drift Report — {site_name}</h2>"
        f"<p><b>Status:</b> {status}</p>"
        f"<ul>{html_rows}</ul>"
    )

    md_list = "\n".join(
        f"- :red_circle: **{f}** (drift detected)" if f in drifted else f"- :white_check_mark: {f}"
        for f in features
    )
    markdown = (
        f"## Drift Report — {site_name}\n\n"
        f"**Status:** `{status}`\n\n"
        f"{md_list or '_No features monitored._'}\n"
    )

    return DriftNotification(subject=subject, plain=plain, html=html, markdown=markdown)


def format_daily_summary(
    summary: dict[str, Any],
    site_name: str = "Energy Monitor",
) -> SummaryNotification:
    """Render a daily metrics summary as a multi-channel notification.

    Args:
        summary: Dict with ``date``, ``total_kwh``, ``peak_kw``,
            ``predictions``, and optional ``alerts`` count.
        site_name: Name of the monitored site.

    Returns:
        A :class:`SummaryNotification` with plain, HTML, and Markdown variants.
    """
    date = summary.get("date", "unknown")
    total_kwh = summary.get("total_kwh", 0.0)
    peak_kw = summary.get("peak_kw", 0.0)
    predictions = summary.get("predictions", 0)
    alerts = summary.get("alerts", 0)

    subject = f"Daily Summary {date} — {site_name}"

    plain = (
        f"Daily Summary — {site_name} ({date})\n"
        f"Total consumption: {total_kwh:.2f} kWh\n"
        f"Peak demand: {peak_kw:.2f} kW\n"
        f"Predictions served: {predictions}\n"
        f"Alerts fired: {alerts}\n"
    )

    html = (
        f"<h2>Daily Summary — {site_name}</h2>"
        f"<p><b>Date:</b> {date}</p>"
        f"<table border='1' cellpadding='4'>"
        f"<tr><td>Total kWh</td><td>{total_kwh:.2f}</td></tr>"
        f"<tr><td>Peak kW</td><td>{peak_kw:.2f}</td></tr>"
        f"<tr><td>Predictions</td><td>{predictions}</td></tr>"
        f"<tr><td>Alerts</td><td>{alerts}</td></tr>"
        f"</table>"
    )

    markdown = (
        f"## Daily Summary — {site_name} ({date})\n\n"
        f"| Metric | Value |\n"
        f"|--------|-------|\n"
        f"| Total kWh | {total_kwh:.2f} |\n"
        f"| Peak kW | {peak_kw:.2f} |\n"
        f"| Predictions | {predictions} |\n"
        f"| Alerts | {alerts} |\n"
    )

    return SummaryNotification(subject=subject, plain=plain, html=html, markdown=markdown)
