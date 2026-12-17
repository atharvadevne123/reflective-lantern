"""Extended tests for metrics_collector module."""

from __future__ import annotations

import pytest

from app.metrics_collector import (
    Counter,
    Gauge,
    Histogram,
    MetricsRegistry,
    get_registry,
)


def test_counter_basic() -> None:
    c = Counter(name="requests")
    assert c.value == 0


def test_counter_inc() -> None:
    c = Counter(name="requests")
    c.inc()
    assert c.value == 1


def test_counter_inc_by() -> None:
    c = Counter(name="requests")
    c.inc(5)
    assert c.value == 5


def test_counter_reset() -> None:
    c = Counter(name="requests")
    c.inc(10)
    c.reset()
    assert c.value == 0


def test_gauge_set() -> None:
    g = Gauge(name="temperature")
    g.set(42.5)
    assert g.value == 42.5


def test_gauge_inc() -> None:
    g = Gauge(name="temp")
    g.set(10.0)
    g.inc(5.0)
    assert g.value == 15.0


def test_gauge_dec() -> None:
    g = Gauge(name="temp")
    g.set(10.0)
    g.dec(3.0)
    assert g.value == 7.0


def test_histogram_observe() -> None:
    h = Histogram(name="latency")
    h.observe(0.1)
    h.observe(0.5)
    h.observe(1.0)
    assert h.count == 3


def test_histogram_sum_and_count() -> None:
    h = Histogram(name="size")
    h.observe(10.0)
    h.observe(20.0)
    assert h.count == 2
    assert h.sum == pytest.approx(30.0)


def test_metrics_registry_counter() -> None:
    reg = MetricsRegistry()
    c = reg.counter("http_requests")
    assert isinstance(c, Counter)


def test_metrics_registry_gauge() -> None:
    reg = MetricsRegistry()
    g = reg.gauge("cpu_usage")
    assert isinstance(g, Gauge)


def test_metrics_registry_histogram() -> None:
    reg = MetricsRegistry()
    h = reg.histogram("response_time")
    assert isinstance(h, Histogram)


def test_metrics_registry_get() -> None:
    reg = MetricsRegistry()
    reg.counter("my_counter")
    metric = reg.get("my_counter")
    assert isinstance(metric, Counter)


def test_metrics_registry_get_missing() -> None:
    reg = MetricsRegistry()
    assert reg.get("nonexistent") is None


def test_metrics_registry_names() -> None:
    reg = MetricsRegistry()
    reg.counter("a")
    reg.gauge("b")
    names = reg.names()
    assert "a" in names
    assert "b" in names


def test_metrics_registry_remove() -> None:
    reg = MetricsRegistry()
    reg.counter("temp_metric")
    reg.remove("temp_metric")
    assert reg.get("temp_metric") is None


def test_get_registry_returns_singleton() -> None:
    r1 = get_registry()
    r2 = get_registry()
    assert r1 is r2
