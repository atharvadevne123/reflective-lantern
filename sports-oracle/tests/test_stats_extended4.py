"""Extended metrics collector tests for Sports-Oracle — batch 4."""

from __future__ import annotations

import threading

import pytest

from app.stats import MetricsCollector, get_collector


def test_inc_new_counter_starts_from_zero():
    mc = MetricsCollector()
    mc.inc("custom_counter")
    snapshot = mc.snapshot()
    assert snapshot["custom_counter"] == 1


def test_inc_multiple_times_accumulates():
    mc = MetricsCollector()
    mc.inc("predict_total", 5)
    mc.inc("predict_total", 3)
    snapshot = mc.snapshot()
    assert snapshot["predict_total"] == 8


def test_inc_default_increment_is_one():
    mc = MetricsCollector()
    mc.inc("predict_errors")
    snapshot = mc.snapshot()
    assert snapshot["predict_errors"] == 1


def test_record_latency_increases_sample_count():
    mc = MetricsCollector()
    mc.record_latency(10.5)
    mc.record_latency(20.0)
    snapshot = mc.snapshot()
    assert snapshot["latency_samples"] == 2


def test_record_latency_buffer_capped_at_1000():
    mc = MetricsCollector()
    for i in range(1200):
        mc.record_latency(float(i))
    snapshot = mc.snapshot()
    assert snapshot["latency_samples"] == 1000


def test_snapshot_includes_all_expected_keys():
    mc = MetricsCollector()
    snapshot = mc.snapshot()
    expected = {
        "predict_total",
        "predict_errors",
        "health_checks",
        "uptime_seconds",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
    }
    assert expected.issubset(set(snapshot.keys()))


def test_snapshot_uptime_non_negative():
    mc = MetricsCollector()
    snapshot = mc.snapshot()
    assert snapshot["uptime_seconds"] >= 0.0


def test_latency_percentiles_zero_when_no_data():
    mc = MetricsCollector()
    snapshot = mc.snapshot()
    assert snapshot["latency_p50_ms"] == 0.0
    assert snapshot["latency_p95_ms"] == 0.0
    assert snapshot["latency_p99_ms"] == 0.0


def test_latency_p99_gte_p50():
    mc = MetricsCollector()
    for v in [1.0, 5.0, 10.0, 50.0, 100.0, 200.0, 500.0]:
        mc.record_latency(v)
    snapshot = mc.snapshot()
    assert snapshot["latency_p99_ms"] >= snapshot["latency_p50_ms"]


def test_get_collector_returns_singleton():
    c1 = get_collector()
    c2 = get_collector()
    assert c1 is c2


def test_concurrent_inc_thread_safe():
    mc = MetricsCollector()
    threads = [threading.Thread(target=lambda: mc.inc("predict_total")) for _ in range(50)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    snapshot = mc.snapshot()
    assert snapshot["predict_total"] == 50


@pytest.mark.parametrize("counter", ["health_checks", "drift_checks", "retrains"])
def test_all_default_counters_start_at_zero(counter: str):
    mc = MetricsCollector()
    snapshot = mc.snapshot()
    assert snapshot[counter] == 0
