"""Third batch of extended tests for sports-oracle metrics collector."""

from __future__ import annotations

import threading
import time

import pytest

from app.stats import MetricsCollector, get_collector


class TestMetricsCollectorExtended:
    """Additional edge-case coverage for MetricsCollector."""

    def setup_method(self):
        self.collector = MetricsCollector()

    def test_initial_counters_zero(self):
        snap = self.collector.snapshot()
        assert snap["predict_total"] == 0
        assert snap["predict_errors"] == 0
        assert snap["health_checks"] == 0
        assert snap["drift_checks"] == 0
        assert snap["retrains"] == 0

    def test_inc_known_counter(self):
        self.collector.inc("predict_total")
        snap = self.collector.snapshot()
        assert snap["predict_total"] == 1

    def test_inc_by_multiple(self):
        self.collector.inc("predict_total", 10)
        snap = self.collector.snapshot()
        assert snap["predict_total"] == 10

    def test_inc_accumulates(self):
        self.collector.inc("health_checks", 3)
        self.collector.inc("health_checks", 2)
        snap = self.collector.snapshot()
        assert snap["health_checks"] == 5

    def test_inc_new_counter_created(self):
        self.collector.inc("custom_counter")
        snap = self.collector.snapshot()
        assert snap["custom_counter"] == 1

    def test_record_latency_single(self):
        self.collector.record_latency(42.5)
        snap = self.collector.snapshot()
        assert snap["latency_samples"] == 1
        assert snap["latency_p50_ms"] == pytest.approx(42.5)

    def test_record_latency_multiple(self):
        for i in range(100):
            self.collector.record_latency(float(i))
        snap = self.collector.snapshot()
        assert snap["latency_samples"] == 100

    def test_latency_buffer_capped_at_1000(self):
        for i in range(1500):
            self.collector.record_latency(float(i))
        snap = self.collector.snapshot()
        assert snap["latency_samples"] <= 1000

    def test_snapshot_has_uptime(self):
        snap = self.collector.snapshot()
        assert "uptime_seconds" in snap
        assert snap["uptime_seconds"] >= 0.0

    def test_uptime_increases(self):
        snap1 = self.collector.snapshot()
        time.sleep(0.05)
        snap2 = self.collector.snapshot()
        assert snap2["uptime_seconds"] >= snap1["uptime_seconds"]

    def test_no_latency_samples_zero_percentiles(self):
        snap = self.collector.snapshot()
        assert snap["latency_p50_ms"] == 0.0
        assert snap["latency_p95_ms"] == 0.0
        assert snap["latency_p99_ms"] == 0.0

    def test_percentiles_ordered(self):
        for v in range(100):
            self.collector.record_latency(float(v))
        snap = self.collector.snapshot()
        assert snap["latency_p50_ms"] <= snap["latency_p95_ms"] <= snap["latency_p99_ms"]

    def test_snapshot_contains_latency_samples_key(self):
        snap = self.collector.snapshot()
        assert "latency_samples" in snap

    def test_snapshot_returns_dict(self):
        snap = self.collector.snapshot()
        assert isinstance(snap, dict)

    def test_thread_safety_concurrent_inc(self):
        num_threads = 10
        increments = 100

        def worker():
            for _ in range(increments):
                self.collector.inc("predict_total")

        threads = [threading.Thread(target=worker) for _ in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        snap = self.collector.snapshot()
        assert snap["predict_total"] == num_threads * increments

    def test_thread_safety_concurrent_latency(self):
        def worker():
            for i in range(50):
                self.collector.record_latency(float(i))

        threads = [threading.Thread(target=worker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        snap = self.collector.snapshot()
        assert snap["latency_samples"] <= 1000

    def test_snapshot_is_copy_not_reference(self):
        self.collector.inc("predict_total", 5)
        snap1 = self.collector.snapshot()
        self.collector.inc("predict_total", 3)
        snap2 = self.collector.snapshot()
        assert snap1["predict_total"] != snap2["predict_total"]

    def test_inc_zero_no_change(self):
        self.collector.inc("predict_total", 0)
        snap = self.collector.snapshot()
        assert snap["predict_total"] == 0

    @pytest.mark.parametrize(
        "counter", ["predict_total", "predict_errors", "health_checks", "drift_checks", "retrains"]
    )
    def test_all_default_counters_present(self, counter):
        snap = self.collector.snapshot()
        assert counter in snap


class TestGetCollectorSingleton:
    def test_returns_metrics_collector(self):
        collector = get_collector()
        assert isinstance(collector, MetricsCollector)

    def test_same_instance_returned(self):
        c1 = get_collector()
        c2 = get_collector()
        assert c1 is c2

    def test_singleton_state_persists(self):
        collector = get_collector()
        before = collector.snapshot()["predict_total"]
        collector.inc("predict_total")
        after = get_collector().snapshot()["predict_total"]
        assert after == before + 1
