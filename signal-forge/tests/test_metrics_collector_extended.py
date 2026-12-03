"""Extended tests for signal-forge app/metrics_collector.py."""

from __future__ import annotations

import pytest

from app.metrics_collector import Counter, Histogram, MetricsRegistry, get_registry


class TestCounterExtended:
    def test_initial_value_zero(self) -> None:
        c = Counter(name="test")
        assert c.value == pytest.approx(0.0)

    def test_inc_default_amount_one(self) -> None:
        c = Counter(name="test")
        c.inc()
        assert c.value == pytest.approx(1.0)

    def test_inc_custom_amount(self) -> None:
        c = Counter(name="test")
        c.inc(5.0)
        assert c.value == pytest.approx(5.0)

    def test_multiple_increments_accumulate(self) -> None:
        c = Counter(name="test")
        for _ in range(10):
            c.inc()
        assert c.value == pytest.approx(10.0)

    def test_fractional_increment(self) -> None:
        c = Counter(name="test")
        c.inc(0.5)
        c.inc(0.5)
        assert c.value == pytest.approx(1.0)

    def test_name_stored(self) -> None:
        c = Counter(name="my_counter")
        assert c.name == "my_counter"


class TestHistogramExtended:
    def test_initial_count_zero(self) -> None:
        h = Histogram(name="lat")
        assert h.count == 0

    def test_initial_mean_zero(self) -> None:
        h = Histogram(name="lat")
        assert h.mean == pytest.approx(0.0)

    def test_observe_increments_count(self) -> None:
        h = Histogram(name="lat")
        h.observe(10.0)
        assert h.count == 1

    def test_mean_after_one_observation(self) -> None:
        h = Histogram(name="lat")
        h.observe(0.5)
        assert h.mean == pytest.approx(0.5)

    def test_mean_after_multiple_observations(self) -> None:
        h = Histogram(name="lat")
        h.observe(0.1)
        h.observe(0.3)
        assert h.mean == pytest.approx(0.2)

    def test_count_accumulates(self) -> None:
        h = Histogram(name="lat")
        for _ in range(5):
            h.observe(1.0)
        assert h.count == 5

    def test_name_stored(self) -> None:
        h = Histogram(name="my_hist")
        assert h.name == "my_hist"


class TestMetricsRegistryExtended:
    def test_counter_created_on_first_access(self) -> None:
        reg = MetricsRegistry()
        c = reg.counter("requests")
        assert isinstance(c, Counter)

    def test_same_counter_returned_on_second_access(self) -> None:
        reg = MetricsRegistry()
        c1 = reg.counter("requests")
        c2 = reg.counter("requests")
        assert c1 is c2

    def test_histogram_created_on_first_access(self) -> None:
        reg = MetricsRegistry()
        h = reg.histogram("latency")
        assert isinstance(h, Histogram)

    def test_same_histogram_returned_on_second_access(self) -> None:
        reg = MetricsRegistry()
        h1 = reg.histogram("latency")
        h2 = reg.histogram("latency")
        assert h1 is h2

    def test_snapshot_has_counters_key(self) -> None:
        reg = MetricsRegistry()
        assert "counters" in reg.snapshot()

    def test_snapshot_has_histograms_key(self) -> None:
        reg = MetricsRegistry()
        assert "histograms" in reg.snapshot()

    def test_snapshot_counter_value_correct(self) -> None:
        reg = MetricsRegistry()
        reg.counter("hits").inc(3.0)
        snap = reg.snapshot()
        assert snap["counters"]["hits"] == pytest.approx(3.0)

    def test_snapshot_histogram_count_correct(self) -> None:
        reg = MetricsRegistry()
        reg.histogram("lat").observe(0.1)
        reg.histogram("lat").observe(0.2)
        snap = reg.snapshot()
        assert snap["histograms"]["lat"]["count"] == 2

    def test_snapshot_histogram_mean_ms_correct(self) -> None:
        reg = MetricsRegistry()
        reg.histogram("lat").observe(0.1)
        snap = reg.snapshot()
        assert snap["histograms"]["lat"]["mean_ms"] == pytest.approx(100.0)

    def test_different_counters_independent(self) -> None:
        reg = MetricsRegistry()
        reg.counter("a").inc(3.0)
        reg.counter("b").inc(7.0)
        snap = reg.snapshot()
        assert snap["counters"]["a"] == pytest.approx(3.0)
        assert snap["counters"]["b"] == pytest.approx(7.0)


class TestGetRegistryExtended:
    def test_returns_metrics_registry(self) -> None:
        assert isinstance(get_registry(), MetricsRegistry)

    def test_same_instance_returned(self) -> None:
        assert get_registry() is get_registry()
