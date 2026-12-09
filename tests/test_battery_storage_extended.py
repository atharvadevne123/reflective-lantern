"""Extended tests for storage_adequacy_ratio in app.battery_storage."""

from __future__ import annotations

import pytest

from app.battery_storage import storage_adequacy_ratio


class TestStorageAdequacyRatio:
    def test_exact_coverage_returns_one(self) -> None:
        assert storage_adequacy_ratio(400.0, 100.0, 4.0) == pytest.approx(1.0)

    def test_oversized_storage_above_one(self) -> None:
        result = storage_adequacy_ratio(500.0, 100.0, 4.0)
        assert result > 1.0

    def test_undersized_storage_below_one(self) -> None:
        result = storage_adequacy_ratio(200.0, 100.0, 4.0)
        assert result == pytest.approx(0.5)

    def test_zero_storage_returns_zero(self) -> None:
        assert storage_adequacy_ratio(0.0, 100.0, 4.0) == pytest.approx(0.0)

    def test_zero_peak_demand_raises(self) -> None:
        with pytest.raises(ValueError):
            storage_adequacy_ratio(400.0, 0.0, 4.0)

    def test_zero_duration_raises(self) -> None:
        with pytest.raises(ValueError):
            storage_adequacy_ratio(400.0, 100.0, 0.0)

    def test_negative_capacity_raises(self) -> None:
        with pytest.raises(ValueError):
            storage_adequacy_ratio(-100.0, 100.0, 4.0)

    @pytest.mark.parametrize(
        "cap,peak,hours,expected",
        [
            (800.0, 200.0, 4.0, 1.0),
            (300.0, 100.0, 4.0, 0.75),
            (1000.0, 50.0, 2.0, 10.0),
        ],
    )
    def test_parametrized(
        self, cap: float, peak: float, hours: float, expected: float
    ) -> None:
        assert storage_adequacy_ratio(cap, peak, hours) == pytest.approx(
            expected, rel=1e-5
        )
