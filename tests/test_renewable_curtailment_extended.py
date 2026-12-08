"""Extended tests for curtailment_index in app.renewable_curtailment."""

from __future__ import annotations

import pytest

from app.renewable_curtailment import curtailment_index


class TestCurtailmentIndex:
    def test_full_curtailment_returns_one(self) -> None:
        assert curtailment_index(1000.0, 1000.0) == pytest.approx(1.0)

    def test_no_curtailment_returns_zero(self) -> None:
        assert curtailment_index(0.0, 1000.0) == pytest.approx(0.0)

    def test_half_curtailment(self) -> None:
        assert curtailment_index(500.0, 1000.0) == pytest.approx(0.5)

    def test_above_available_clamped(self) -> None:
        assert curtailment_index(1500.0, 1000.0) == pytest.approx(1.0)

    def test_negative_curtailed_raises(self) -> None:
        with pytest.raises(ValueError):
            curtailment_index(-100.0, 1000.0)

    def test_zero_available_raises(self) -> None:
        with pytest.raises(ValueError):
            curtailment_index(100.0, 0.0)

    @pytest.mark.parametrize(
        "curtailed,available,expected",
        [
            (200.0, 1000.0, 0.2),
            (750.0, 1500.0, 0.5),
            (100.0, 400.0, 0.25),
        ],
    )
    def test_parametrized(
        self, curtailed: float, available: float, expected: float
    ) -> None:
        assert curtailment_index(curtailed, available) == pytest.approx(
            expected, rel=1e-5
        )
