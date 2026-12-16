"""Extended tests (batch 2) for app.grid_stability."""

from __future__ import annotations

import pytest

from app.grid_stability import (
    apparent_power_kva,
    is_frequency_normal,
    is_voltage_normal,
    power_factor,
)


class TestApparentPowerKva:
    def test_zero_reactive_equals_active(self) -> None:
        assert apparent_power_kva(100.0, 0.0) == pytest.approx(100.0)

    def test_increases_with_reactive(self) -> None:
        s1 = apparent_power_kva(100.0, 0.0)
        s2 = apparent_power_kva(100.0, 50.0)
        assert s2 > s1

    def test_pythagorean_relationship(self) -> None:
        result = apparent_power_kva(3.0, 4.0)
        assert result == pytest.approx(5.0)

    @pytest.mark.parametrize("p,q,expected", [
        (0.0, 0.0, 0.0),
        (5.0, 12.0, 13.0),
    ])
    def test_parametrized(self, p: float, q: float, expected: float) -> None:
        assert apparent_power_kva(p, q) == pytest.approx(expected)


class TestIsFrequencyNormal:
    def test_nominal_50hz_normal(self) -> None:
        assert is_frequency_normal(50.0) is True

    def test_49hz_within_tolerance(self) -> None:
        assert is_frequency_normal(49.6) is True

    def test_48hz_outside_tolerance(self) -> None:
        assert is_frequency_normal(48.0) is False

    def test_52hz_outside_tolerance(self) -> None:
        assert is_frequency_normal(52.0) is False

    def test_60hz_nominal_normal(self) -> None:
        assert is_frequency_normal(60.0, nominal_hz=60.0) is True

    @pytest.mark.parametrize("freq,nominal,tol,expected", [
        (50.0, 50.0, 0.5, True),
        (49.4, 50.0, 0.5, False),
        (50.5, 50.0, 0.5, True),
        (50.6, 50.0, 0.5, False),
    ])
    def test_parametrized(
        self, freq: float, nominal: float, tol: float, expected: bool
    ) -> None:
        assert is_frequency_normal(freq, nominal, tol) is expected


class TestIsVoltageNormal:
    def test_nominal_230v_normal(self) -> None:
        assert is_voltage_normal(230.0) is True

    def test_10pct_above_normal(self) -> None:
        assert is_voltage_normal(253.0) is True

    def test_11pct_above_not_normal(self) -> None:
        assert is_voltage_normal(255.4) is False

    def test_zero_voltage_not_normal(self) -> None:
        assert is_voltage_normal(0.0) is False


class TestPowerFactor:
    def test_zero_reactive_pf_one(self) -> None:
        assert power_factor(100.0, 0.0) == pytest.approx(1.0)

    def test_equal_active_reactive_less_than_one(self) -> None:
        pf = power_factor(100.0, 100.0)
        assert pf < 1.0
        assert pf > 0.0

    def test_clamped_between_zero_and_one(self) -> None:
        pf = power_factor(50.0, 86.6)
        assert 0.0 <= pf <= 1.0

    def test_proportional_relationship(self) -> None:
        pf1 = power_factor(100.0, 0.0)
        pf2 = power_factor(0.0, 100.0)
        assert pf1 > pf2
