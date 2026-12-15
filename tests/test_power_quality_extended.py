"""Extended tests for app/power_quality.py – rms_voltage, thd_voltage, crest_factor, en50160_compliance."""

from __future__ import annotations

import math

import pytest

from app.power_quality import (
    crest_factor,
    en50160_compliance,
    rms_voltage,
    thd_voltage,
)


class TestRmsVoltageExtended:
    def test_single_sample(self) -> None:
        assert rms_voltage([10.0]) == pytest.approx(10.0)

    def test_all_same_samples(self) -> None:
        assert rms_voltage([5.0, 5.0, 5.0]) == pytest.approx(5.0)

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError):
            rms_voltage([])

    def test_sine_wave_rms(self) -> None:
        # Sine wave: RMS = Vpeak / sqrt(2)
        n = 1000
        vpeak = 230.0 * math.sqrt(2)
        samples = [vpeak * math.sin(2 * math.pi * i / n) for i in range(n)]
        result = rms_voltage(samples)
        assert result == pytest.approx(230.0, rel=1e-3)

    def test_dc_signal(self) -> None:
        assert rms_voltage([100.0, 100.0, 100.0]) == pytest.approx(100.0)

    def test_symmetry_negative(self) -> None:
        assert rms_voltage([3.0, -3.0]) == pytest.approx(3.0)


class TestThdVoltageExtended:
    def test_no_harmonics(self) -> None:
        assert thd_voltage(230.0, []) == pytest.approx(0.0)

    def test_single_harmonic(self) -> None:
        # THD = H2/V1 * 100
        result = thd_voltage(100.0, [5.0])
        assert result == pytest.approx(5.0)

    def test_multiple_harmonics(self) -> None:
        # THD = sqrt(3^2 + 4^2) / 100 * 100 = sqrt(25) = 5%
        result = thd_voltage(100.0, [3.0, 4.0])
        assert result == pytest.approx(5.0)

    def test_zero_fundamental_raises(self) -> None:
        with pytest.raises(ValueError):
            thd_voltage(0.0, [5.0])

    def test_negative_fundamental_raises(self) -> None:
        with pytest.raises(ValueError):
            thd_voltage(-10.0, [5.0])

    @pytest.mark.parametrize("h", [1.0, 5.0, 10.0])
    def test_proportional_to_harmonic(self, h: float) -> None:
        result = thd_voltage(100.0, [h])
        assert result == pytest.approx(h)


class TestCrestFactorExtended:
    def test_pure_sine_crest_factor(self) -> None:
        # Ideal sine: crest factor = sqrt(2) ≈ 1.4142
        result = crest_factor(math.sqrt(2), 1.0)
        assert result == pytest.approx(math.sqrt(2), rel=1e-5)

    def test_dc_crest_factor_is_one(self) -> None:
        result = crest_factor(10.0, 10.0)
        assert result == pytest.approx(1.0)

    def test_negative_rms_raises(self) -> None:
        with pytest.raises(ValueError):
            crest_factor(10.0, -1.0)

    def test_from_samples(self) -> None:
        # All samples equal → crest factor = 1.0
        result = crest_factor([5.0, 5.0, 5.0])
        assert result == pytest.approx(1.0)

    def test_empty_samples_raises(self) -> None:
        with pytest.raises(ValueError):
            crest_factor([])


class TestEn50160Compliance:
    def test_nominal_voltage_compliant(self) -> None:
        assert en50160_compliance(230.0, 2.0) is True

    def test_high_thd_non_compliant(self) -> None:
        # EN 50160 THD limit is 8%
        assert en50160_compliance(230.0, 10.0) is False

    def test_low_voltage_non_compliant(self) -> None:
        # Voltage must be within ±10% of nominal (207–253 V)
        assert en50160_compliance(190.0, 2.0) is False

    def test_high_voltage_non_compliant(self) -> None:
        assert en50160_compliance(260.0, 2.0) is False

    @pytest.mark.parametrize("vrms,thd", [(230.0, 5.0), (240.0, 7.9), (220.0, 1.0)])
    def test_parametrized_compliant(self, vrms: float, thd: float) -> None:
        assert en50160_compliance(vrms, thd) is True
