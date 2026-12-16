"""Extended tests (batch 2) for app.power_quality."""
import math

import pytest

from app.power_quality import crest_factor, k_factor, rms_voltage, thd_voltage


class TestRmsVoltage:
    def test_dc_voltage(self) -> None:
        # Constant voltage = DC; RMS = value
        assert rms_voltage([10.0] * 100) == pytest.approx(10.0)

    def test_sine_wave_rms(self) -> None:
        # Peak 10V sine: RMS = 10/sqrt(2) ≈ 7.071
        samples = [10.0 * math.sin(2 * math.pi * i / 100) for i in range(100)]
        result = rms_voltage(samples)
        assert result == pytest.approx(10.0 / math.sqrt(2), rel=1e-2)

    def test_empty_raises(self) -> None:
        with pytest.raises((ValueError, ZeroDivisionError)):
            rms_voltage([])


class TestCrestFactor:
    def test_dc_crest_factor_one(self) -> None:
        assert crest_factor(10.0, 10.0) == pytest.approx(1.0)

    def test_sine_wave_crest_sqrt2(self) -> None:
        assert crest_factor(10.0, 10.0 / math.sqrt(2)) == pytest.approx(math.sqrt(2), rel=1e-3)

    def test_always_at_least_one(self) -> None:
        result = crest_factor(10.0, 7.0)
        assert result >= 1.0


class TestThdVoltage:
    def test_no_harmonics_zero_thd(self) -> None:
        assert thd_voltage(230.0, []) == pytest.approx(0.0)

    def test_proportional_to_harmonic_amplitude(self) -> None:
        t1 = thd_voltage(230.0, [10.0])
        t2 = thd_voltage(230.0, [20.0])
        assert t2 == pytest.approx(2 * t1, rel=1e-3)

    def test_multiple_harmonics_add_in_quadrature(self) -> None:
        # sqrt(3^2 + 4^2) / 10 * 100 = 50%
        result = thd_voltage(10.0, [3.0, 4.0])
        assert result == pytest.approx(50.0, rel=1e-3)

    def test_non_negative(self) -> None:
        result = thd_voltage(230.0, [5.0, 3.0, 2.0])
        assert result >= 0.0


class TestKFactor:
    def test_no_harmonics_k_factor_one(self) -> None:
        # Only fundamental (n=1): K = 1^2 * 1^2 = 1
        result = k_factor(1.0, [])
        assert result == pytest.approx(1.0)

    def test_harmonics_increase_k_factor(self) -> None:
        k0 = k_factor(1.0, [])
        k1 = k_factor(1.0, [0.5])
        assert k1 > k0

    def test_non_negative(self) -> None:
        result = k_factor(10.0, [5.0, 3.0])
        assert result >= 0.0
