"""Extended tests (batch 2) for app.load_profile."""
import pytest

from app.load_profile import (
    base_load,
    load_factor,
    max_ramp_rate,
    night_load_fraction,
    peak_to_average_ratio,
)


class TestLoadFactor:
    def test_flat_profile_one(self) -> None:
        flat = [100.0] * 24
        assert load_factor(flat) == pytest.approx(1.0)

    def test_peaky_profile_less_than_one(self) -> None:
        profile = [10.0] * 23 + [1000.0]
        result = load_factor(profile)
        assert result < 1.0

    def test_range_zero_to_one(self) -> None:
        profile = [i * 10.0 for i in range(1, 25)]
        result = load_factor(profile)
        assert 0.0 <= result <= 1.0


class TestBaseLoad:
    def test_flat_profile_base_equals_value(self) -> None:
        flat = [50.0] * 24
        result = base_load(flat)
        assert result == pytest.approx(50.0)

    def test_base_load_less_than_max(self) -> None:
        profile = [10.0] * 20 + [100.0, 200.0, 300.0, 400.0]
        result = base_load(profile)
        assert result < max(profile)

    def test_base_load_positive(self) -> None:
        profile = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0] * 4
        result = base_load(profile)
        assert result > 0.0


class TestPeakToAverageRatio:
    def test_flat_profile_one(self) -> None:
        flat = [100.0] * 24
        assert peak_to_average_ratio(flat) == pytest.approx(1.0)

    def test_always_at_least_one(self) -> None:
        profile = [10.0, 20.0, 30.0, 40.0, 50.0] * 4 + [100.0, 200.0, 300.0, 400.0]
        result = peak_to_average_ratio(profile)
        assert result >= 1.0

    def test_peakier_means_higher_ratio(self) -> None:
        p1 = [80.0, 100.0] * 12
        p2 = [10.0, 190.0] * 12
        r1 = peak_to_average_ratio(p1)
        r2 = peak_to_average_ratio(p2)
        assert r2 > r1


class TestMaxRampRate:
    def test_flat_profile_zero_ramp(self) -> None:
        flat = [100.0] * 24
        assert max_ramp_rate(flat) == pytest.approx(0.0)

    def test_step_change_detected(self) -> None:
        profile = [10.0] * 12 + [110.0] * 12
        result = max_ramp_rate(profile)
        assert result == pytest.approx(100.0)

    def test_always_non_negative(self) -> None:
        profile = [100.0, 50.0, 80.0, 30.0, 70.0] * 4 + [100.0, 90.0, 80.0, 70.0]
        result = max_ramp_rate(profile)
        assert result >= 0.0


class TestNightLoadFraction:
    def test_all_night_one(self) -> None:
        # hours 22-23, 0-5 = night; build a 24-h profile
        profile = [0.0] * 24
        for h in list(range(22, 24)) + list(range(0, 6)):
            profile[h] = 100.0
        result = night_load_fraction(profile)
        assert result == pytest.approx(1.0)

    def test_no_night_zero(self) -> None:
        profile = [0.0] * 24
        for h in range(6, 22):
            profile[h] = 100.0
        result = night_load_fraction(profile)
        assert result == pytest.approx(0.0)
