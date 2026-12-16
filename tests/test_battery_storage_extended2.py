"""Extended tests (batch 2) for app.battery_storage."""
import pytest

from app.battery_storage import (
    BatterySystem,
    peak_shaving_threshold,
    storage_adequacy_ratio,
    usable_energy_kwh,
)


class TestUsableEnergyKwh:
    def test_full_soc_max_energy(self) -> None:
        battery = BatterySystem(100.0, 50.0, 50.0)
        result = usable_energy_kwh(battery, 100.0)
        assert result > 0.0

    def test_zero_soc_no_energy(self) -> None:
        battery = BatterySystem(100.0, 50.0, 50.0)
        result = usable_energy_kwh(battery, 0.0)
        assert result == pytest.approx(0.0)

    def test_proportional_to_soc(self) -> None:
        battery = BatterySystem(100.0, 50.0, 50.0)
        e1 = usable_energy_kwh(battery, 50.0)
        e2 = usable_energy_kwh(battery, 100.0)
        assert e2 > e1


class TestStorageAdequacyRatio:
    def test_just_adequate_one(self) -> None:
        # 400 kWh / (100 kW * 4 h) = 1.0
        result = storage_adequacy_ratio(400.0, 100.0, 4.0)
        assert result == pytest.approx(1.0)

    def test_oversized_above_one(self) -> None:
        result = storage_adequacy_ratio(500.0, 100.0, 4.0)
        assert result > 1.0

    def test_undersized_below_one(self) -> None:
        result = storage_adequacy_ratio(200.0, 100.0, 4.0)
        assert result < 1.0

    def test_proportional_to_capacity(self) -> None:
        r1 = storage_adequacy_ratio(200.0, 100.0, 4.0)
        r2 = storage_adequacy_ratio(400.0, 100.0, 4.0)
        assert r2 == pytest.approx(2 * r1)


class TestPeakShavingThreshold:
    def test_zero_reduction_returns_max(self) -> None:
        profile = [10.0, 50.0, 100.0, 70.0]
        result = peak_shaving_threshold(profile, 0.0)
        assert result == pytest.approx(max(profile))

    def test_threshold_below_max_for_nonzero_reduction(self) -> None:
        profile = [10.0, 50.0, 100.0, 70.0]
        result = peak_shaving_threshold(profile, 20.0)
        assert result < max(profile)

    def test_higher_reduction_lower_threshold(self) -> None:
        profile = [10.0, 50.0, 100.0, 70.0]
        t1 = peak_shaving_threshold(profile, 10.0)
        t2 = peak_shaving_threshold(profile, 30.0)
        assert t2 <= t1
