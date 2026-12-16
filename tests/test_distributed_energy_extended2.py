"""Extended tests (batch 2) for app.distributed_energy."""
import pytest

from app.distributed_energy import (
    grid_import_export,
    net_metering_credit,
    self_consumption_rate,
    self_sufficiency_rate,
)


class TestGridImportExport:
    def test_generation_exceeds_load_export(self) -> None:
        # Generation 100, load 60 → export 40
        result = grid_import_export(60.0, 100.0)
        assert result == pytest.approx(-40.0)

    def test_load_exceeds_generation_import(self) -> None:
        # Load 100, generation 60 → import 40
        result = grid_import_export(100.0, 60.0)
        assert result == pytest.approx(40.0)

    def test_balanced_zero(self) -> None:
        assert grid_import_export(80.0, 80.0) == pytest.approx(0.0)

    def test_no_generation_full_import(self) -> None:
        assert grid_import_export(50.0, 0.0) == pytest.approx(50.0)


class TestNetMeteringCredit:
    def test_zero_export_zero_credit(self) -> None:
        assert net_metering_credit(0.0, 0.15, 0.08) == pytest.approx(0.0)

    def test_proportional_to_exported(self) -> None:
        c1 = net_metering_credit(100.0, 0.15, 0.08)
        c2 = net_metering_credit(200.0, 0.15, 0.08)
        assert c2 == pytest.approx(2 * c1)

    def test_full_rate_known_value(self) -> None:
        # 100 kWh at 0.10/kWh = 10
        assert net_metering_credit(100.0, 0.15, 0.10) == pytest.approx(10.0)


class TestSelfSufficiencyRate:
    def test_zero_generation_zero_rate(self) -> None:
        assert self_sufficiency_rate(0.0, 100.0) == pytest.approx(0.0)

    def test_generation_exceeds_load_one(self) -> None:
        result = self_sufficiency_rate(200.0, 100.0)
        assert result == pytest.approx(1.0)

    def test_half_load_covered(self) -> None:
        assert self_sufficiency_rate(50.0, 100.0) == pytest.approx(0.5)


class TestSelfConsumptionRate:
    def test_zero_load_zero_self_consumption(self) -> None:
        result = self_consumption_rate(100.0, 0.0)
        assert result == pytest.approx(0.0)

    def test_load_exceeds_generation_one(self) -> None:
        result = self_consumption_rate(100.0, 200.0)
        assert result == pytest.approx(1.0)

    def test_half_generation_consumed(self) -> None:
        result = self_consumption_rate(100.0, 50.0)
        assert result == pytest.approx(0.5)
