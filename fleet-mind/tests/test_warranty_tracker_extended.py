"""Extended tests for fleet-mind app/warranty_tracker.py."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from app.warranty_tracker import (
    WarrantyRecord,
    active_warranties,
    expiring_soon,
    warranty_coverage_rate,
)

TODAY = date(2024, 6, 15)
FUTURE = TODAY + timedelta(days=365)
PAST = TODAY - timedelta(days=1)


def _record(
    vehicle_id: str = "V1",
    component: str = "Engine",
    start: date = date(2023, 1, 1),
    expiry: date = FUTURE,
    max_km: float | None = None,
    current_km: float = 0.0,
) -> WarrantyRecord:
    return WarrantyRecord(
        vehicle_id=vehicle_id,
        component=component,
        start_date=start,
        expiry_date=expiry,
        max_km=max_km,
        current_km=current_km,
    )


class TestWarrantyRecordExtended:
    def test_not_expired_future_date(self) -> None:
        r = _record(expiry=FUTURE)
        assert r.is_expired_by_date(TODAY) is False

    def test_expired_past_date(self) -> None:
        r = _record(expiry=PAST)
        assert r.is_expired_by_date(TODAY) is True

    def test_exact_expiry_date_not_expired(self) -> None:
        r = _record(expiry=TODAY)
        assert r.is_expired_by_date(TODAY) is False

    def test_expired_by_km_no_max_km(self) -> None:
        r = _record(max_km=None, current_km=100000.0)
        assert r.is_expired_by_km() is False

    def test_expired_by_km_over_limit(self) -> None:
        r = _record(max_km=100000.0, current_km=100001.0)
        assert r.is_expired_by_km() is True

    def test_not_expired_by_km_under_limit(self) -> None:
        r = _record(max_km=100000.0, current_km=50000.0)
        assert r.is_expired_by_km() is False

    def test_exactly_at_km_limit_not_expired(self) -> None:
        r = _record(max_km=100000.0, current_km=100000.0)
        assert r.is_expired_by_km() is False

    def test_is_expired_combines_both(self) -> None:
        r = _record(expiry=FUTURE, max_km=50000.0, current_km=60000.0)
        assert r.is_expired(TODAY) is True

    def test_is_not_expired_both_ok(self) -> None:
        r = _record(expiry=FUTURE, max_km=100000.0, current_km=50000.0)
        assert r.is_expired(TODAY) is False

    def test_days_remaining_positive(self) -> None:
        r = _record(expiry=TODAY + timedelta(days=10))
        assert r.days_remaining(TODAY) == 10

    def test_days_remaining_negative_for_expired(self) -> None:
        r = _record(expiry=TODAY - timedelta(days=5))
        assert r.days_remaining(TODAY) < 0

    def test_km_remaining_none_when_no_max(self) -> None:
        r = _record(max_km=None)
        assert r.km_remaining() is None

    def test_km_remaining_calculates_correctly(self) -> None:
        r = _record(max_km=100000.0, current_km=40000.0)
        assert r.km_remaining() == pytest.approx(60000.0)

    def test_km_remaining_clamped_at_zero(self) -> None:
        r = _record(max_km=50000.0, current_km=60000.0)
        assert r.km_remaining() == pytest.approx(0.0)


class TestExpiringSoonExtended:
    def test_empty_list_returns_empty(self) -> None:
        assert expiring_soon([], today=TODAY) == []

    def test_expired_records_excluded(self) -> None:
        r = _record(expiry=PAST)
        result = expiring_soon([r], within_days=30, today=TODAY)
        assert result == []

    def test_far_future_excluded(self) -> None:
        r = _record(expiry=TODAY + timedelta(days=90))
        result = expiring_soon([r], within_days=30, today=TODAY)
        assert result == []

    def test_expiring_within_window(self) -> None:
        r = _record(expiry=TODAY + timedelta(days=15))
        result = expiring_soon([r], within_days=30, today=TODAY)
        assert len(result) == 1

    def test_exactly_at_window_boundary(self) -> None:
        r = _record(expiry=TODAY + timedelta(days=30))
        result = expiring_soon([r], within_days=30, today=TODAY)
        assert len(result) == 1


class TestActiveWarrantiesExtended:
    def test_empty_list(self) -> None:
        assert active_warranties([], today=TODAY) == []

    def test_expired_excluded(self) -> None:
        r = _record(expiry=PAST)
        assert active_warranties([r], today=TODAY) == []

    def test_active_included(self) -> None:
        r = _record(expiry=FUTURE)
        result = active_warranties([r], today=TODAY)
        assert len(result) == 1

    def test_mixed_records(self) -> None:
        records = [_record(expiry=PAST), _record(expiry=FUTURE)]
        result = active_warranties(records, today=TODAY)
        assert len(result) == 1


class TestWarrantyCoverageRateExtended:
    def test_empty_returns_zero(self) -> None:
        assert warranty_coverage_rate([], today=TODAY) == pytest.approx(0.0)

    def test_all_active_returns_one(self) -> None:
        records = [_record(expiry=FUTURE) for _ in range(5)]
        assert warranty_coverage_rate(records, today=TODAY) == pytest.approx(1.0)

    def test_all_expired_returns_zero(self) -> None:
        records = [_record(expiry=PAST) for _ in range(5)]
        assert warranty_coverage_rate(records, today=TODAY) == pytest.approx(0.0)

    def test_half_active(self) -> None:
        records = [_record(expiry=FUTURE), _record(expiry=PAST)]
        assert warranty_coverage_rate(records, today=TODAY) == pytest.approx(0.5)
