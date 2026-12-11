"""Extended warranty tracker tests for Fleet-Mind — batch 2."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from app.warranty_tracker import (
    WarrantyRecord,
    active_warranties,
    expiring_soon,
    warranty_coverage_rate,
)

TODAY = date(2026, 6, 1)


@pytest.fixture()
def valid_warranty() -> WarrantyRecord:
    return WarrantyRecord(
        vehicle_id="V001",
        component="engine",
        start_date=date(2024, 1, 1),
        expiry_date=TODAY + timedelta(days=365),
        max_km=100_000.0,
        current_km=50_000.0,
    )


@pytest.fixture()
def expired_by_date() -> WarrantyRecord:
    return WarrantyRecord(
        vehicle_id="V002",
        component="brakes",
        start_date=date(2022, 1, 1),
        expiry_date=TODAY - timedelta(days=1),
        current_km=0.0,
    )


@pytest.fixture()
def expired_by_km() -> WarrantyRecord:
    return WarrantyRecord(
        vehicle_id="V003",
        component="tyres",
        start_date=date(2024, 1, 1),
        expiry_date=TODAY + timedelta(days=365),
        max_km=50_000.0,
        current_km=55_000.0,
    )


def test_is_expired_by_date_false_when_active(valid_warranty):
    assert not valid_warranty.is_expired_by_date(TODAY)


def test_is_expired_by_date_true_when_past(expired_by_date):
    assert expired_by_date.is_expired_by_date(TODAY)


def test_is_expired_by_km_false_when_under_limit(valid_warranty):
    assert not valid_warranty.is_expired_by_km()


def test_is_expired_by_km_true_when_over_limit(expired_by_km):
    assert expired_by_km.is_expired_by_km()


def test_is_expired_by_km_false_when_no_limit():
    record = WarrantyRecord("V004", "battery", date(2024, 1, 1), TODAY + timedelta(days=100))
    assert not record.is_expired_by_km()


def test_days_remaining_positive_for_active(valid_warranty):
    assert valid_warranty.days_remaining(TODAY) > 0


def test_days_remaining_negative_for_expired(expired_by_date):
    assert expired_by_date.days_remaining(TODAY) < 0


def test_km_remaining_returns_correct_value(valid_warranty):
    expected = 100_000.0 - 50_000.0
    assert valid_warranty.km_remaining() == pytest.approx(expected, abs=0.01)


def test_km_remaining_none_when_no_limit():
    record = WarrantyRecord("V005", "suspension", date(2024, 1, 1), TODAY + timedelta(days=100))
    assert record.km_remaining() is None


def test_km_remaining_clamped_at_zero(expired_by_km):
    assert expired_by_km.km_remaining() == pytest.approx(0.0, abs=0.01)


def test_expiring_soon_includes_record_within_window(valid_warranty):
    near_expiry = WarrantyRecord(
        "V006", "filter", date(2024, 1, 1),
        TODAY + timedelta(days=15), current_km=0.0
    )
    result = expiring_soon([near_expiry, valid_warranty], within_days=30, today=TODAY)
    assert near_expiry in result
    assert valid_warranty not in result


def test_expiring_soon_excludes_already_expired(expired_by_date):
    result = expiring_soon([expired_by_date], within_days=30, today=TODAY)
    assert expired_by_date not in result


def test_active_warranties_filters_expired(valid_warranty, expired_by_date):
    result = active_warranties([valid_warranty, expired_by_date], today=TODAY)
    assert valid_warranty in result
    assert expired_by_date not in result


def test_warranty_coverage_rate_all_active(valid_warranty):
    rate = warranty_coverage_rate([valid_warranty, valid_warranty], today=TODAY)
    assert rate == pytest.approx(1.0, abs=1e-4)


def test_warranty_coverage_rate_none_active(expired_by_date):
    rate = warranty_coverage_rate([expired_by_date, expired_by_date], today=TODAY)
    assert rate == pytest.approx(0.0, abs=1e-4)


def test_warranty_coverage_rate_empty_returns_zero():
    assert warranty_coverage_rate([], today=TODAY) == pytest.approx(0.0, abs=1e-4)
