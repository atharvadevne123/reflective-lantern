"""Extended tests for quake-net app/validation.py (batch 2)."""

from __future__ import annotations

import pytest

from app.validation import (
    FAULT_TYPES,
    REQUIRED_FIELDS,
    amplitudes_are_coherent,
    missing_fields,
    normalise_fault_type,
    out_of_range_fields,
    validate_event,
)

_VALID_PAYLOAD: dict = {
    "latitude": 35.0,
    "longitude": 139.0,
    "depth_km": 10.0,
    "station_count": 5,
    "p_wave_amplitude": 100.0,
    "s_wave_amplitude": 200.0,
    "epicentral_distance_km": 50.0,
    "fault_type": "strike_slip",
}


class TestMissingFields:
    def test_all_present_returns_empty(self) -> None:
        assert missing_fields(_VALID_PAYLOAD) == []

    def test_single_missing_field(self) -> None:
        payload = {k: v for k, v in _VALID_PAYLOAD.items() if k != "latitude"}
        result = missing_fields(payload)
        assert "latitude" in result

    def test_empty_payload_all_missing(self) -> None:
        result = missing_fields({})
        assert set(result) == set(REQUIRED_FIELDS)

    def test_extra_fields_ignored(self) -> None:
        payload = dict(_VALID_PAYLOAD)
        payload["extra_field"] = 42
        assert missing_fields(payload) == []


class TestOutOfRangeFields:
    def test_valid_payload_no_out_of_range(self) -> None:
        assert out_of_range_fields(_VALID_PAYLOAD) == []

    def test_latitude_too_high(self) -> None:
        payload = dict(_VALID_PAYLOAD, latitude=91.0)
        assert "latitude" in out_of_range_fields(payload)

    def test_latitude_too_low(self) -> None:
        payload = dict(_VALID_PAYLOAD, latitude=-91.0)
        assert "latitude" in out_of_range_fields(payload)

    def test_depth_negative(self) -> None:
        payload = dict(_VALID_PAYLOAD, depth_km=-1.0)
        assert "depth_km" in out_of_range_fields(payload)

    def test_depth_max_boundary_ok(self) -> None:
        payload = dict(_VALID_PAYLOAD, depth_km=700.0)
        assert "depth_km" not in out_of_range_fields(payload)

    def test_longitude_boundary(self) -> None:
        payload = dict(_VALID_PAYLOAD, longitude=180.0)
        assert "longitude" not in out_of_range_fields(payload)

    def test_bool_value_ignored(self) -> None:
        payload = dict(_VALID_PAYLOAD, station_count=True)
        assert "station_count" not in out_of_range_fields(payload)

    @pytest.mark.parametrize(
        "field,value",
        [
            ("latitude", 0.0),
            ("longitude", 0.0),
            ("depth_km", 350.0),
            ("station_count", 50),
        ],
    )
    def test_valid_midrange_values(self, field: str, value: float) -> None:
        payload = dict(_VALID_PAYLOAD, **{field: value})
        assert field not in out_of_range_fields(payload)


class TestNormaliseFaultType:
    @pytest.mark.parametrize("ft", FAULT_TYPES)
    def test_known_fault_types_pass_through(self, ft: str) -> None:
        assert normalise_fault_type(ft) == ft

    def test_uppercase_normalised(self) -> None:
        assert normalise_fault_type("STRIKE_SLIP") == "strike_slip"

    def test_hyphenated_becomes_underscore(self) -> None:
        assert normalise_fault_type("strike-slip") == "strike_slip"

    def test_unknown_fallback(self) -> None:
        assert normalise_fault_type("garbage") == "unknown"

    def test_whitespace_trimmed(self) -> None:
        assert normalise_fault_type("  reverse  ") == "reverse"


class TestAmplitudesAreCoherent:
    def test_valid_ratio(self) -> None:
        assert amplitudes_are_coherent(100.0, 200.0) is True

    def test_ratio_exactly_half(self) -> None:
        assert amplitudes_are_coherent(100.0, 50.0) is True

    def test_ratio_below_half(self) -> None:
        assert amplitudes_are_coherent(100.0, 49.0) is False

    def test_zero_p_wave(self) -> None:
        assert amplitudes_are_coherent(0.0, 200.0) is False

    def test_zero_s_wave(self) -> None:
        assert amplitudes_are_coherent(100.0, 0.0) is False

    def test_negative_p_wave(self) -> None:
        assert amplitudes_are_coherent(-10.0, 200.0) is False


class TestValidateEvent:
    def test_valid_payload(self) -> None:
        result = validate_event(_VALID_PAYLOAD)
        assert result["valid"] is True
        assert result["missing"] == []
        assert result["out_of_range"] == []

    def test_missing_field_invalid(self) -> None:
        payload = {k: v for k, v in _VALID_PAYLOAD.items() if k != "depth_km"}
        result = validate_event(payload)
        assert result["valid"] is False
        assert "depth_km" in result["missing"]

    def test_out_of_range_invalid(self) -> None:
        payload = dict(_VALID_PAYLOAD, latitude=200.0)
        result = validate_event(payload)
        assert result["valid"] is False

    def test_bad_amplitude_ratio_generates_warning(self) -> None:
        payload = dict(_VALID_PAYLOAD, p_wave_amplitude=100.0, s_wave_amplitude=10.0)
        result = validate_event(payload)
        assert len(result["warnings"]) > 0

    def test_unknown_fault_type_generates_warning(self) -> None:
        payload = dict(_VALID_PAYLOAD, fault_type="weird_fault")
        result = validate_event(payload)
        assert any("fault_type" in w for w in result["warnings"])

    def test_warnings_key_always_present(self) -> None:
        result = validate_event(_VALID_PAYLOAD)
        assert "warnings" in result
