"""Fifth extended batch of tests for quake-net event validation."""

from __future__ import annotations

import pytest

from app.validation import (
    FAULT_TYPES,
    RANGES,
    REQUIRED_FIELDS,
    amplitudes_are_coherent,
    missing_fields,
    normalise_fault_type,
    out_of_range_fields,
    validate_event,
)


def _base_event() -> dict:
    return {
        "latitude": 35.0,
        "longitude": -120.0,
        "depth_km": 10.0,
        "station_count": 5,
        "p_wave_amplitude": 100.0,
        "s_wave_amplitude": 80.0,
        "epicentral_distance_km": 50.0,
        "fault_type": "strike_slip",
    }


class TestMissingFields:
    def test_no_missing_in_complete(self):
        assert missing_fields(_base_event()) == []

    def test_detects_missing_latitude(self):
        payload = {k: v for k, v in _base_event().items() if k != "latitude"}
        assert "latitude" in missing_fields(payload)

    def test_all_required_missing(self):
        result = missing_fields({})
        assert set(result) == set(REQUIRED_FIELDS)

    def test_extra_field_no_effect(self):
        payload = {**_base_event(), "extra": "value"}
        assert missing_fields(payload) == []


class TestOutOfRangeFields:
    def test_no_out_of_range_valid(self):
        assert out_of_range_fields(_base_event()) == []

    def test_latitude_too_high(self):
        payload = {**_base_event(), "latitude": 91.0}
        assert "latitude" in out_of_range_fields(payload)

    def test_latitude_too_low(self):
        payload = {**_base_event(), "latitude": -91.0}
        assert "latitude" in out_of_range_fields(payload)

    def test_longitude_boundary(self):
        payload = {**_base_event(), "longitude": 180.0}
        assert "longitude" not in out_of_range_fields(payload)

    def test_depth_zero_valid(self):
        payload = {**_base_event(), "depth_km": 0.0}
        assert "depth_km" not in out_of_range_fields(payload)

    def test_depth_max_valid(self):
        payload = {**_base_event(), "depth_km": 700.0}
        assert "depth_km" not in out_of_range_fields(payload)

    def test_depth_exceeds_max(self):
        payload = {**_base_event(), "depth_km": 701.0}
        assert "depth_km" in out_of_range_fields(payload)

    def test_bool_value_skipped(self):
        payload = {**_base_event(), "latitude": True}
        assert "latitude" not in out_of_range_fields(payload)


class TestNormaliseFaultType:
    def test_valid_types_returned_unchanged(self):
        for ft in FAULT_TYPES:
            if ft != "unknown":
                assert normalise_fault_type(ft) == ft

    def test_uppercased_normalized(self):
        assert normalise_fault_type("STRIKE_SLIP") == "strike_slip"

    def test_hyphen_to_underscore(self):
        assert normalise_fault_type("strike-slip") == "strike_slip"

    def test_unknown_fallback(self):
        assert normalise_fault_type("xyz_fault") == "unknown"

    def test_space_to_underscore(self):
        assert normalise_fault_type("strike slip") == "strike_slip"

    @pytest.mark.parametrize("ft", ["strike_slip", "reverse", "normal", "oblique", "unknown"])
    def test_all_valid_fault_types(self, ft):
        assert normalise_fault_type(ft) == ft


class TestAmplitudesAreCoherent:
    def test_coherent_amplitudes(self):
        assert amplitudes_are_coherent(100.0, 80.0) is True

    def test_equal_amplitudes_coherent(self):
        assert amplitudes_are_coherent(100.0, 100.0) is True

    def test_s_wave_exactly_half_p(self):
        assert amplitudes_are_coherent(100.0, 50.0) is True

    def test_s_wave_below_half_p(self):
        assert amplitudes_are_coherent(100.0, 49.0) is False

    def test_zero_p_wave_incoherent(self):
        assert amplitudes_are_coherent(0.0, 100.0) is False

    def test_zero_s_wave_incoherent(self):
        assert amplitudes_are_coherent(100.0, 0.0) is False

    def test_negative_values_incoherent(self):
        assert amplitudes_are_coherent(-10.0, 80.0) is False


class TestValidateEvent:
    def test_valid_event(self):
        result = validate_event(_base_event())
        assert result["valid"] is True
        assert result["missing"] == []
        assert result["out_of_range"] == []

    def test_missing_field_invalid(self):
        payload = {k: v for k, v in _base_event().items() if k != "latitude"}
        result = validate_event(payload)
        assert result["valid"] is False
        assert "latitude" in result["missing"]

    def test_out_of_range_invalid(self):
        payload = {**_base_event(), "depth_km": 999.0}
        result = validate_event(payload)
        assert result["valid"] is False

    def test_bad_amplitude_ratio_warning(self):
        payload = {**_base_event(), "p_wave_amplitude": 100.0, "s_wave_amplitude": 1.0}
        result = validate_event(payload)
        assert any("S/P" in w for w in result["warnings"])

    def test_unknown_fault_type_warning(self):
        payload = {**_base_event(), "fault_type": "alien_fault"}
        result = validate_event(payload)
        assert any("fault_type" in w for w in result["warnings"])

    def test_has_all_keys(self):
        result = validate_event(_base_event())
        assert set(result.keys()) == {"valid", "missing", "out_of_range", "warnings"}
