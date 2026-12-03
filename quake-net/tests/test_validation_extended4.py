"""Extended tests for quake-net app/validation.py (batch 4)."""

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


def _full_payload(**overrides) -> dict:
    base = {
        "latitude": 35.0,
        "longitude": -120.0,
        "depth_km": 10.0,
        "station_count": 5,
        "p_wave_amplitude": 1000.0,
        "s_wave_amplitude": 2000.0,
        "epicentral_distance_km": 50.0,
        "fault_type": "strike_slip",
    }
    base.update(overrides)
    return base


class TestMissingFieldsExtended:
    def test_empty_payload_all_missing(self) -> None:
        result = missing_fields({})
        assert set(result) == set(REQUIRED_FIELDS)

    def test_full_payload_no_missing(self) -> None:
        assert missing_fields(_full_payload()) == []

    def test_one_missing_field(self) -> None:
        payload = _full_payload()
        del payload["latitude"]
        assert "latitude" in missing_fields(payload)

    def test_extra_keys_dont_affect_result(self) -> None:
        payload = _full_payload()
        payload["extra_key"] = 99
        assert missing_fields(payload) == []


class TestOutOfRangeFieldsExtended:
    def test_valid_payload_no_out_of_range(self) -> None:
        assert out_of_range_fields(_full_payload()) == []

    def test_latitude_above_90_flagged(self) -> None:
        assert "latitude" in out_of_range_fields(_full_payload(latitude=91.0))

    def test_latitude_below_minus_90_flagged(self) -> None:
        assert "latitude" in out_of_range_fields(_full_payload(latitude=-91.0))

    def test_longitude_at_180_valid(self) -> None:
        assert "longitude" not in out_of_range_fields(_full_payload(longitude=180.0))

    def test_depth_at_zero_valid(self) -> None:
        assert "depth_km" not in out_of_range_fields(_full_payload(depth_km=0.0))

    def test_depth_above_700_flagged(self) -> None:
        assert "depth_km" in out_of_range_fields(_full_payload(depth_km=701.0))

    def test_none_value_not_flagged(self) -> None:
        payload = _full_payload()
        payload["latitude"] = None
        assert "latitude" not in out_of_range_fields(payload)

    def test_bool_value_not_flagged(self) -> None:
        payload = _full_payload()
        payload["latitude"] = True
        assert "latitude" not in out_of_range_fields(payload)


class TestNormaliseFaultTypeExtended:
    @pytest.mark.parametrize("ft", FAULT_TYPES)
    def test_known_types_pass_through(self, ft: str) -> None:
        assert normalise_fault_type(ft) == ft

    def test_uppercase_normalised(self) -> None:
        assert normalise_fault_type("STRIKE_SLIP") == "strike_slip"

    def test_hyphen_to_underscore(self) -> None:
        assert normalise_fault_type("strike-slip") == "strike_slip"

    def test_space_to_underscore(self) -> None:
        assert normalise_fault_type("strike slip") == "strike_slip"

    def test_unknown_returns_unknown(self) -> None:
        assert normalise_fault_type("garbage") == "unknown"

    def test_whitespace_trimmed(self) -> None:
        assert normalise_fault_type("  reverse  ") == "reverse"


class TestAmplitudesAreCoherentExtended:
    def test_s_above_p_coherent(self) -> None:
        assert amplitudes_are_coherent(1000.0, 2000.0) is True

    def test_s_equal_to_p_coherent(self) -> None:
        assert amplitudes_are_coherent(1000.0, 1000.0) is True

    def test_s_exactly_half_p_coherent(self) -> None:
        assert amplitudes_are_coherent(1000.0, 500.0) is True

    def test_s_below_half_p_incoherent(self) -> None:
        assert amplitudes_are_coherent(1000.0, 400.0) is False

    def test_zero_p_incoherent(self) -> None:
        assert amplitudes_are_coherent(0.0, 1000.0) is False

    def test_zero_s_incoherent(self) -> None:
        assert amplitudes_are_coherent(1000.0, 0.0) is False

    def test_negative_p_incoherent(self) -> None:
        assert amplitudes_are_coherent(-10.0, 100.0) is False


class TestValidateEventExtended:
    def test_full_valid_payload(self) -> None:
        result = validate_event(_full_payload())
        assert result["valid"] is True

    def test_missing_field_invalid(self) -> None:
        payload = _full_payload()
        del payload["depth_km"]
        result = validate_event(payload)
        assert result["valid"] is False
        assert "depth_km" in result["missing"]

    def test_out_of_range_invalid(self) -> None:
        result = validate_event(_full_payload(latitude=200.0))
        assert result["valid"] is False
        assert "latitude" in result["out_of_range"]

    def test_incoherent_amplitudes_adds_warning(self) -> None:
        result = validate_event(_full_payload(p_wave_amplitude=1000.0, s_wave_amplitude=100.0))
        assert len(result["warnings"]) > 0

    def test_unknown_fault_type_adds_warning(self) -> None:
        result = validate_event(_full_payload(fault_type="weird_fault"))
        assert len(result["warnings"]) > 0

    def test_result_has_expected_keys(self) -> None:
        result = validate_event(_full_payload())
        for key in ("valid", "missing", "out_of_range", "warnings"):
            assert key in result

    def test_empty_payload_not_valid(self) -> None:
        result = validate_event({})
        assert result["valid"] is False
