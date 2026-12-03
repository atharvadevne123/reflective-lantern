"""Extended tests for ops-vision app/constants.py (batch 2)."""

from __future__ import annotations

import pytest

from app.constants import (
    APP_DESCRIPTION,
    APP_NAME,
    DEFAULT_PAGINATION_LIMIT,
    HEALTH_EXEMPT_PATHS,
    MAX_BATCH_SIZE,
    MAX_PAGINATION_LIMIT,
    MAX_TOP_K,
    MIN_QUERY_LENGTH,
    SEVERITY_CRITICAL_THRESHOLD,
    SEVERITY_HIGH_THRESHOLD,
    SEVERITY_LEVELS,
    SEVERITY_MEDIUM_THRESHOLD,
    is_valid_severity,
    severity_from_confidence,
)


class TestSeverityThresholdsExtended:
    def test_critical_above_high(self) -> None:
        assert SEVERITY_CRITICAL_THRESHOLD > SEVERITY_HIGH_THRESHOLD

    def test_high_above_medium(self) -> None:
        assert SEVERITY_HIGH_THRESHOLD > SEVERITY_MEDIUM_THRESHOLD

    def test_medium_above_zero(self) -> None:
        assert SEVERITY_MEDIUM_THRESHOLD > 0.0

    def test_critical_at_most_one(self) -> None:
        assert SEVERITY_CRITICAL_THRESHOLD <= 1.0

    def test_all_thresholds_in_unit_interval(self) -> None:
        for t in (SEVERITY_MEDIUM_THRESHOLD, SEVERITY_HIGH_THRESHOLD, SEVERITY_CRITICAL_THRESHOLD):
            assert 0.0 <= t <= 1.0


class TestSeverityLevelsExtended:
    def test_contains_low(self) -> None:
        assert "low" in SEVERITY_LEVELS

    def test_contains_critical(self) -> None:
        assert "critical" in SEVERITY_LEVELS

    def test_all_strings(self) -> None:
        for level in SEVERITY_LEVELS:
            assert isinstance(level, str)

    def test_no_duplicates(self) -> None:
        assert len(SEVERITY_LEVELS) == len(set(SEVERITY_LEVELS))


class TestIsValidSeverityExtended:
    @pytest.mark.parametrize("level", ["low", "medium", "high", "critical"])
    def test_valid_levels(self, level: str) -> None:
        assert is_valid_severity(level) is True

    @pytest.mark.parametrize("level", ["CRITICAL", "unknown", "", "moderate"])
    def test_invalid_levels(self, level: str) -> None:
        assert is_valid_severity(level) is False

    def test_case_sensitive(self) -> None:
        assert is_valid_severity("High") is False


class TestSeverityFromConfidenceExtended:
    def test_zero_gives_low(self) -> None:
        assert severity_from_confidence(0.0) == "low"

    def test_critical_at_exact_threshold(self) -> None:
        assert severity_from_confidence(SEVERITY_CRITICAL_THRESHOLD) == "critical"

    def test_high_just_below_critical(self) -> None:
        assert severity_from_confidence(SEVERITY_CRITICAL_THRESHOLD - 0.01) == "high"

    def test_medium_at_exact_threshold(self) -> None:
        assert severity_from_confidence(SEVERITY_MEDIUM_THRESHOLD) == "medium"

    def test_low_just_below_medium(self) -> None:
        assert severity_from_confidence(SEVERITY_MEDIUM_THRESHOLD - 0.01) == "low"

    def test_one_gives_critical(self) -> None:
        assert severity_from_confidence(1.0) == "critical"

    @pytest.mark.parametrize("confidence", [0.0, 0.3, 0.6, 0.8, 0.95])
    def test_always_valid_severity(self, confidence: float) -> None:
        result = severity_from_confidence(confidence)
        assert result in SEVERITY_LEVELS


class TestAppConstantsExtended:
    def test_app_name_non_empty(self) -> None:
        assert len(APP_NAME) > 0

    def test_app_description_non_empty(self) -> None:
        assert len(APP_DESCRIPTION) > 0

    def test_max_batch_size_positive(self) -> None:
        assert MAX_BATCH_SIZE > 0

    def test_max_top_k_positive(self) -> None:
        assert MAX_TOP_K > 0

    def test_min_query_length_positive(self) -> None:
        assert MIN_QUERY_LENGTH > 0

    def test_health_exempt_paths_contains_health(self) -> None:
        assert "/health" in HEALTH_EXEMPT_PATHS

    def test_pagination_max_above_default(self) -> None:
        assert MAX_PAGINATION_LIMIT > DEFAULT_PAGINATION_LIMIT
