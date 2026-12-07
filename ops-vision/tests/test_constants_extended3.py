"""Extended tests for ops-vision constants and severity helpers."""

from __future__ import annotations

import pytest

from app.constants import (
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


class TestSeverityThresholds:
    def test_critical_above_high(self):
        assert SEVERITY_CRITICAL_THRESHOLD > SEVERITY_HIGH_THRESHOLD

    def test_high_above_medium(self):
        assert SEVERITY_HIGH_THRESHOLD > SEVERITY_MEDIUM_THRESHOLD

    def test_critical_at_or_below_one(self):
        assert SEVERITY_CRITICAL_THRESHOLD <= 1.0

    def test_medium_above_zero(self):
        assert SEVERITY_MEDIUM_THRESHOLD > 0.0


class TestSeverityLevels:
    def test_has_four_levels(self):
        assert len(SEVERITY_LEVELS) == 4

    def test_contains_critical(self):
        assert "critical" in SEVERITY_LEVELS

    def test_contains_high(self):
        assert "high" in SEVERITY_LEVELS

    def test_contains_medium(self):
        assert "medium" in SEVERITY_LEVELS

    def test_contains_low(self):
        assert "low" in SEVERITY_LEVELS


class TestIsValidSeverity:
    @pytest.mark.parametrize("level", ["low", "medium", "high", "critical"])
    def test_valid_levels(self, level):
        assert is_valid_severity(level) is True

    def test_invalid_string(self):
        assert is_valid_severity("extreme") is False

    def test_empty_string_invalid(self):
        assert is_valid_severity("") is False

    def test_case_sensitive_upper(self):
        assert is_valid_severity("HIGH") is False

    def test_returns_bool(self):
        assert isinstance(is_valid_severity("low"), bool)


class TestSeverityFromConfidence:
    def test_at_critical_threshold(self):
        result = severity_from_confidence(SEVERITY_CRITICAL_THRESHOLD)
        assert result == "critical"

    def test_above_critical_threshold(self):
        result = severity_from_confidence(0.99)
        assert result == "critical"

    def test_at_high_threshold(self):
        result = severity_from_confidence(SEVERITY_HIGH_THRESHOLD)
        assert result == "high"

    def test_between_high_and_critical(self):
        mid = (SEVERITY_HIGH_THRESHOLD + SEVERITY_CRITICAL_THRESHOLD) / 2
        result = severity_from_confidence(mid)
        assert result == "high"

    def test_at_medium_threshold(self):
        result = severity_from_confidence(SEVERITY_MEDIUM_THRESHOLD)
        assert result == "medium"

    def test_below_medium_is_low(self):
        result = severity_from_confidence(0.1)
        assert result == "low"

    def test_zero_is_low(self):
        result = severity_from_confidence(0.0)
        assert result == "low"

    def test_returns_string(self):
        assert isinstance(severity_from_confidence(0.5), str)

    @pytest.mark.parametrize(
        "conf,expected",
        [
            (0.95, "critical"),
            (0.80, "high"),
            (0.60, "medium"),
            (0.20, "low"),
        ],
    )
    def test_various_confidences(self, conf, expected):
        assert severity_from_confidence(conf) == expected


class TestNumericConstants:
    def test_max_batch_size_positive(self):
        assert MAX_BATCH_SIZE > 0

    def test_max_top_k_positive(self):
        assert MAX_TOP_K > 0

    def test_min_query_length_positive(self):
        assert MIN_QUERY_LENGTH > 0

    def test_default_pagination_limit_positive(self):
        assert DEFAULT_PAGINATION_LIMIT > 0

    def test_max_pagination_limit_above_default(self):
        assert MAX_PAGINATION_LIMIT >= DEFAULT_PAGINATION_LIMIT

    def test_health_exempt_paths_contains_health(self):
        assert "/health" in HEALTH_EXEMPT_PATHS

    def test_health_exempt_paths_frozenset(self):
        assert isinstance(HEALTH_EXEMPT_PATHS, frozenset)
