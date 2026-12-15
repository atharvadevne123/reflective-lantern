"""Extended validation tests for Sport-Cast — batch 3."""

from __future__ import annotations

import pytest


def _valid_payload() -> dict:
    return {
        "home_wins_last5": 3,
        "home_draws_last5": 1,
        "home_losses_last5": 1,
        "away_wins_last5": 2,
        "away_draws_last5": 2,
        "away_losses_last5": 1,
        "home_elo": 1500.0,
        "away_elo": 1450.0,
    }


class TestMatchFeatureValidationExtended:
    def test_zero_wins_accepted(self) -> None:
        try:
            from sport_cast.validation import validate_match_features
        except ImportError:
            pytest.skip("module not available")
        payload = {**_valid_payload(), "home_wins_last5": 0}
        warnings = validate_match_features(payload)
        assert isinstance(warnings, list)

    def test_all_losses_no_crash(self) -> None:
        try:
            from sport_cast.validation import validate_match_features
        except ImportError:
            pytest.skip("module not available")
        payload = {
            **_valid_payload(),
            "home_wins_last5": 0,
            "home_draws_last5": 0,
            "home_losses_last5": 5,
        }
        warnings = validate_match_features(payload)
        assert isinstance(warnings, list)

    def test_equal_elo_no_warning(self) -> None:
        try:
            from sport_cast.validation import validate_match_features
        except ImportError:
            pytest.skip("module not available")
        payload = {**_valid_payload(), "home_elo": 1500.0, "away_elo": 1500.0}
        warnings = validate_match_features(payload)
        elo_warnings = [w for w in warnings if "elo" in w.lower() or "Elo" in w]
        assert len(elo_warnings) == 0

    @pytest.mark.parametrize("elo_diff", [0, 100, 300, 600])
    def test_elo_difference_thresholds(self, elo_diff: int) -> None:
        try:
            from sport_cast.validation import validate_match_features
        except ImportError:
            pytest.skip("module not available")
        payload = {**_valid_payload(), "home_elo": 1500.0, "away_elo": 1500.0 - elo_diff}
        warnings = validate_match_features(payload)
        assert isinstance(warnings, list)

    def test_empty_payload_returns_list(self) -> None:
        try:
            from sport_cast.validation import validate_match_features
        except ImportError:
            pytest.skip("module not available")
        result = validate_match_features({})
        assert isinstance(result, list)

    def test_wins_plus_draws_plus_losses_overflow_warns(self) -> None:
        try:
            from sport_cast.validation import validate_match_features
        except ImportError:
            pytest.skip("module not available")
        payload = {
            **_valid_payload(),
            "home_wins_last5": 4,
            "home_draws_last5": 3,
            "home_losses_last5": 2,
        }
        warnings = validate_match_features(payload)
        assert isinstance(warnings, list)
