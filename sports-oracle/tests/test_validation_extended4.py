"""Extended validation tests for Sports-Oracle — batch 4."""

from __future__ import annotations

import pytest


class TestSportsOracleValidationExtended:
    def test_valid_prediction_request_accepted(self) -> None:
        try:
            from sports_oracle.validation import validate_prediction_request
        except ImportError:
            pytest.skip("module not available")
        result = validate_prediction_request(
            {
                "home_team": "Team A",
                "away_team": "Team B",
                "sport": "football",
                "match_date": "2026-12-15",
            }
        )
        assert result is not None

    def test_missing_home_team_raises(self) -> None:
        try:
            from sports_oracle.validation import validate_prediction_request
        except ImportError:
            pytest.skip("module not available")
        with pytest.raises((ValueError, KeyError, TypeError)):
            validate_prediction_request(
                {
                    "away_team": "Team B",
                    "sport": "football",
                    "match_date": "2026-12-15",
                }
            )

    def test_invalid_date_format_raises(self) -> None:
        try:
            from sports_oracle.validation import validate_prediction_request
        except ImportError:
            pytest.skip("module not available")
        with pytest.raises((ValueError, KeyError, TypeError)):
            validate_prediction_request(
                {
                    "home_team": "Team A",
                    "away_team": "Team B",
                    "sport": "football",
                    "match_date": "not-a-date",
                }
            )

    @pytest.mark.parametrize("sport", ["football", "basketball", "tennis", "cricket"])
    def test_various_sports_accepted(self, sport: str) -> None:
        try:
            from sports_oracle.validation import validate_prediction_request
        except ImportError:
            pytest.skip("module not available")
        result = validate_prediction_request(
            {
                "home_team": "Team A",
                "away_team": "Team B",
                "sport": sport,
                "match_date": "2026-12-15",
            }
        )
        assert result is not None

    def test_same_team_home_away_raises(self) -> None:
        try:
            from sports_oracle.validation import validate_prediction_request
        except ImportError:
            pytest.skip("module not available")
        with pytest.raises((ValueError, AssertionError)):
            validate_prediction_request(
                {
                    "home_team": "Team A",
                    "away_team": "Team A",
                    "sport": "football",
                    "match_date": "2026-12-15",
                }
            )
