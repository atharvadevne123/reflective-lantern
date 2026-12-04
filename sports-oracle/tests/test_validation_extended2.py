"""Second extended batch of tests for sports-oracle validation utilities."""

from __future__ import annotations

import pytest

from app.validation import (
    validate_match_features,
    validate_non_negative_int,
    validate_positive,
    validate_probability,
)


class TestValidateProbabilityExtended:
    def test_zero_valid(self):
        assert validate_probability(0.0, "prob") == 0.0

    def test_one_valid(self):
        assert validate_probability(1.0, "prob") == 1.0

    def test_midpoint_valid(self):
        assert validate_probability(0.5, "prob") == pytest.approx(0.5)

    def test_just_below_zero_raises(self):
        with pytest.raises(ValueError, match="prob"):
            validate_probability(-0.001, "prob")

    def test_just_above_one_raises(self):
        with pytest.raises(ValueError, match="prob"):
            validate_probability(1.001, "prob")

    def test_very_negative_raises(self):
        with pytest.raises(ValueError):
            validate_probability(-100.0, "home_form")

    def test_returns_float(self):
        result = validate_probability(0.75, "value")
        assert isinstance(result, float)

    def test_field_name_in_error(self):
        with pytest.raises(ValueError, match="home_form"):
            validate_probability(1.5, "home_form")

    @pytest.mark.parametrize("value", [0.0, 0.1, 0.5, 0.9, 1.0])
    def test_valid_probabilities(self, value):
        result = validate_probability(value, "p")
        assert result == pytest.approx(value)


class TestValidatePositiveExtended:
    def test_positive_value_valid(self):
        assert validate_positive(1.0, "attack") == pytest.approx(1.0)

    def test_zero_raises(self):
        with pytest.raises(ValueError, match="attack"):
            validate_positive(0.0, "attack")

    def test_negative_raises(self):
        with pytest.raises(ValueError):
            validate_positive(-5.0, "defense")

    def test_very_small_positive_valid(self):
        result = validate_positive(0.001, "field")
        assert result == pytest.approx(0.001)

    def test_returns_float(self):
        result = validate_positive(2.0, "field")
        assert isinstance(result, float)

    def test_field_name_in_error(self):
        with pytest.raises(ValueError, match="home_attack"):
            validate_positive(-1.0, "home_attack")

    @pytest.mark.parametrize("value", [0.001, 1.0, 100.0, 9999.0])
    def test_valid_positive_values(self, value):
        result = validate_positive(value, "v")
        assert result == pytest.approx(value)


class TestValidateNonNegativeIntExtended:
    def test_zero_valid(self):
        assert validate_non_negative_int(0, "wins") == 0

    def test_positive_valid(self):
        assert validate_non_negative_int(5, "wins") == 5

    def test_negative_raises(self):
        with pytest.raises(ValueError, match="wins"):
            validate_non_negative_int(-1, "wins")

    def test_returns_int(self):
        result = validate_non_negative_int(3, "count")
        assert isinstance(result, int)

    def test_field_name_in_error(self):
        with pytest.raises(ValueError, match="h2h_home_wins"):
            validate_non_negative_int(-2, "h2h_home_wins")

    @pytest.mark.parametrize("value", [0, 1, 10, 100])
    def test_valid_non_negative_ints(self, value):
        assert validate_non_negative_int(value, "v") == value


class TestValidateMatchFeaturesExtended:
    def _base_features(self) -> dict:
        return {
            "home_form": 0.6,
            "away_form": 0.4,
            "home_attack": 1.5,
            "away_attack": 1.2,
            "home_defense": 0.8,
            "away_defense": 0.9,
            "h2h_home_wins": 3,
            "h2h_draws": 2,
            "h2h_away_wins": 1,
            "home_rest_days": 7,
            "away_rest_days": 5,
        }

    def test_valid_features_returned(self):
        result = validate_match_features(self._base_features())
        assert isinstance(result, dict)

    def test_all_fields_preserved(self):
        features = self._base_features()
        result = validate_match_features(features)
        for key in features:
            assert key in result

    def test_home_form_validated(self):
        features = {**self._base_features(), "home_form": 1.5}
        with pytest.raises(ValueError):
            validate_match_features(features)

    def test_away_form_validated(self):
        features = {**self._base_features(), "away_form": -0.1}
        with pytest.raises(ValueError):
            validate_match_features(features)

    def test_home_attack_zero_raises(self):
        features = {**self._base_features(), "home_attack": 0.0}
        with pytest.raises(ValueError):
            validate_match_features(features)

    def test_negative_h2h_wins_raises(self):
        features = {**self._base_features(), "h2h_home_wins": -1}
        with pytest.raises(ValueError):
            validate_match_features(features)

    def test_home_rest_days_zero_raises(self):
        features = {**self._base_features(), "home_rest_days": 0}
        with pytest.raises(ValueError):
            validate_match_features(features)

    def test_home_rest_days_31_raises(self):
        features = {**self._base_features(), "home_rest_days": 31}
        with pytest.raises(ValueError):
            validate_match_features(features)

    def test_home_rest_days_at_boundaries(self):
        for days in [1, 30]:
            features = {**self._base_features(), "home_rest_days": days}
            result = validate_match_features(features)
            assert result["home_rest_days"] == days

    def test_missing_optional_field_no_error(self):
        features = {k: v for k, v in self._base_features().items()
                    if k != "h2h_draws"}
        result = validate_match_features(features)
        assert "h2h_draws" not in result

    def test_extra_fields_preserved(self):
        features = {**self._base_features(), "extra_field": "value"}
        result = validate_match_features(features)
        assert result["extra_field"] == "value"

    def test_coerces_form_to_float(self):
        features = {**self._base_features(), "home_form": 0.6}
        result = validate_match_features(features)
        assert isinstance(result["home_form"], float)

    def test_coerces_rest_days_to_int(self):
        features = {**self._base_features(), "home_rest_days": 7}
        result = validate_match_features(features)
        assert isinstance(result["home_rest_days"], int)

    @pytest.mark.parametrize("away_rest", [1, 7, 14, 30])
    def test_valid_rest_days_range(self, away_rest):
        features = {**self._base_features(), "away_rest_days": away_rest}
        result = validate_match_features(features)
        assert result["away_rest_days"] == away_rest
