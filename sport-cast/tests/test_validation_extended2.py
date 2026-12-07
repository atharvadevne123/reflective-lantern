"""Extended tests for sport-cast app/validation.py (batch 2)."""

from __future__ import annotations

import pytest

from app.validation import (
    validate_elo_range,
    validate_match_features,
    validate_probability_bounds,
    validate_win_loss_draws,
)


class TestValidateWinLossDrawsExtended:
    def test_all_zeros_valid(self) -> None:
        validate_win_loss_draws(0, 0, 0, "test")

    def test_exactly_five_valid(self) -> None:
        validate_win_loss_draws(2, 2, 1, "test")

    def test_six_raises(self) -> None:
        with pytest.raises(ValueError, match="exceeds 5"):
            validate_win_loss_draws(2, 2, 2, "test")

    def test_error_message_contains_label(self) -> None:
        with pytest.raises(ValueError, match="home"):
            validate_win_loss_draws(3, 2, 2, "home")

    def test_no_label_still_raises(self) -> None:
        with pytest.raises(ValueError):
            validate_win_loss_draws(3, 2, 2)

    @pytest.mark.parametrize(
        ("w", "d", "losses"),
        [(1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 2, 1), (5, 0, 0)],
    )
    def test_valid_combinations(self, w: int, d: int, losses: int) -> None:
        validate_win_loss_draws(w, d, losses)

    @pytest.mark.parametrize(
        ("w", "d", "losses"),
        [(3, 2, 2), (5, 1, 0), (0, 0, 10)],
    )
    def test_invalid_combinations(self, w: int, d: int, losses: int) -> None:
        with pytest.raises(ValueError):
            validate_win_loss_draws(w, d, losses)


class TestValidateProbabilityBoundsExtended:
    def test_zero_valid(self) -> None:
        validate_probability_bounds(0.0, "p")

    def test_one_valid(self) -> None:
        validate_probability_bounds(1.0, "p")

    def test_half_valid(self) -> None:
        validate_probability_bounds(0.5, "p")

    def test_just_below_zero_raises(self) -> None:
        with pytest.raises(ValueError):
            validate_probability_bounds(-0.001, "p")

    def test_just_above_one_raises(self) -> None:
        with pytest.raises(ValueError):
            validate_probability_bounds(1.001, "p")

    def test_error_message_contains_name(self) -> None:
        with pytest.raises(ValueError, match="draw_prob"):
            validate_probability_bounds(1.5, "draw_prob")

    @pytest.mark.parametrize("v", [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    def test_valid_range(self, v: float) -> None:
        validate_probability_bounds(v, "p")


class TestValidateEloRangeExtended:
    def test_at_lower_boundary_valid(self) -> None:
        validate_elo_range(100.0)

    def test_at_upper_boundary_valid(self) -> None:
        validate_elo_range(2500.0)

    def test_just_below_min_raises(self) -> None:
        with pytest.raises(ValueError):
            validate_elo_range(99.9)

    def test_just_above_max_raises(self) -> None:
        with pytest.raises(ValueError):
            validate_elo_range(2500.1)

    def test_typical_values_valid(self) -> None:
        for elo in [800, 1200, 1500, 1800, 2200]:
            validate_elo_range(float(elo))

    def test_error_message_contains_name(self) -> None:
        with pytest.raises(ValueError, match="home_elo"):
            validate_elo_range(50.0, name="home_elo")


class TestValidateMatchFeaturesExtended:
    def _valid_payload(self) -> dict:
        return {
            "home_wins_last5": 3,
            "home_draws_last5": 1,
            "home_losses_last5": 1,
            "away_wins_last5": 2,
            "away_draws_last5": 1,
            "away_losses_last5": 2,
            "home_elo": 1500.0,
            "away_elo": 1400.0,
        }

    def test_valid_payload_no_warnings(self) -> None:
        warnings = validate_match_features(self._valid_payload())
        assert warnings == []

    def test_empty_payload_no_errors(self) -> None:
        warnings = validate_match_features({})
        assert isinstance(warnings, list)

    def test_home_wdl_exceeds_five_produces_warning(self) -> None:
        payload = self._valid_payload()
        payload["home_wins_last5"] = 3
        payload["home_draws_last5"] = 2
        payload["home_losses_last5"] = 2
        warnings = validate_match_features(payload)
        assert len(warnings) >= 1

    def test_away_wdl_exceeds_five_produces_warning(self) -> None:
        payload = self._valid_payload()
        payload["away_wins_last5"] = 3
        payload["away_draws_last5"] = 2
        payload["away_losses_last5"] = 2
        warnings = validate_match_features(payload)
        assert len(warnings) >= 1

    def test_large_elo_gap_produces_warning(self) -> None:
        payload = self._valid_payload()
        payload["home_elo"] = 2000.0
        payload["away_elo"] = 1000.0
        warnings = validate_match_features(payload)
        assert any("Elo" in w or "elo" in w.lower() for w in warnings)

    def test_returns_list(self) -> None:
        assert isinstance(validate_match_features({}), list)

    def test_multiple_violations_multiple_warnings(self) -> None:
        payload = {
            "home_wins_last5": 4,
            "home_draws_last5": 2,
            "home_losses_last5": 2,
            "away_wins_last5": 4,
            "away_draws_last5": 2,
            "away_losses_last5": 2,
        }
        warnings = validate_match_features(payload)
        assert len(warnings) >= 2
