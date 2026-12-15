"""Extended validation tests for Sport-Cast — batch 4."""

from __future__ import annotations

import pytest

from app.validation import (
    validate_elo_range,
    validate_match_features,
    validate_probability_bounds,
    validate_win_loss_draws,
)


def test_validate_win_loss_draws_exactly_5_no_error():
    validate_win_loss_draws(2, 2, 1)


def test_validate_win_loss_draws_zero_sum_no_error():
    validate_win_loss_draws(0, 0, 0)


def test_validate_win_loss_draws_exceeds_5_raises():
    with pytest.raises(ValueError, match="exceeds 5"):
        validate_win_loss_draws(3, 2, 1)


def test_validate_win_loss_draws_label_in_error():
    with pytest.raises(ValueError, match="home"):
        validate_win_loss_draws(4, 2, 0, label="home")


def test_validate_probability_zero_ok():
    validate_probability_bounds(0.0, "home_win_prob")


def test_validate_probability_one_ok():
    validate_probability_bounds(1.0, "draw_prob")


def test_validate_probability_below_zero_raises():
    with pytest.raises(ValueError):
        validate_probability_bounds(-0.01, "away_win_prob")


def test_validate_probability_above_one_raises():
    with pytest.raises(ValueError):
        validate_probability_bounds(1.001, "home_win_prob")


def test_validate_elo_minimum_ok():
    validate_elo_range(100.0)


def test_validate_elo_maximum_ok():
    validate_elo_range(2500.0)


def test_validate_elo_below_minimum_raises():
    with pytest.raises(ValueError, match="100"):
        validate_elo_range(99.9)


def test_validate_elo_above_maximum_raises():
    with pytest.raises(ValueError, match="2500"):
        validate_elo_range(2501.0)


def test_validate_match_features_large_elo_gap_warning():
    payload = {
        "home_elo": 2000.0,
        "away_elo": 1000.0,
        "home_wins_last5": 2,
        "home_draws_last5": 1,
        "home_losses_last5": 2,
        "away_wins_last5": 2,
        "away_draws_last5": 1,
        "away_losses_last5": 2,
    }
    warnings = validate_match_features(payload)
    assert any("Elo" in w for w in warnings)


def test_validate_match_features_valid_payload_no_warnings():
    payload = {
        "home_elo": 1500.0,
        "away_elo": 1480.0,
        "home_wins_last5": 3,
        "home_draws_last5": 1,
        "home_losses_last5": 1,
        "away_wins_last5": 2,
        "away_draws_last5": 2,
        "away_losses_last5": 1,
    }
    warnings = validate_match_features(payload)
    assert warnings == []


@pytest.mark.parametrize(
    "wins,draws,losses",
    [
        (5, 0, 0),
        (0, 5, 0),
        (0, 0, 5),
        (1, 2, 2),
    ],
)
def test_validate_win_loss_draws_valid_combinations(wins: int, draws: int, losses: int):
    validate_win_loss_draws(wins, draws, losses)
