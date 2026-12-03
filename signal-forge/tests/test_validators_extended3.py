"""Extended tests for signal-forge app/validators.py (batch 3)."""

from __future__ import annotations

import pytest

from app.exceptions import ValidationError
from app.validators import (
    MAX_CLOSE_PRICE,
    MAX_MARKET_RETURN,
    MAX_VOLUME,
    MIN_MARKET_RETURN,
    validate_close,
    validate_market_return,
    validate_predict_input,
    validate_volume,
)


class TestValidateCloseExtended:
    def test_zero_valid(self) -> None:
        validate_close(0.0)

    def test_positive_valid(self) -> None:
        validate_close(100.0)

    def test_at_max_valid(self) -> None:
        validate_close(MAX_CLOSE_PRICE)

    def test_above_max_raises(self) -> None:
        with pytest.raises(ValidationError):
            validate_close(MAX_CLOSE_PRICE + 1.0)

    def test_error_message_contains_value(self) -> None:
        with pytest.raises(ValidationError, match=str(int(MAX_CLOSE_PRICE + 100))):
            validate_close(MAX_CLOSE_PRICE + 100)

    @pytest.mark.parametrize("price", [1.0, 100.0, 1000.0, 50000.0, MAX_CLOSE_PRICE])
    def test_valid_prices(self, price: float) -> None:
        validate_close(price)


class TestValidateVolumeExtended:
    def test_zero_valid(self) -> None:
        validate_volume(0.0)

    def test_positive_valid(self) -> None:
        validate_volume(1_000_000.0)

    def test_at_max_valid(self) -> None:
        validate_volume(MAX_VOLUME)

    def test_above_max_raises(self) -> None:
        with pytest.raises(ValidationError):
            validate_volume(MAX_VOLUME + 1.0)

    @pytest.mark.parametrize("vol", [0.0, 1000.0, 1e9, MAX_VOLUME])
    def test_valid_volumes(self, vol: float) -> None:
        validate_volume(vol)


class TestValidateMarketReturnExtended:
    def test_zero_valid(self) -> None:
        validate_market_return(0.0)

    def test_at_min_valid(self) -> None:
        validate_market_return(MIN_MARKET_RETURN)

    def test_at_max_valid(self) -> None:
        validate_market_return(MAX_MARKET_RETURN)

    def test_above_max_raises(self) -> None:
        with pytest.raises(ValidationError):
            validate_market_return(MAX_MARKET_RETURN + 0.001)

    def test_below_min_raises(self) -> None:
        with pytest.raises(ValidationError):
            validate_market_return(MIN_MARKET_RETURN - 0.001)

    def test_error_message_contains_value(self) -> None:
        with pytest.raises(ValidationError, match="1.5"):
            validate_market_return(1.5)

    @pytest.mark.parametrize("r", [-1.0, -0.5, 0.0, 0.5, 1.0])
    def test_valid_range_parametrized(self, r: float) -> None:
        validate_market_return(r)


class TestValidatePredictInputExtended:
    def test_all_valid_no_raise(self) -> None:
        validate_predict_input(100.0, 1_000_000.0, 0.05)

    def test_invalid_close_raises(self) -> None:
        with pytest.raises(ValidationError):
            validate_predict_input(MAX_CLOSE_PRICE + 1.0, 1_000.0, 0.0)

    def test_invalid_volume_raises(self) -> None:
        with pytest.raises(ValidationError):
            validate_predict_input(100.0, MAX_VOLUME + 1.0, 0.0)

    def test_invalid_market_return_raises(self) -> None:
        with pytest.raises(ValidationError):
            validate_predict_input(100.0, 1_000.0, 1.5)

    def test_boundary_values_valid(self) -> None:
        validate_predict_input(MAX_CLOSE_PRICE, MAX_VOLUME, MAX_MARKET_RETURN)
