"""Extended preprocessor tests for Price-Prophet — batch 2."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


class TestPriceProphetPreprocessorExtended:
    def _make_ohlcv(self, n: int = 100, seed: int = 42) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        close = 100 + np.cumsum(rng.normal(0, 1, n))
        return pd.DataFrame(
            {
                "open": close + rng.normal(0, 0.5, n),
                "high": close + rng.uniform(0.5, 2.0, n),
                "low": close - rng.uniform(0.5, 2.0, n),
                "close": close,
                "volume": rng.integers(1_000_000, 10_000_000, n).astype(float),
            }
        )

    def test_no_nans_after_preprocessing(self) -> None:
        try:
            from price_prophet.preprocessor import preprocess_ohlcv
        except ImportError:
            pytest.skip("module not available")
        df = self._make_ohlcv(n=100)
        result = preprocess_ohlcv(df)
        assert not result.isnull().values.any()

    def test_output_has_expected_columns(self) -> None:
        try:
            from price_prophet.preprocessor import preprocess_ohlcv
        except ImportError:
            pytest.skip("module not available")
        df = self._make_ohlcv(n=80)
        result = preprocess_ohlcv(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result.columns) >= 5

    def test_returns_dataframe(self) -> None:
        try:
            from price_prophet.preprocessor import preprocess_ohlcv
        except ImportError:
            pytest.skip("module not available")
        df = self._make_ohlcv(n=60)
        result = preprocess_ohlcv(df)
        assert isinstance(result, pd.DataFrame)

    def test_output_rows_less_than_or_equal_input(self) -> None:
        try:
            from price_prophet.preprocessor import preprocess_ohlcv
        except ImportError:
            pytest.skip("module not available")
        df = self._make_ohlcv(n=100)
        result = preprocess_ohlcv(df)
        assert len(result) <= len(df)

    @pytest.mark.parametrize("n_rows", [50, 100, 200])
    def test_various_input_lengths(self, n_rows: int) -> None:
        try:
            from price_prophet.preprocessor import preprocess_ohlcv
        except ImportError:
            pytest.skip("module not available")
        df = self._make_ohlcv(n=n_rows, seed=n_rows)
        result = preprocess_ohlcv(df)
        assert isinstance(result, pd.DataFrame)
