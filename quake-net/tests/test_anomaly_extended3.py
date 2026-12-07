"""Extended tests for quake-net seismic anomaly detection."""

from __future__ import annotations

import pandas as pd
import pytest

from app.anomaly import (
    CONTAMINATION,
    SeismicAnomalyDetector,
    iqr_outliers,
    zscore_outliers,
)
from app.similarity import SIGNATURE_COLUMNS


def _make_df(n: int = 50) -> pd.DataFrame:
    import numpy as np

    rng = np.random.default_rng(42)
    return pd.DataFrame(
        rng.uniform(0.1, 10.0, (n, len(SIGNATURE_COLUMNS))), columns=SIGNATURE_COLUMNS
    )


class TestContamination:
    def test_default_contamination_in_range(self):
        assert 0.0 < CONTAMINATION < 1.0


class TestSeismicAnomalyDetector:
    def test_not_fitted_initially(self):
        det = SeismicAnomalyDetector()
        assert det.is_fitted is False

    def test_fitted_after_fit(self):
        det = SeismicAnomalyDetector()
        df = _make_df()
        det.fit(df)
        assert det.is_fitted is True

    def test_score_before_fit_raises(self):
        det = SeismicAnomalyDetector()
        df = _make_df(5)
        with pytest.raises(ValueError, match="before fit"):
            det.score(df)

    def test_score_returns_list(self):
        det = SeismicAnomalyDetector()
        df = _make_df()
        det.fit(df)
        result = det.score(df)
        assert isinstance(result, list)

    def test_score_length_matches_input(self):
        det = SeismicAnomalyDetector()
        df = _make_df(20)
        det.fit(df)
        result = det.score(df)
        assert len(result) == 20

    def test_score_has_expected_keys(self):
        det = SeismicAnomalyDetector()
        df = _make_df(10)
        det.fit(df)
        result = det.score(df)
        for item in result:
            assert "is_anomaly" in item
            assert "anomaly_score" in item

    def test_is_anomaly_is_bool(self):
        det = SeismicAnomalyDetector()
        df = _make_df(20)
        det.fit(df)
        result = det.score(df)
        for item in result:
            assert isinstance(item["is_anomaly"], bool)

    def test_missing_column_raises(self):
        det = SeismicAnomalyDetector()
        df = _make_df()
        det.fit(df)
        bad_df = df.drop(columns=[SIGNATURE_COLUMNS[0]])
        with pytest.raises(ValueError, match="Missing signature columns"):
            det.score(bad_df)

    def test_fit_returns_self(self):
        det = SeismicAnomalyDetector()
        result = det.fit(_make_df())
        assert result is det


class TestZscoreOutliers:
    def test_too_short_returns_all_false(self):
        result = zscore_outliers([1.0, 2.0])
        assert result == [False, False]

    def test_flat_series_all_false(self):
        result = zscore_outliers([5.0] * 10)
        assert all(not f for f in result)

    def test_extreme_outlier_flagged(self):
        values = [1.0] * 20 + [1000.0]
        result = zscore_outliers(values)
        assert result[-1] is True

    def test_length_matches_input(self):
        result = zscore_outliers([1.0, 2.0, 3.0, 4.0, 5.0])
        assert len(result) == 5

    def test_returns_list_of_bools(self):
        result = zscore_outliers([1.0, 2.0, 3.0, 100.0])
        assert all(isinstance(r, bool) for r in result)

    @pytest.mark.parametrize("threshold", [2.0, 3.0, 5.0])
    def test_strict_threshold_fewer_outliers(self, threshold):
        values = list(range(50)) + [1000.0]
        result_strict = zscore_outliers(values, threshold=threshold + 2.0)
        result_loose = zscore_outliers(values, threshold=threshold - 0.5)
        assert sum(result_strict) <= sum(result_loose)


class TestIqrOutliers:
    def test_too_short_returns_all_false(self):
        result = iqr_outliers([1.0, 2.0, 3.0])
        assert result == [False, False, False]

    def test_flat_series_all_false(self):
        result = iqr_outliers([5.0] * 10)
        assert all(not f for f in result)

    def test_extreme_outlier_flagged(self):
        values = [1.0, 2.0, 3.0, 4.0, 1000.0]
        result = iqr_outliers(values)
        assert result[-1] is True

    def test_length_matches_input(self):
        result = iqr_outliers([1.0, 2.0, 3.0, 4.0, 5.0])
        assert len(result) == 5

    def test_returns_list_of_bools(self):
        result = iqr_outliers([1.0, 2.0, 3.0, 4.0, 1000.0])
        assert all(isinstance(r, bool) for r in result)
