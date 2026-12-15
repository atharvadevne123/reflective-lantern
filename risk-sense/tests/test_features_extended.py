"""Extended tests for risk-sense credit risk feature engineering transformers."""

from __future__ import annotations

import numpy as np
import pytest

from app.features import (
    ClipOutlierTransformer,
    InteractionFeatureTransformer,
    LogIncomeTransformer,
    build_pipeline,
)

# Columns: debt_to_income, payment_history, utilization, account_age,
#          num_open_accounts, derogatory, annual_income
SAMPLE = np.array(
    [
        [0.3, 750.0, 0.2, 60, 5, 0, 80_000.0],
        [0.6, 600.0, 0.8, 24, 2, 3, 40_000.0],
        [0.1, 820.0, 0.1, 120, 8, 0, 120_000.0],
    ],
    dtype=float,
)


# ---------------------------------------------------------------------------
# LogIncomeTransformer
# ---------------------------------------------------------------------------


def test_log_income_transforms_col6():
    result = LogIncomeTransformer().fit_transform(SAMPLE)
    for i in range(len(SAMPLE)):
        expected = float(np.log1p(SAMPLE[i, 6]))
        assert result[i, 6] == pytest.approx(expected, rel=1e-5)


def test_log_income_other_cols_unchanged():
    result = LogIncomeTransformer().fit_transform(SAMPLE)
    for col in range(6):
        np.testing.assert_array_equal(result[:, col], SAMPLE[:, col])


def test_log_income_clips_negative():
    data = SAMPLE.copy()
    data[0, 6] = -1000.0  # negative income sentinel
    result = LogIncomeTransformer().fit_transform(data)
    assert result[0, 6] == pytest.approx(np.log1p(0.0))  # clipped to 0 → log1p(0)=0


def test_log_income_zero_income():
    data = SAMPLE.copy()
    data[0, 6] = 0.0
    result = LogIncomeTransformer().fit_transform(data)
    assert result[0, 6] == 0.0


# ---------------------------------------------------------------------------
# InteractionFeatureTransformer
# ---------------------------------------------------------------------------


def test_interaction_adds_two_columns():
    logged = LogIncomeTransformer().fit_transform(SAMPLE)
    result = InteractionFeatureTransformer().fit_transform(logged)
    assert result.shape[1] == logged.shape[1] + 2


def test_interaction_utilization_x_derogatory():
    logged = LogIncomeTransformer().fit_transform(SAMPLE)
    result = InteractionFeatureTransformer().fit_transform(logged)
    for i in range(len(SAMPLE)):
        expected = logged[i, 2] * logged[i, 5]
        assert result[i, -2] == pytest.approx(expected, rel=1e-5)


def test_interaction_income_per_account():
    logged = LogIncomeTransformer().fit_transform(SAMPLE)
    result = InteractionFeatureTransformer().fit_transform(logged)
    for i in range(len(SAMPLE)):
        accounts = max(logged[i, 4], 1.0)
        expected = logged[i, 6] / accounts
        assert result[i, -1] == pytest.approx(expected, rel=1e-5)


# ---------------------------------------------------------------------------
# ClipOutlierTransformer
# ---------------------------------------------------------------------------


def test_clip_outlier_fitted_then_transforms():
    cot = ClipOutlierTransformer(lower_pct=5.0, upper_pct=95.0)
    cot.fit(SAMPLE)
    result = cot.transform(SAMPLE)
    assert result.shape == SAMPLE.shape


def test_clip_outlier_clips_extreme():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(100, 7))
    data[0, 0] = 1000.0  # extreme outlier in first column
    cot = ClipOutlierTransformer(lower_pct=1.0, upper_pct=99.0)
    cot.fit(data)
    result = cot.transform(data)
    assert result[0, 0] <= cot.upper_[0]


def test_clip_outlier_no_effect_within_range():
    cot = ClipOutlierTransformer(lower_pct=0.0, upper_pct=100.0)
    cot.fit(SAMPLE)
    result = cot.transform(SAMPLE)
    np.testing.assert_array_almost_equal(result, SAMPLE)


# ---------------------------------------------------------------------------
# build_pipeline
# ---------------------------------------------------------------------------


def test_build_pipeline_returns_pipeline():
    from sklearn.pipeline import Pipeline

    p = build_pipeline()
    assert isinstance(p, Pipeline)
    assert "log_income" in p.named_steps


def test_build_pipeline_fit_transform():
    p = build_pipeline()
    result = p.fit_transform(SAMPLE)
    assert result.shape[0] == 3
    assert result.shape[1] > SAMPLE.shape[1]  # extra interaction features
