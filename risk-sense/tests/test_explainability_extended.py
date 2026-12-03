"""Extended tests for risk-sense app/explainability.py."""

from __future__ import annotations

import numpy as np
import pytest

from app.explainability import (
    FEATURE_NAMES,
    RISK_FACTORS,
    adverse_action_reasons,
    top_risk_drivers,
)


class TestTopRiskDriversExtended:
    def _uniform_importances(self, n: int = 9) -> np.ndarray:
        return np.ones(n) / n

    def test_returns_list(self) -> None:
        values = np.zeros(9)
        importances = self._uniform_importances()
        result = top_risk_drivers(values, importances)
        assert isinstance(result, list)

    def test_top_n_respected(self) -> None:
        values = np.ones(9)
        importances = self._uniform_importances()
        result = top_risk_drivers(values, importances, top_n=2)
        assert len(result) == 2

    def test_default_top_n_is_three(self) -> None:
        values = np.ones(9)
        importances = self._uniform_importances()
        result = top_risk_drivers(values, importances)
        assert len(result) == 3

    def test_each_entry_has_required_keys(self) -> None:
        values = np.ones(9)
        importances = self._uniform_importances()
        for entry in top_risk_drivers(values, importances):
            assert "feature" in entry
            assert "contribution" in entry
            assert "explanation" in entry

    def test_top_contributor_has_highest_contribution(self) -> None:
        values = np.zeros(9)
        importances = np.zeros(9)
        values[0] = 10.0
        importances[0] = 1.0
        result = top_risk_drivers(values, importances, top_n=3)
        assert result[0]["feature"] == FEATURE_NAMES[0]

    def test_2d_input_accepted(self) -> None:
        values = np.ones((1, 9))
        importances = self._uniform_importances()
        result = top_risk_drivers(values, importances)
        assert len(result) == 3

    def test_mismatched_lengths_raises(self) -> None:
        with pytest.raises(ValueError):
            top_risk_drivers(np.ones(9), np.ones(5))

    def test_contributions_non_negative(self) -> None:
        values = np.random.uniform(-1, 1, 9)
        importances = np.random.uniform(0, 1, 9)
        for entry in top_risk_drivers(values, importances):
            assert entry["contribution"] >= 0.0

    def test_contributions_sorted_descending(self) -> None:
        values = np.random.uniform(0, 1, 9)
        importances = np.random.uniform(0, 1, 9)
        result = top_risk_drivers(values, importances, top_n=5)
        contribs = [e["contribution"] for e in result]
        assert contribs == sorted(contribs, reverse=True)

    def test_known_risk_factors_have_explanations(self) -> None:
        values = np.zeros(9)
        importances = np.zeros(9)
        values[0] = 5.0
        importances[0] = 1.0
        result = top_risk_drivers(values, importances, top_n=1)
        assert len(result[0]["explanation"]) > 0


class TestAdverseActionReasonsExtended:
    def _make_inputs(self) -> tuple[np.ndarray, np.ndarray]:
        values = np.array([5.0, 0.3, 0.8, 24.0, 2.0, 1.0, 10.5, 0.8, 5.25])
        importances = np.array([0.2, 0.15, 0.2, 0.05, 0.05, 0.15, 0.05, 0.1, 0.05])
        return values, importances

    def test_low_score_returns_empty(self) -> None:
        values, importances = self._make_inputs()
        result = adverse_action_reasons(values, importances, risk_score=0.3, threshold=0.5)
        assert result == []

    def test_high_score_returns_reasons(self) -> None:
        values, importances = self._make_inputs()
        result = adverse_action_reasons(values, importances, risk_score=0.8, threshold=0.5)
        assert isinstance(result, list)
        assert len(result) > 0

    def test_exactly_at_threshold_returns_reasons(self) -> None:
        values, importances = self._make_inputs()
        result = adverse_action_reasons(values, importances, risk_score=0.5, threshold=0.5)
        assert isinstance(result, list)
        assert len(result) > 0

    def test_reasons_are_strings(self) -> None:
        values, importances = self._make_inputs()
        result = adverse_action_reasons(values, importances, risk_score=0.9)
        for reason in result:
            assert isinstance(reason, str)

    def test_custom_threshold(self) -> None:
        values, importances = self._make_inputs()
        result_low = adverse_action_reasons(values, importances, risk_score=0.6, threshold=0.3)
        result_high = adverse_action_reasons(values, importances, risk_score=0.6, threshold=0.9)
        assert len(result_low) > 0
        assert len(result_high) == 0


class TestFeatureNamesAndRiskFactors:
    def test_feature_names_is_list(self) -> None:
        assert isinstance(FEATURE_NAMES, list)

    def test_feature_names_non_empty(self) -> None:
        assert len(FEATURE_NAMES) > 0

    def test_risk_factors_is_dict(self) -> None:
        assert isinstance(RISK_FACTORS, dict)

    def test_risk_factors_all_string_values(self) -> None:
        for v in RISK_FACTORS.values():
            assert isinstance(v, str)
