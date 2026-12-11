"""Extended tests for energy_seer app/psi.py (batch 3) — batch alert, feature rank."""

from __future__ import annotations

import pytest

from app.psi import (
    PSI_MODERATE_THRESHOLD,
    PSI_STABLE_THRESHOLD,
    psi_alert,
    psi_batch_alert,
    psi_feature_rank,
    psi_report,
    psi_series_trend,
)


class TestPsiAlert:
    def test_stable_no_alert(self) -> None:
        result = psi_alert(0.05)
        assert result["alert"] is False
        assert result["drift_level"] == "stable"

    def test_moderate_alert_true(self) -> None:
        result = psi_alert(0.15)
        assert result["alert"] is True
        assert result["drift_level"] == "moderate"

    def test_significant_alert_true(self) -> None:
        result = psi_alert(0.30)
        assert result["alert"] is True
        assert result["drift_level"] == "significant"

    def test_message_contains_feature_name(self) -> None:
        result = psi_alert(0.30, feature_name="age")
        assert "age" in result["message"]

    def test_stable_message_ok_prefix(self) -> None:
        result = psi_alert(0.05, feature_name="income")
        assert result["message"].startswith("OK:")

    def test_moderate_message_warning_prefix(self) -> None:
        result = psi_alert(0.15, feature_name="income")
        assert result["message"].startswith("WARNING:")

    def test_significant_message_alert_prefix(self) -> None:
        result = psi_alert(0.30, feature_name="income")
        assert result["message"].startswith("ALERT:")

    def test_boundary_stable_threshold(self) -> None:
        result = psi_alert(PSI_STABLE_THRESHOLD - 0.001)
        assert result["drift_level"] == "stable"

    def test_boundary_moderate_threshold(self) -> None:
        result = psi_alert(PSI_MODERATE_THRESHOLD - 0.001)
        assert result["drift_level"] == "moderate"

    def test_psi_value_in_message(self) -> None:
        result = psi_alert(0.1234)
        assert "0.1234" in result["message"]

    @pytest.mark.parametrize(
        "psi_val,expected_level",
        [
            (0.0, "stable"),
            (0.09, "stable"),
            (0.10, "moderate"),
            (0.24, "moderate"),
            (0.25, "significant"),
            (1.0, "significant"),
        ],
    )
    def test_level_mapping(self, psi_val: float, expected_level: str) -> None:
        result = psi_alert(psi_val)
        assert result["drift_level"] == expected_level


class TestPsiSeriesTrend:
    def test_empty_list_returns_defaults(self) -> None:
        result = psi_series_trend([])
        assert result["mean_psi"] == 0.0
        assert result["max_psi"] == 0.0
        assert result["escalating"] is False
        assert result["drift_level"] == "stable"

    def test_single_value_no_escalation(self) -> None:
        result = psi_series_trend([0.05])
        assert result["escalating"] is False

    def test_escalating_detected(self) -> None:
        values = [0.05, 0.05, 0.05, 0.30]
        result = psi_series_trend(values)
        assert result["escalating"] is True

    def test_stable_series_not_escalating(self) -> None:
        values = [0.05, 0.06, 0.05, 0.06]
        result = psi_series_trend(values)
        assert result["escalating"] is False

    def test_max_psi_correct(self) -> None:
        values = [0.05, 0.20, 0.10]
        result = psi_series_trend(values)
        assert result["max_psi"] == pytest.approx(0.20, abs=1e-5)

    def test_drift_level_uses_last_value(self) -> None:
        values = [0.01, 0.01, 0.30]
        result = psi_series_trend(values)
        assert result["drift_level"] == "significant"


class TestPsiFeatureRank:
    def test_returns_list(self) -> None:
        distributions = {
            "a": (list(range(20)), list(range(20))),
        }
        result = psi_feature_rank(distributions)
        assert isinstance(result, list)

    def test_each_entry_has_keys(self) -> None:
        distributions = {
            "a": (list(range(20)), list(range(20))),
        }
        result = psi_feature_rank(distributions)
        assert "feature" in result[0]
        assert "psi" in result[0]
        assert "drift_level" in result[0]

    def test_sorted_descending(self) -> None:
        ref = list(range(20))
        distributions = {
            "stable_feat": (ref, ref),
            "drifted_feat": (ref, [100.0] * 20),
        }
        result = psi_feature_rank(distributions)
        psies = [float(r["psi"]) for r in result]
        assert psies == sorted(psies, reverse=True)

    def test_empty_distributions(self) -> None:
        result = psi_feature_rank({})
        assert result == []


class TestPsiReport:
    def test_summary_key_present(self) -> None:
        distributions = {"feat": (list(range(20)), list(range(20)))}
        result = psi_report(distributions)
        assert "summary" in result

    def test_summary_has_drifted_features(self) -> None:
        distributions = {"feat": (list(range(20)), list(range(20)))}
        result = psi_report(distributions)
        assert "drifted_features" in result["summary"]

    def test_drifted_features_zero_for_stable(self) -> None:
        ref = list(range(20))
        distributions = {"stable": (ref, ref)}
        result = psi_report(distributions)
        assert result["summary"]["drifted_features"] == 0

    def test_worst_feature_identified(self) -> None:
        ref = list(range(20))
        distributions = {
            "good": (ref, ref),
            "bad": (ref, [100.0] * 20),
        }
        result = psi_report(distributions)
        assert result["summary"]["worst_feature"] == "bad"

    def test_all_feature_keys_present(self) -> None:
        ref = list(range(20))
        distributions = {"x": (ref, ref), "y": (ref, ref)}
        result = psi_report(distributions)
        assert "x" in result
        assert "y" in result

    def test_empty_distributions(self) -> None:
        result = psi_report({})
        assert result == {}


class TestPsiBatchAlert:
    def test_returns_list(self) -> None:
        result = psi_batch_alert({"feat": 0.05})
        assert isinstance(result, list)

    def test_each_entry_has_alert_key(self) -> None:
        result = psi_batch_alert({"feat": 0.05})
        assert "alert" in result[0]

    def test_empty_dict(self) -> None:
        result = psi_batch_alert({})
        assert result == []

    def test_multiple_features(self) -> None:
        result = psi_batch_alert({"a": 0.05, "b": 0.15, "c": 0.30})
        assert len(result) == 3
