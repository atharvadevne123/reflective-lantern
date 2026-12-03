"""Extended tests for energy_seer app/psi.py (batch 2)."""

from __future__ import annotations

import pytest

from app.psi import (
    PSI_MODERATE_THRESHOLD,
    PSI_STABLE_THRESHOLD,
    compute_psi,
    psi_report,
)


class TestComputePsiExtended:
    def test_insufficient_data_reference(self) -> None:
        result = compute_psi([1.0, 2.0], list(range(10)))
        assert result["drift_level"] == "insufficient_data"

    def test_insufficient_data_current(self) -> None:
        result = compute_psi(list(range(10)), [1.0, 2.0])
        assert result["drift_level"] == "insufficient_data"

    def test_identical_distributions_stable(self) -> None:
        data = [float(i) for i in range(50)]
        result = compute_psi(data, data)
        assert result["drift_level"] == "stable"

    def test_psi_zero_for_identical(self) -> None:
        data = [float(i) for i in range(50)]
        result = compute_psi(data, data)
        assert result["psi"] == pytest.approx(0.0, abs=0.01)

    def test_highly_different_distributions_significant(self) -> None:
        ref = [0.0] * 50
        cur = [100.0] * 50
        result = compute_psi(ref, cur)
        assert result["drift_level"] == "significant"

    def test_psi_non_negative(self) -> None:
        ref = list(range(20))
        cur = list(range(10, 30))
        result = compute_psi(ref, cur)
        assert result["psi"] >= 0.0

    def test_has_all_expected_keys(self) -> None:
        result = compute_psi(list(range(20)), list(range(20)))
        for key in ("psi", "drift_level", "bins_used"):
            assert key in result

    def test_bins_used_stored(self) -> None:
        result = compute_psi(list(range(20)), list(range(20)), bins=5)
        assert result["bins_used"] == 5

    def test_constant_distribution_stable(self) -> None:
        result = compute_psi([5.0] * 20, [5.0] * 20)
        assert result["drift_level"] == "stable"

    @pytest.mark.parametrize("bins", [5, 10, 20])
    def test_various_bin_counts(self, bins: int) -> None:
        data = [float(i) for i in range(50)]
        result = compute_psi(data, data, bins=bins)
        assert result["bins_used"] == bins

    def test_stable_threshold(self) -> None:
        assert PSI_STABLE_THRESHOLD < PSI_MODERATE_THRESHOLD


class TestPsiReportExtended:
    def test_empty_features_returns_summary(self) -> None:
        result = psi_report({})
        assert isinstance(result, dict)

    def test_feature_names_in_result(self) -> None:
        distributions = {
            "voltage": (list(range(20)), list(range(20))),
            "current": (list(range(20)), list(range(20))),
        }
        result = psi_report(distributions)
        assert "voltage" in result
        assert "current" in result

    def test_summary_key_present(self) -> None:
        distributions = {"feat": (list(range(20)), list(range(20)))}
        result = psi_report(distributions)
        assert "summary" in result

    def test_summary_has_max_psi(self) -> None:
        distributions = {"feat": (list(range(20)), list(range(20)))}
        result = psi_report(distributions)
        assert "max_psi" in result["summary"]

    def test_summary_has_worst_feature(self) -> None:
        distributions = {"feat": (list(range(20)), list(range(20)))}
        result = psi_report(distributions)
        assert "worst_feature" in result["summary"]

    def test_drifted_features_count(self) -> None:
        ref = list(range(50))
        cur = list(range(50, 100))
        distributions = {"drifted": (ref, cur), "stable": (ref, ref)}
        result = psi_report(distributions)
        assert "drifted_features" in result["summary"]

    def test_each_feature_psi_non_negative(self) -> None:
        distributions = {
            "a": (list(range(20)), list(range(20))),
            "b": (list(range(20)), list(range(10, 30))),
        }
        result = psi_report(distributions)
        for key in ("a", "b"):
            assert result[key]["psi"] >= 0.0
