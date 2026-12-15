"""Extended tests for risk-sense app/reporting.py."""

from __future__ import annotations

import pytest

from app.reporting import (
    export_predictions_csv,
    generate_model_report,
    generate_risk_summary,
)


class TestGenerateRiskSummary:
    def test_empty_list_error(self) -> None:
        result = generate_risk_summary([])
        assert result["count"] == 0
        assert "error" in result

    def test_single_prediction_all_keys(self) -> None:
        result = generate_risk_summary([0.5])
        for key in ("count", "mean", "median", "p25", "p75", "p90", "p95", "risk_distribution"):
            assert key in result

    def test_count_correct(self) -> None:
        preds = [0.1, 0.2, 0.5, 0.8, 0.9]
        result = generate_risk_summary(preds)
        assert result["count"] == 5

    def test_mean_correct(self) -> None:
        preds = [0.0, 1.0]
        result = generate_risk_summary(preds)
        assert result["mean"] == pytest.approx(0.5)

    def test_risk_distribution_sums_to_count(self) -> None:
        preds = [0.1, 0.3, 0.6, 0.8, 0.95]
        result = generate_risk_summary(preds)
        dist = result["risk_distribution"]
        total = dist["low"] + dist["medium"] + dist["high"] + dist["very_high"]
        assert total == result["count"]

    def test_all_low_risk(self) -> None:
        preds = [0.1] * 10
        result = generate_risk_summary(preds)
        assert result["risk_distribution"]["low"] == 10
        assert result["risk_distribution"]["medium"] == 0

    def test_all_very_high_risk(self) -> None:
        preds = [0.9] * 5
        result = generate_risk_summary(preds)
        assert result["risk_distribution"]["very_high"] == 5

    def test_default_rate_in_range(self) -> None:
        preds = [0.1, 0.5, 0.9]
        result = generate_risk_summary(preds)
        assert 0.0 <= result["default_rate"] <= 1.0

    def test_p95_lte_max(self) -> None:
        preds = [float(i) / 10 for i in range(10)]
        result = generate_risk_summary(preds)
        assert result["p95"] <= max(preds)

    @pytest.mark.parametrize("n", [1, 5, 100])
    def test_various_sizes(self, n: int) -> None:
        preds = [0.5] * n
        result = generate_risk_summary(preds)
        assert result["count"] == n


class TestGenerateModelReport:
    def test_contains_header(self) -> None:
        report = generate_model_report({})
        assert "Risk-Sense" in report

    def test_contains_generated_line(self) -> None:
        report = generate_model_report({})
        assert "Generated:" in report

    def test_contains_training_samples(self) -> None:
        metrics = {"n_samples": 1000, "positive_rate": 0.3, "train_auc": 0.9, "cv_auc_mean": 0.88, "cv_auc_std": 0.02}
        report = generate_model_report(metrics)
        assert "1000" in report

    def test_returns_string(self) -> None:
        assert isinstance(generate_model_report({}), str)


class TestExportPredictionsCsv:
    def test_empty_records_has_header(self) -> None:
        csv = export_predictions_csv([])
        assert "applicant_id" in csv
        assert "risk_score" in csv

    def test_one_record_has_two_lines(self) -> None:
        records = [
            {
                "applicant_id": "A1",
                "risk_score": 0.5,
                "risk_category": "high",
                "default_probability": 0.6,
                "created_at": "2026-01-01",
            }
        ]
        csv = export_predictions_csv(records)
        lines = [ln for ln in csv.strip().split("\n") if ln]
        assert len(lines) == 2

    def test_header_fields_all_present(self) -> None:
        csv = export_predictions_csv([])
        for field in ("applicant_id", "risk_score", "risk_category", "default_probability", "created_at"):
            assert field in csv

    def test_multiple_records(self) -> None:
        records = [
            {
                "applicant_id": f"A{i}",
                "risk_score": 0.5,
                "risk_category": "low",
                "default_probability": 0.3,
                "created_at": "2026-01-01",
            }
            for i in range(5)
        ]
        csv = export_predictions_csv(records)
        lines = [ln for ln in csv.strip().split("\n") if ln]
        assert len(lines) == 6

    def test_missing_fields_empty_string(self) -> None:
        records = [{"applicant_id": "A1"}]
        csv = export_predictions_csv(records)
        assert "A1" in csv
