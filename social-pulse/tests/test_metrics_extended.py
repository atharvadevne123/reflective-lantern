"""Extended tests for social-pulse PredictionMetrics dataclass."""

from __future__ import annotations

import pytest

from app.metrics import PredictionMetrics


def _make_metrics(**kwargs) -> PredictionMetrics:
    defaults = dict(
        total_predictions=100,
        viral_count=20,
        viral_rate=0.2,
        avg_confidence=0.75,
        avg_latency_ms=50.0,
        model_version="1.0.0",
        drifted_features=[],
    )
    defaults.update(kwargs)
    return PredictionMetrics(**defaults)


class TestPredictionMetricsToDict:
    def test_has_expected_keys(self):
        m = _make_metrics()
        d = m.to_dict()
        expected = {
            "total_predictions",
            "viral_count",
            "viral_rate",
            "avg_confidence",
            "avg_latency_ms",
            "model_version",
            "drifted_features",
        }
        assert set(d.keys()) == expected

    def test_total_predictions_stored(self):
        m = _make_metrics(total_predictions=500)
        assert m.to_dict()["total_predictions"] == 500

    def test_viral_count_stored(self):
        m = _make_metrics(viral_count=42)
        assert m.to_dict()["viral_count"] == 42

    def test_viral_rate_rounded(self):
        m = _make_metrics(viral_rate=0.123456)
        assert m.to_dict()["viral_rate"] == pytest.approx(0.1235, abs=1e-4)

    def test_avg_confidence_rounded(self):
        m = _make_metrics(avg_confidence=0.987654)
        assert m.to_dict()["avg_confidence"] == pytest.approx(0.9877, abs=1e-4)

    def test_avg_latency_ms_rounded(self):
        m = _make_metrics(avg_latency_ms=123.456789)
        assert m.to_dict()["avg_latency_ms"] == pytest.approx(123.46, abs=0.01)

    def test_model_version_stored(self):
        m = _make_metrics(model_version="2.3.0")
        assert m.to_dict()["model_version"] == "2.3.0"

    def test_empty_drifted_features(self):
        m = _make_metrics(drifted_features=[])
        assert m.to_dict()["drifted_features"] == []

    def test_drifted_features_stored(self):
        m = _make_metrics(drifted_features=["feature_a", "feature_b"])
        assert m.to_dict()["drifted_features"] == ["feature_a", "feature_b"]

    def test_viral_rate_zero(self):
        m = _make_metrics(viral_rate=0.0)
        assert m.to_dict()["viral_rate"] == pytest.approx(0.0)

    def test_viral_rate_one(self):
        m = _make_metrics(viral_rate=1.0)
        assert m.to_dict()["viral_rate"] == pytest.approx(1.0)


class TestPredictionMetricsAttributes:
    def test_all_attributes_accessible(self):
        m = _make_metrics()
        assert m.total_predictions == 100
        assert m.viral_count == 20
        assert m.viral_rate == pytest.approx(0.2)
        assert m.avg_confidence == pytest.approx(0.75)
        assert m.avg_latency_ms == pytest.approx(50.0)
        assert m.model_version == "1.0.0"
        assert m.drifted_features == []

    def test_to_dict_viral_rate_matches_attribute(self):
        m = _make_metrics(viral_rate=0.35)
        assert m.to_dict()["viral_rate"] == pytest.approx(0.35)

    @pytest.mark.parametrize("total", [0, 1, 100, 10000])
    def test_various_totals(self, total):
        m = _make_metrics(total_predictions=total)
        assert m.to_dict()["total_predictions"] == total

    @pytest.mark.parametrize("confidence", [0.0, 0.5, 0.75, 1.0])
    def test_various_confidence_values(self, confidence):
        m = _make_metrics(avg_confidence=confidence)
        assert m.to_dict()["avg_confidence"] == pytest.approx(confidence, abs=0.001)
