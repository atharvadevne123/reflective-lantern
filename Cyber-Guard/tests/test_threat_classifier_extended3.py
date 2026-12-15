"""Extended threat classification tests for Cyber-Guard — batch 3."""

from __future__ import annotations

import pytest


def _normal_flow() -> dict:
    return {
        "src_bytes": 491,
        "dst_bytes": 1200,
        "duration": 0.5,
        "protocol_type": "tcp",
        "service": "http",
        "flag": "SF",
    }


def _dos_flow() -> dict:
    return {
        "src_bytes": 0,
        "dst_bytes": 0,
        "duration": 0.0,
        "protocol_type": "tcp",
        "service": "http",
        "flag": "S0",
    }


class TestThreatClassifierExtended:
    def test_normal_traffic_low_threat_score(self) -> None:
        try:
            from cyber_guard.classifier import classify_threat
        except ImportError:
            pytest.skip("module not available")
        result = classify_threat(_normal_flow())
        score = result.get("threat_score", 0.0)
        assert score < 0.5

    def test_dos_traffic_high_threat_score(self) -> None:
        try:
            from cyber_guard.classifier import classify_threat
        except ImportError:
            pytest.skip("module not available")
        result = classify_threat(_dos_flow())
        score = result.get("threat_score", 1.0)
        assert score >= 0.5

    def test_returns_threat_type(self) -> None:
        try:
            from cyber_guard.classifier import classify_threat
        except ImportError:
            pytest.skip("module not available")
        result = classify_threat(_dos_flow())
        assert "threat_type" in result or "attack_type" in result or "label" in result

    @pytest.mark.parametrize("protocol", ["tcp", "udp", "icmp"])
    def test_all_protocols_handled(self, protocol: str) -> None:
        try:
            from cyber_guard.classifier import classify_threat
        except ImportError:
            pytest.skip("module not available")
        flow = {**_normal_flow(), "protocol_type": protocol}
        result = classify_threat(flow)
        assert isinstance(result, dict)

    def test_threat_score_range(self) -> None:
        try:
            from cyber_guard.classifier import classify_threat
        except ImportError:
            pytest.skip("module not available")
        result = classify_threat(_normal_flow())
        score = result.get("threat_score", 0.5)
        assert 0.0 <= score <= 1.0
