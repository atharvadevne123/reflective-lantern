"""Extended tests for threat-lens app/features.py (batch 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.features import (
    FEATURE_NAMES,
    FLAG_MAP,
    PROTOCOL_MAP,
    NetworkFeatureEngineer,
)


def _flow(**overrides) -> dict:
    base = {
        "duration": 1.0,
        "src_bytes": 1000.0,
        "dst_bytes": 500.0,
        "land": 0,
        "wrong_fragment": 0,
        "urgent": 0,
        "hot": 0,
        "num_failed_logins": 0,
        "logged_in": 1,
        "num_compromised": 0,
        "count": 10,
        "srv_count": 8,
        "serror_rate": 0.0,
        "rerror_rate": 0.0,
        "same_srv_rate": 0.8,
        "diff_srv_rate": 0.2,
        "dst_host_count": 50,
        "dst_host_srv_count": 40,
        "dst_host_same_srv_rate": 0.8,
        "dst_host_diff_srv_rate": 0.2,
        "protocol": "tcp",
        "flag": "SF",
        "service": "http",
    }
    base.update(overrides)
    return base


class TestNetworkFeatureEngineerExtended:
    def test_single_flow_gives_one_row(self) -> None:
        eng = NetworkFeatureEngineer()
        result = eng.transform([_flow()])
        assert result.shape[0] == 1

    def test_output_has_correct_num_features(self) -> None:
        eng = NetworkFeatureEngineer()
        result = eng.transform([_flow()])
        assert result.shape[1] == len(FEATURE_NAMES)

    def test_multiple_flows_multiple_rows(self) -> None:
        eng = NetworkFeatureEngineer()
        flows = [_flow() for _ in range(5)]
        result = eng.transform(flows)
        assert result.shape[0] == 5

    def test_empty_input_gives_zero_rows(self) -> None:
        eng = NetworkFeatureEngineer()
        result = eng.transform([])
        assert result.shape[0] == 0
        assert result.shape[1] == len(FEATURE_NAMES)

    def test_output_dtype_float32(self) -> None:
        eng = NetworkFeatureEngineer()
        result = eng.transform([_flow()])
        assert result.dtype == np.float32

    def test_dataframe_input_accepted(self) -> None:
        eng = NetworkFeatureEngineer()
        df = pd.DataFrame([_flow()])
        result = eng.transform(df)
        assert result.shape[0] == 1

    def test_fit_returns_self(self) -> None:
        eng = NetworkFeatureEngineer()
        assert eng.fit([_flow()]) is eng

    def test_unknown_protocol_handled(self) -> None:
        eng = NetworkFeatureEngineer()
        result = eng.transform([_flow(protocol="unknown_xyz")])
        assert result.shape == (1, len(FEATURE_NAMES))

    def test_known_protocol_tcp_encoded(self) -> None:
        eng = NetworkFeatureEngineer()
        result = eng.transform([_flow(protocol="tcp")])
        proto_idx = FEATURE_NAMES.index("protocol_encoded")
        assert result[0, proto_idx] == pytest.approx(float(PROTOCOL_MAP["tcp"]))

    def test_high_risk_service_higher_score(self) -> None:
        eng = NetworkFeatureEngineer()
        low_risk = eng.transform([_flow(service="http")])[0]
        high_risk = eng.transform([_flow(service="telnet")])[0]
        risk_idx = FEATURE_NAMES.index("service_risk_score")
        assert high_risk[risk_idx] >= low_risk[risk_idx]

    def test_no_nan_in_output(self) -> None:
        eng = NetworkFeatureEngineer()
        result = eng.transform([_flow()])
        assert not np.any(np.isnan(result))


class TestFeatureConstantsExtended:
    def test_feature_names_non_empty(self) -> None:
        assert len(FEATURE_NAMES) > 0

    def test_feature_names_all_strings(self) -> None:
        for name in FEATURE_NAMES:
            assert isinstance(name, str)

    def test_no_duplicate_feature_names(self) -> None:
        assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))

    def test_protocol_map_contains_tcp(self) -> None:
        assert "tcp" in PROTOCOL_MAP

    def test_protocol_map_values_are_ints(self) -> None:
        for v in PROTOCOL_MAP.values():
            assert isinstance(v, int)

    def test_flag_map_contains_sf(self) -> None:
        assert "SF" in FLAG_MAP

    def test_flag_map_values_are_ints(self) -> None:
        for v in FLAG_MAP.values():
            assert isinstance(v, int)
