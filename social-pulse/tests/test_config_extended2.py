"""Extended tests for config helpers including settings_summary."""

from __future__ import annotations

import pytest

from app.config import (
    get_settings,
    is_valid_model_version,
    reset_settings,
    settings_summary,
)


@pytest.fixture(autouse=True)
def _reset() -> None:
    reset_settings()
    yield
    reset_settings()


def test_get_settings_returns_singleton() -> None:
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2


def test_reset_settings_clears_singleton() -> None:
    s1 = get_settings()
    reset_settings()
    s2 = get_settings()
    assert s1 is not s2


def test_default_model_version() -> None:
    s = get_settings()
    assert s.model_version == "1.0.0"


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_VERSION", "9.9.9")
    reset_settings()
    s = get_settings()
    assert s.model_version == "9.9.9"


def test_rate_limit_default() -> None:
    s = get_settings()
    assert s.rate_limit == 60


def test_drift_threshold_default() -> None:
    s = get_settings()
    assert s.drift_threshold == pytest.approx(0.05)


def test_settings_summary_has_required_keys() -> None:
    summary = settings_summary()
    for key in (
        "model_version",
        "log_level",
        "rate_limit",
        "rate_window",
        "drift_threshold",
        "min_retrain_samples",
    ):
        assert key in summary


def test_settings_summary_values_match_settings() -> None:
    s = get_settings()
    summary = settings_summary()
    assert summary["model_version"] == s.model_version
    assert summary["rate_limit"] == s.rate_limit


def test_is_valid_model_version_valid() -> None:
    assert is_valid_model_version("1.0.0") is True
    assert is_valid_model_version("12.3.456") is True


def test_is_valid_model_version_invalid() -> None:
    assert is_valid_model_version("1.0") is False
    assert is_valid_model_version("v1.0.0") is False
    assert is_valid_model_version("") is False
