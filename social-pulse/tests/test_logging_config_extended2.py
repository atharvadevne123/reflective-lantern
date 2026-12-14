"""Extended tests for logging_config helpers."""

from __future__ import annotations

import logging

import pytest

from app.logging_config import configure_logging, get_logger, is_valid_level, log_dict


def test_is_valid_level_debug() -> None:
    assert is_valid_level("DEBUG") is True


def test_is_valid_level_info() -> None:
    assert is_valid_level("info") is True


def test_is_valid_level_warning() -> None:
    assert is_valid_level("WARNING") is True


def test_is_valid_level_error() -> None:
    assert is_valid_level("ERROR") is True


def test_is_valid_level_critical() -> None:
    assert is_valid_level("CRITICAL") is True


def test_is_valid_level_invalid() -> None:
    assert is_valid_level("TRACE") is False


def test_is_valid_level_empty() -> None:
    assert is_valid_level("") is False


def test_get_logger_returns_logger() -> None:
    logger = get_logger("test.module")
    assert isinstance(logger, logging.Logger)
    assert logger.name == "test.module"


def test_configure_logging_debug_level() -> None:
    configure_logging("DEBUG")
    root = logging.getLogger()
    assert root.level == logging.DEBUG


def test_configure_logging_info_level() -> None:
    configure_logging("INFO")
    root = logging.getLogger()
    assert root.level == logging.INFO


def test_log_dict_emits_message(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("test_log_dict")
    with caplog.at_level(logging.INFO, logger="test_log_dict"):
        log_dict(logger, logging.INFO, "event", {"key": "value", "count": 3})
    assert "event" in caplog.text
    assert "key" in caplog.text
