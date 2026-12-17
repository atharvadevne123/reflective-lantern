"""Extended tests for logging_config module."""

from __future__ import annotations

import json
import logging

import pytest

from app.logging_config import (
    JsonFormatter,
    TraceIdFilter,
    add_trace_id_filter,
    clear_handlers,
    configure_logging,
    get_configured_log_level,
    has_console_handler,
    has_handler,
    is_debug_enabled,
    log_handler_count,
    log_level_int,
    log_level_name,
    suppress_noisy_loggers,
)


def test_json_formatter_basic() -> None:
    formatter = JsonFormatter()
    record = logging.LogRecord("test", logging.INFO, "", 0, "hello world", (), None)
    output = formatter.format(record)
    data = json.loads(output)
    assert data["level"] == "INFO"
    assert data["msg"] == "hello world"
    assert "ts" in data


def test_json_formatter_with_exception() -> None:
    formatter = JsonFormatter()
    try:
        raise ValueError("test error")
    except ValueError:
        import sys

        exc_info = sys.exc_info()
    record = logging.LogRecord("test", logging.ERROR, "", 0, "err", (), exc_info)
    output = formatter.format(record)
    data = json.loads(output)
    assert "exc" in data


def test_json_formatter_with_correlation_id() -> None:
    formatter = JsonFormatter()
    record = logging.LogRecord("test", logging.INFO, "", 0, "msg", (), None)
    record.correlation_id = "abc-123"  # type: ignore[attr-defined]
    output = formatter.format(record)
    data = json.loads(output)
    assert data["correlation_id"] == "abc-123"


def test_configure_logging_plain() -> None:
    configure_logging(level="WARNING", json_output=False)
    root = logging.getLogger()
    assert root.level == logging.WARNING


def test_configure_logging_json() -> None:
    configure_logging(level="DEBUG", json_output=True)
    root = logging.getLogger()
    assert root.level == logging.DEBUG
    handlers = root.handlers
    assert len(handlers) >= 1
    assert isinstance(handlers[0].formatter, JsonFormatter)


def test_trace_id_filter_inject() -> None:
    flt = TraceIdFilter(trace_id="trace-xyz")
    record = logging.LogRecord("test", logging.INFO, "", 0, "msg", (), None)
    assert flt.filter(record) is True
    assert record.trace_id == "trace-xyz"  # type: ignore[attr-defined]


def test_trace_id_filter_no_overwrite() -> None:
    flt = TraceIdFilter(trace_id="new-trace")
    record = logging.LogRecord("test", logging.INFO, "", 0, "msg", (), None)
    record.trace_id = "existing-trace"  # type: ignore[attr-defined]
    flt.filter(record)
    assert record.trace_id == "existing-trace"  # type: ignore[attr-defined]


def test_add_trace_id_filter_no_handlers() -> None:
    logger = logging.getLogger("test_trace_no_handlers")
    logger.handlers.clear()
    logger.filters.clear()
    add_trace_id_filter(logger, trace_id="req-001")
    assert len(logger.filters) == 1


def test_log_level_int_valid() -> None:
    assert log_level_int("DEBUG") == 10
    assert log_level_int("INFO") == 20
    assert log_level_int("WARNING") == 30
    assert log_level_int("ERROR") == 40


def test_log_level_int_invalid() -> None:
    with pytest.raises(ValueError):
        log_level_int("FOOBAR")


def test_get_configured_log_level() -> None:
    configure_logging(level="INFO")
    level = get_configured_log_level()
    assert isinstance(level, int)


def test_is_debug_enabled_false() -> None:
    configure_logging(level="INFO")
    assert is_debug_enabled() is False


def test_is_debug_enabled_true() -> None:
    configure_logging(level="DEBUG")
    assert is_debug_enabled() is True


def test_suppress_noisy_loggers() -> None:
    suppress_noisy_loggers("urllib3", "boto3", level="ERROR")
    assert logging.getLogger("urllib3").level == logging.ERROR
    assert logging.getLogger("boto3").level == logging.ERROR


def test_log_handler_count() -> None:
    configure_logging(level="INFO")
    count = log_handler_count("root")
    assert count >= 1


def test_has_console_handler() -> None:
    configure_logging(level="INFO")
    assert has_console_handler("root") is True


def test_log_level_name_known() -> None:
    assert log_level_name(10) == "DEBUG"
    assert log_level_name(20) == "INFO"
    assert log_level_name(30) == "WARNING"


def test_log_level_name_unknown() -> None:
    assert log_level_name(999) == "UNKNOWN"


def test_has_handler_true() -> None:
    configure_logging(level="INFO")
    assert has_handler("root") is True


def test_clear_handlers_root() -> None:
    configure_logging(level="INFO")
    removed = clear_handlers("root")
    assert removed >= 1
    assert not has_handler("root")
    configure_logging(level="INFO")
