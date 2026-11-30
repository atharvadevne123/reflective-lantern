"""Data export utilities for energy metrics.

Provides helpers to serialise time-series and tabular data to CSV, JSON
Lines (JSONL), and optionally Parquet, with consistent column naming and
chunked streaming for large datasets.
"""

from __future__ import annotations

import csv
import io
import json
import logging
from collections.abc import Iterable
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "records_to_csv",
    "records_to_jsonl",
    "flatten_record",
    "chunk_iterable",
    "ExportFormat",
    "export_records",
]


class ExportFormat(str):
    """Supported export format identifiers."""

    CSV = "csv"
    JSONL = "jsonl"
    JSON = "json"


def flatten_record(
    record: dict[str, Any],
    prefix: str = "",
    sep: str = ".",
) -> dict[str, Any]:
    """Recursively flatten a nested dict into dot-separated keys.

    Args:
        record: Potentially nested dictionary to flatten.
        prefix: Key prefix accumulated during recursion.
        sep: Separator character between nested key segments.

    Returns:
        A flat ``dict`` with no nested ``dict`` values.

    Example::

        >>> flatten_record({"a": {"b": 1}, "c": 2})
        {'a.b': 1, 'c': 2}
    """
    out: dict[str, Any] = {}
    for key, value in record.items():
        full_key = f"{prefix}{sep}{key}" if prefix else key
        if isinstance(value, dict):
            out.update(flatten_record(value, prefix=full_key, sep=sep))
        else:
            out[full_key] = value
    return out


def chunk_iterable(iterable: Iterable[Any], size: int) -> Iterable[list[Any]]:
    """Yield successive chunks of a fixed size from an iterable.

    Args:
        iterable: Any iterable to split into chunks.
        size: Maximum number of items per chunk.  Must be >= 1.

    Yields:
        Lists of up to *size* items.

    Raises:
        ValueError: If *size* is less than 1.
    """
    if size < 1:
        raise ValueError(f"chunk size must be >= 1, got {size}")
    chunk: list[Any] = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) >= size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def records_to_csv(
    records: Iterable[dict[str, Any]],
    fieldnames: list[str] | None = None,
    flatten: bool = True,
) -> str:
    """Serialise records to a CSV string.

    Args:
        records: Iterable of dicts representing rows.
        fieldnames: Explicit column order.  If ``None``, columns are inferred
            from the first record.
        flatten: Whether to flatten nested dicts before writing.

    Returns:
        A string containing the full CSV including a header row.

    Raises:
        ValueError: If *records* is empty and *fieldnames* is ``None``.
    """
    rows = [flatten_record(r) if flatten else r for r in records]
    if not rows:
        if fieldnames is None:
            raise ValueError("cannot infer fieldnames from an empty records list")
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        return buf.getvalue()

    if fieldnames is None:
        fieldnames = list(rows[0].keys())

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)

    logger.debug("Serialised %d records to CSV (%d columns)", len(rows), len(fieldnames))
    return buf.getvalue()


def records_to_jsonl(
    records: Iterable[dict[str, Any]],
    flatten: bool = False,
) -> str:
    """Serialise records to JSON Lines format.

    Each record is emitted as a single JSON object on its own line, making
    the output suitable for streaming ingestion and line-by-line processing.

    Args:
        records: Iterable of dicts to serialise.
        flatten: Whether to flatten nested dicts before serialising.

    Returns:
        A string where each line is a valid JSON object.
    """
    lines: list[str] = []
    for record in records:
        row = flatten_record(record) if flatten else record
        lines.append(json.dumps(row, default=str))
    result = "\n".join(lines)
    if result:
        result += "\n"
    logger.debug("Serialised %d records to JSONL", len(lines))
    return result


def export_records(
    records: Iterable[dict[str, Any]],
    fmt: str = ExportFormat.CSV,
    fieldnames: list[str] | None = None,
    flatten: bool = True,
) -> str:
    """Export records to the specified format.

    Args:
        records: Iterable of dicts representing data rows.
        fmt: One of ``'csv'``, ``'jsonl'``, or ``'json'``.
        fieldnames: Explicit column order (CSV only).
        flatten: Whether to flatten nested dicts.

    Returns:
        Serialised string in the requested format.

    Raises:
        ValueError: If *fmt* is not a supported format.
    """
    if fmt == ExportFormat.CSV:
        return records_to_csv(records, fieldnames=fieldnames, flatten=flatten)
    if fmt == ExportFormat.JSONL:
        return records_to_jsonl(records, flatten=flatten)
    if fmt == ExportFormat.JSON:
        rows = [flatten_record(r) if flatten else r for r in records]
        return json.dumps(rows, default=str)
    raise ValueError(f"unsupported export format: {fmt!r}. Choose csv, jsonl, or json.")
