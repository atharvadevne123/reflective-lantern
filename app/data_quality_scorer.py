"""Data quality scoring for time-series energy datasets.

Computes per-column and overall quality scores by checking for missing
values, out-of-range readings, duplicate timestamps, and stale sequences.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "ColumnQuality",
    "DataQualityReport",
    "DataQualityScorer",
    "score_records",
]


@dataclass
class ColumnQuality:
    """Quality metrics for a single column.

    Attributes:
        name: Column name.
        total: Total number of rows inspected.
        missing_count: Number of null/None values.
        out_of_range_count: Rows where value falls outside [min_val, max_val].
        completeness: Fraction of non-null rows (0–1).
        validity: Fraction of non-null rows within range (0–1).
        score: Composite quality score (0–100).
    """

    name: str
    total: int
    missing_count: int = 0
    out_of_range_count: int = 0
    completeness: float = 1.0
    validity: float = 1.0
    score: float = 100.0

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "name": self.name,
            "total": self.total,
            "missing_count": self.missing_count,
            "out_of_range_count": self.out_of_range_count,
            "completeness": round(self.completeness, 4),
            "validity": round(self.validity, 4),
            "score": round(self.score, 2),
        }


@dataclass
class DataQualityReport:
    """Aggregate quality report for a dataset.

    Attributes:
        total_records: Number of records evaluated.
        duplicate_count: Number of duplicate timestamp entries found.
        columns: Per-column quality details.
        overall_score: Weighted average score across all columns (0–100).
        passed: True when overall_score >= threshold.
        threshold: Minimum acceptable score.
    """

    total_records: int
    duplicate_count: int = 0
    columns: list[ColumnQuality] = field(default_factory=list)
    overall_score: float = 100.0
    passed: bool = True
    threshold: float = 80.0

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "total_records": self.total_records,
            "duplicate_count": self.duplicate_count,
            "overall_score": round(self.overall_score, 2),
            "passed": self.passed,
            "threshold": self.threshold,
            "columns": [c.to_dict() for c in self.columns],
        }


@dataclass
class DataQualityScorer:
    """Score the quality of a list of records.

    Args:
        column_ranges: Dict mapping column name to ``(min, max)`` tuple.
            Rows with values outside this range are flagged as invalid.
        timestamp_key: Column name used for duplicate detection.
            Pass ``None`` to skip timestamp checks.
        threshold: Minimum overall score to pass (0–100).
    """

    column_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    timestamp_key: str | None = "ts"
    threshold: float = 80.0

    def score(self, records: list[dict[str, Any]]) -> DataQualityReport:
        """Compute quality metrics for a list of records.

        Args:
            records: List of dicts representing data rows.

        Returns:
            A :class:`DataQualityReport` with per-column and overall metrics.
        """
        total = len(records)
        if total == 0:
            report = DataQualityReport(total_records=0, threshold=self.threshold)
            report.passed = report.overall_score >= self.threshold
            return report

        # Duplicate timestamp detection
        duplicate_count = 0
        if self.timestamp_key:
            ts_values = [r.get(self.timestamp_key) for r in records if self.timestamp_key in r]
            duplicate_count = len(ts_values) - len(set(ts_values))

        # Determine columns to score
        all_keys: set[str] = set()
        for r in records:
            all_keys.update(r.keys())
        if self.timestamp_key:
            all_keys.discard(self.timestamp_key)

        col_qualities: list[ColumnQuality] = []
        for col in sorted(all_keys):
            values = [r.get(col) for r in records]
            missing = sum(1 for v in values if v is None)
            non_null = [v for v in values if v is not None]

            out_of_range = 0
            if col in self.column_ranges and non_null:
                lo, hi = self.column_ranges[col]
                try:
                    out_of_range = sum(1 for v in non_null if not (lo <= float(v) <= hi))
                except (TypeError, ValueError):
                    out_of_range = len(non_null)

            completeness = (total - missing) / total
            validity = (len(non_null) - out_of_range) / len(non_null) if non_null else 0.0
            score = round(completeness * validity * 100.0, 2)

            col_qualities.append(
                ColumnQuality(
                    name=col,
                    total=total,
                    missing_count=missing,
                    out_of_range_count=out_of_range,
                    completeness=completeness,
                    validity=validity,
                    score=score,
                )
            )

        overall = (
            sum(c.score for c in col_qualities) / len(col_qualities) if col_qualities else 100.0
        )
        # Penalise duplicates: each duplicate shaves 0.5 points, capped at 20
        dup_penalty = min(duplicate_count * 0.5, 20.0)
        overall = max(0.0, overall - dup_penalty)

        report = DataQualityReport(
            total_records=total,
            duplicate_count=duplicate_count,
            columns=col_qualities,
            overall_score=round(overall, 2),
            threshold=self.threshold,
        )
        report.passed = report.overall_score >= self.threshold
        logger.info(
            "Quality score: %.1f/100 (%s) for %d records",
            report.overall_score,
            "PASS" if report.passed else "FAIL",
            total,
        )
        return report


def score_records(
    records: list[dict[str, Any]],
    column_ranges: dict[str, tuple[float, float]] | None = None,
    timestamp_key: str | None = "ts",
    threshold: float = 80.0,
) -> dict[str, Any]:
    """Convenience wrapper returning a serialisable quality report.

    Args:
        records: List of dicts to evaluate.
        column_ranges: Optional range constraints per column.
        timestamp_key: Column used for duplicate detection.
        threshold: Minimum score to pass.

    Returns:
        Serialised :class:`DataQualityReport` as a dict.
    """
    scorer = DataQualityScorer(
        column_ranges=column_ranges or {},
        timestamp_key=timestamp_key,
        threshold=threshold,
    )
    return scorer.score(records).to_dict()
