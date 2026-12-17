"""Extended tests for meter_validation module."""

from __future__ import annotations

from app.meter_validation import (
    ValidationIssue,
    ValidationReport,
    ValidationStatus,
    check_negatives,
    check_upper_bound,
    check_zeros,
)


def test_check_negatives_no_issues() -> None:
    assert check_negatives([0.0, 1.0, 2.0]) == []


def test_check_negatives_flags_negatives() -> None:
    issues = check_negatives([1.0, -0.5, 2.0])
    assert len(issues) == 1
    assert issues[0].index == 1
    assert issues[0].kind == "negative_reading"


def test_check_negatives_multiple() -> None:
    issues = check_negatives([-1.0, 0.0, -2.0])
    assert len(issues) == 2


def test_check_upper_bound_no_issues() -> None:
    assert check_upper_bound([10.0, 20.0, 30.0]) == []


def test_check_upper_bound_flags_exceedance() -> None:
    issues = check_upper_bound([10.0, 600.0, 30.0])
    assert len(issues) == 1
    assert issues[0].index == 1
    assert issues[0].kind == "exceeds_upper_bound"


def test_check_upper_bound_custom_limit() -> None:
    issues = check_upper_bound([50.0, 100.0, 200.0], upper=100.0)
    assert len(issues) == 1
    assert issues[0].value == 200.0


def test_check_zeros_no_issue() -> None:
    readings = [0.0, 0.0, 1.0, 2.0]
    issues = check_zeros(readings, max_consecutive_zeros=4)
    assert issues == []


def test_check_zeros_flags_long_run() -> None:
    readings = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    issues = check_zeros(readings, max_consecutive_zeros=4)
    assert len(issues) > 0


def test_validation_issue_attributes() -> None:
    issue = ValidationIssue(index=5, kind="negative_reading", description="neg", value=-1.0)
    assert issue.index == 5
    assert issue.value == -1.0


def test_validation_report_valid() -> None:
    report = ValidationReport(
        status=ValidationStatus.VALID,
        total_readings=10,
        issues=[],
    )
    assert report.status == ValidationStatus.VALID
    assert report.gap_count == 0
    assert report.outlier_count == 0


def test_validation_report_with_issues() -> None:
    issue = ValidationIssue(0, "negative_reading", "neg", -1.0)
    report = ValidationReport(
        status=ValidationStatus.WARNINGS,
        total_readings=5,
        issues=[issue],
        gap_count=1,
        outlier_count=0,
    )
    assert report.status == ValidationStatus.WARNINGS
    assert len(report.issues) == 1
    assert report.gap_count == 1


def test_validation_status_values() -> None:
    assert ValidationStatus.VALID == "valid"
    assert ValidationStatus.WARNINGS == "warnings"
    assert ValidationStatus.INVALID == "invalid"
