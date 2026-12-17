"""Extended tests for app.audit_log – edge cases and export behaviour."""

from __future__ import annotations

import json
import time

import pytest

from app.audit_log import AuditEntry, AuditLog


class TestAuditEntryMetadata:
    def test_metadata_stored(self) -> None:
        entry = AuditEntry(actor="a", action="b", resource="c", metadata={"ip": "1.2.3.4"})
        assert entry.metadata["ip"] == "1.2.3.4"

    def test_timestamp_recent(self) -> None:
        before = time.time()
        entry = AuditEntry(actor="a", action="b", resource="c")
        after = time.time()
        assert before <= entry.timestamp <= after

    def test_custom_outcome(self) -> None:
        entry = AuditEntry(actor="a", action="b", resource="c", outcome="failure")
        assert entry.outcome == "failure"


class TestAuditLogSearch:
    def test_search_by_outcome(self) -> None:
        log = AuditLog()
        log.record("alice", "login", "/", outcome="success")
        log.record("bob", "login", "/", outcome="failure")
        results = log.search(outcome="failure")
        assert len(results) == 1
        assert results[0].actor == "bob"

    def test_search_by_resource(self) -> None:
        log = AuditLog()
        log.record("u1", "read", "doc/1")
        log.record("u2", "read", "doc/2")
        results = log.search(resource="doc/1")
        assert all(e.resource == "doc/1" for e in results)

    def test_search_no_match_returns_empty(self) -> None:
        log = AuditLog()
        log.record("alice", "login", "/")
        assert log.search(actor="nobody") == []

    def test_search_since_filter(self) -> None:
        log = AuditLog()
        t0 = time.time()
        log.record("a", "act", "res")
        results = log.search(since=t0 + 60.0)
        assert results == []

    @pytest.mark.parametrize("n", [0, 1, 5, 20])
    def test_len_matches_records(self, n: int) -> None:
        log = AuditLog()
        for i in range(n):
            log.record(f"u{i}", "action", f"res/{i}")
        assert len(log) == n


class TestAuditLogExport:
    def test_export_jsonl_valid(self) -> None:
        log = AuditLog()
        log.record("alice", "delete", "user/42")
        jsonl = log.export_jsonl()
        rows = [json.loads(line) for line in jsonl.strip().splitlines()]
        assert rows[0]["actor"] == "alice"
        assert rows[0]["action"] == "delete"

    def test_export_empty_log(self) -> None:
        log = AuditLog()
        assert log.export_jsonl() == ""
