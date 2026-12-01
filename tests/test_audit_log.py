"""Tests for app.audit_log."""

import json
import time

import pytest

from app.audit_log import AuditEntry, AuditLog


class TestAuditEntry:
    def test_frozen(self) -> None:
        entry = AuditEntry(actor="alice", action="read", resource="doc/1")
        with pytest.raises((TypeError, AttributeError)):
            entry.actor = "bob"  # type: ignore[misc]

    def test_default_outcome(self) -> None:
        entry = AuditEntry(actor="a", action="b", resource="c")
        assert entry.outcome == "success"


class TestAuditLog:
    def test_len(self) -> None:
        log = AuditLog()
        log.record("alice", "login", "/session")
        log.record("bob", "logout", "/session")
        assert len(log) == 2

    def test_search_by_actor(self) -> None:
        log = AuditLog()
        log.record("alice", "read", "doc/1")
        log.record("bob", "write", "doc/2")
        results = log.search(actor="alice")
        assert len(results) == 1
        assert results[0].actor == "alice"

    def test_search_by_outcome(self) -> None:
        log = AuditLog()
        log.record("alice", "delete", "doc/3", outcome="failure")
        log.record("alice", "read", "doc/4")
        failures = log.search(outcome="failure")
        assert len(failures) == 1

    def test_search_by_time_range(self) -> None:
        log = AuditLog()
        t0 = time.time()
        log.record("x", "a", "r")
        t1 = time.time()
        results = log.search(since=t0, until=t1)
        assert len(results) == 1

    def test_search_combined_filters(self) -> None:
        log = AuditLog()
        log.record("alice", "write", "doc/1")
        log.record("alice", "read", "doc/2")
        log.record("bob", "write", "doc/3")
        results = log.search(actor="alice", action="write")
        assert len(results) == 1
        assert results[0].resource == "doc/1"

    def test_export_jsonl(self) -> None:
        log = AuditLog()
        log.record("alice", "login", "/session", ip="127.0.0.1")
        jsonl = log.export_jsonl()
        parsed = json.loads(jsonl)
        assert parsed["actor"] == "alice"
        assert parsed["metadata"]["ip"] == "127.0.0.1"

    def test_empty_search_returns_all(self) -> None:
        log = AuditLog()
        log.record("a", "b", "c")
        log.record("d", "e", "f")
        assert len(log.search()) == 2

    def test_record_returns_entry(self) -> None:
        log = AuditLog()
        entry = log.record("alice", "login", "/session")
        assert isinstance(entry, AuditEntry)
        assert entry.actor == "alice"

    def test_metadata_stored_correctly(self) -> None:
        log = AuditLog()
        log.record("alice", "api_call", "/predict", model="xgb", latency_ms=42.5)
        results = log.search(actor="alice")
        assert results[0].metadata["model"] == "xgb"
        assert results[0].metadata["latency_ms"] == 42.5

    def test_search_by_resource(self) -> None:
        log = AuditLog()
        log.record("alice", "read", "doc/1")
        log.record("alice", "read", "doc/2")
        results = log.search(resource="doc/1")
        assert len(results) == 1

    def test_search_by_action(self) -> None:
        log = AuditLog()
        log.record("alice", "read", "doc/1")
        log.record("alice", "write", "doc/1")
        log.record("bob", "read", "doc/2")
        results = log.search(action="read")
        assert len(results) == 2

    def test_search_since_excludes_earlier(self) -> None:
        log = AuditLog()
        log.record("x", "a", "r")
        results = log.search(since=time.time())  # future bound
        assert len(results) == 0

    def test_export_jsonl_multiple_lines(self) -> None:
        log = AuditLog()
        log.record("alice", "login", "/session")
        log.record("bob", "logout", "/session")
        jsonl = log.export_jsonl()
        lines = jsonl.strip().split("\n")
        assert len(lines) == 2
        for line in lines:
            parsed = json.loads(line)
            assert "actor" in parsed
            assert "timestamp" in parsed

    def test_empty_log_len_is_zero(self) -> None:
        log = AuditLog()
        assert len(log) == 0

    def test_multiple_failures_searchable(self) -> None:
        log = AuditLog()
        for i in range(5):
            log.record("bot", "brute_force", f"login/{i}", outcome="failure")
        log.record("alice", "login", "session/1")
        results = log.search(outcome="failure")
        assert len(results) == 5

    @pytest.mark.parametrize("outcome", ["success", "failure", "error", "denied"])
    def test_arbitrary_outcome_values_stored(self, outcome: str) -> None:
        log = AuditLog()
        log.record("svc", "call", "endpoint", outcome=outcome)
        results = log.search(outcome=outcome)
        assert len(results) == 1
        assert results[0].outcome == outcome


@pytest.mark.parametrize("n", [1, 5, 10])
def test_audit_log_len_matches_records_added(n: int) -> None:
    """AuditLog length equals the number of records added."""
    log = AuditLog()
    for i in range(n):
        log.record("user", "action", f"resource/{i}")
    assert len(log) == n


@pytest.mark.parametrize("actor", ["alice", "bob", "service_account"])
def test_audit_log_search_by_actor(actor: str) -> None:
    """search() by actor returns only that actor's entries."""
    log = AuditLog()
    log.record(actor, "login", "/session")
    log.record("other", "logout", "/session")
    results = log.search(actor=actor)
    assert all(r.actor == actor for r in results)


class TestAuditLogExportJsonl:
    def test_each_line_is_valid_json(self) -> None:
        log = AuditLog()
        log.record("alice", "read", "file/1")
        log.record("bob", "write", "file/2")
        for line in log.export_jsonl().strip().split("\n"):
            parsed = json.loads(line)
            assert "action" in parsed

    def test_empty_export_is_empty_string_or_newline(self) -> None:
        log = AuditLog()
        export = log.export_jsonl().strip()
        assert export == ""


class TestAuditLogActions:
    def test_returns_sorted_distinct_actions(self) -> None:
        log = AuditLog()
        log.record(actor="alice", action="delete", resource="x")
        log.record(actor="bob", action="create", resource="y")
        log.record(actor="alice", action="delete", resource="z")
        assert log.actions() == ["create", "delete"]

    def test_empty_log_returns_empty(self) -> None:
        log = AuditLog()
        assert log.actions() == []

    def test_single_action(self) -> None:
        log = AuditLog()
        log.record(actor="alice", action="read", resource="doc")
        assert log.actions() == ["read"]


class TestAuditLogActors:
    def test_empty_log_returns_empty(self) -> None:
        log = AuditLog()
        assert log.actors() == []

    def test_returns_sorted_distinct_actors(self) -> None:
        log = AuditLog()
        log.record(actor="charlie", action="read", resource="x")
        log.record(actor="alice", action="write", resource="y")
        log.record(actor="charlie", action="delete", resource="z")
        assert log.actors() == ["alice", "charlie"]

    def test_single_actor(self) -> None:
        log = AuditLog()
        log.record(actor="bob", action="read", resource="doc")
        assert log.actors() == ["bob"]


class TestAuditLogCount:
    def test_count_all(self) -> None:
        log = AuditLog()
        log.record("alice", "read", "doc/1")
        log.record("bob", "write", "doc/2")
        assert log.count() == 2

    def test_count_by_actor(self) -> None:
        log = AuditLog()
        log.record("alice", "read", "doc/1")
        log.record("alice", "write", "doc/2")
        log.record("bob", "read", "doc/3")
        assert log.count(actor="alice") == 2
        assert log.count(actor="bob") == 1

    def test_count_by_action(self) -> None:
        log = AuditLog()
        log.record("alice", "read", "doc/1")
        log.record("bob", "read", "doc/2")
        log.record("alice", "write", "doc/3")
        assert log.count(action="read") == 2

    def test_count_combined(self) -> None:
        log = AuditLog()
        log.record("alice", "read", "doc/1")
        log.record("alice", "write", "doc/2")
        log.record("bob", "read", "doc/3")
        assert log.count(actor="alice", action="read") == 1

    def test_count_empty_log(self) -> None:
        log = AuditLog()
        assert log.count() == 0


class TestAuditLogClear:
    def test_clear_removes_all_entries(self) -> None:
        log = AuditLog()
        log.record("alice", "read", "doc/1")
        log.record("bob", "write", "doc/2")
        log.clear()
        assert len(log) == 0

    def test_clear_empty_log_does_not_raise(self) -> None:
        log = AuditLog()
        log.clear()  # should not raise

    def test_can_record_after_clear(self) -> None:
        log = AuditLog()
        log.record("alice", "read", "doc/1")
        log.clear()
        log.record("bob", "write", "doc/2")
        assert len(log) == 1
        assert log.actors() == ["bob"]


class TestAuditLogEdgeCases:
    @pytest.mark.parametrize("n_entries", [0, 1, 5, 10])
    def test_count_matches_len(self, n_entries: int) -> None:
        log = AuditLog()
        for i in range(n_entries):
            log.record(f"user{i}", "action", f"resource{i}")
        assert log.count() == n_entries
        assert len(log) == n_entries

    def test_actors_deduplicates(self) -> None:
        log = AuditLog()
        log.record("alice", "read", "doc/1")
        log.record("alice", "write", "doc/2")
        log.record("bob", "read", "doc/1")
        actors = log.actors()
        assert sorted(actors) == ["alice", "bob"]

    def test_actions_deduplicates(self) -> None:
        log = AuditLog()
        log.record("alice", "read", "doc/1")
        log.record("bob", "read", "doc/2")
        log.record("alice", "write", "doc/3")
        actions = log.actions()
        assert sorted(actions) == ["read", "write"]

    def test_search_by_actor(self) -> None:
        log = AuditLog()
        log.record("alice", "read", "doc/1")
        log.record("bob", "write", "doc/2")
        results = log.search(actor="alice")
        assert len(results) == 1
        assert results[0].actor == "alice"

    def test_search_by_action(self) -> None:
        log = AuditLog()
        log.record("alice", "read", "doc/1")
        log.record("bob", "write", "doc/2")
        log.record("carol", "read", "doc/3")
        results = log.search(action="read")
        assert len(results) == 2

    def test_export_jsonl_format(self) -> None:
        import json

        log = AuditLog()
        log.record("alice", "read", "doc/1")
        jsonl = log.export_jsonl()
        lines = [line for line in jsonl.strip().split("\n") if line]
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry["actor"] == "alice"
        assert entry["action"] == "read"


# ---------------------------------------------------------------------------
# Extra coverage
# ---------------------------------------------------------------------------


def test_audit_log_actors_sorted() -> None:
    log = AuditLog()
    log.record("zebra", "read", "doc/1")
    log.record("alpha", "read", "doc/2")
    actors = log.actors()
    assert actors == sorted(actors)


def test_audit_log_actions_sorted() -> None:
    log = AuditLog()
    log.record("alice", "read", "doc/1")
    log.record("alice", "write", "doc/2")
    actions = log.actions()
    assert actions == sorted(actions)


def test_audit_log_clear_resets_count() -> None:
    log = AuditLog()
    log.record("alice", "read", "doc/1")
    log.clear()
    assert log.count() == 0


def test_audit_log_search_by_resource() -> None:
    log = AuditLog()
    log.record("alice", "read", "doc/1")
    log.record("bob", "write", "doc/2")
    results = log.search(resource="doc/1")
    assert len(results) == 1
    assert results[0].actor == "alice"


def test_audit_log_count_matches_records() -> None:
    log = AuditLog()
    for i in range(5):
        log.record("user", "action", f"resource/{i}")
    assert log.count() == 5
