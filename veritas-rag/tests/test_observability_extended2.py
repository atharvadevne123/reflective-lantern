"""Extended observability and tracing tests for Veritas-RAG — batch 2."""

from __future__ import annotations

import pytest

from app.observability import (
    Trace,
    TraceRecorder,
    TraceStore,
    average_latency_ms,
    trace_error_rate,
)


def test_trace_recorder_creates_unique_request_ids():
    r1 = TraceRecorder("query A")
    r2 = TraceRecorder("query B")
    assert r1.trace.request_id != r2.trace.request_id


def test_trace_recorder_stores_query():
    recorder = TraceRecorder("what is the capital of France?")
    assert recorder.trace.query == "what is the capital of France?"


def test_trace_recorder_start_and_end_stage_records_stage():
    recorder = TraceRecorder("test query")
    recorder.start_stage("retrieval")
    recorder.end_stage("retrieval", results=5)
    assert any(s["stage"] == "retrieval" for s in recorder.trace.stages)


def test_trace_recorder_end_stage_records_timing():
    recorder = TraceRecorder("test query")
    recorder.start_stage("embed")
    recorder.end_stage("embed")
    assert "embed" in recorder.trace.stage_timings_ms
    assert recorder.trace.stage_timings_ms["embed"] >= 0.0


def test_trace_recorder_finish_stores_outcome():
    recorder = TraceRecorder("test query")
    trace = recorder.finish(answer="Paris", confidence=0.9)
    assert trace.outcome["answer"] == "Paris"
    assert trace.outcome["confidence"] == pytest.approx(0.9, abs=1e-6)


def test_trace_recorder_finish_includes_total_ms():
    recorder = TraceRecorder("test query")
    trace = recorder.finish()
    assert "total_ms" in trace.outcome
    assert trace.outcome["total_ms"] >= 0.0


def test_trace_to_dict_has_expected_keys():
    recorder = TraceRecorder("query")
    recorder.start_stage("s1")
    recorder.end_stage("s1", items=3)
    trace = recorder.finish(answer="done")
    d = trace.to_dict()
    for key in ["request_id", "query", "stages", "stage_timings_ms", "outcome"]:
        assert key in d


def test_trace_store_add_and_retrieve():
    store = TraceStore(max_size=100)
    recorder = TraceRecorder("find info")
    trace = recorder.finish()
    store.add(trace)
    retrieved = store.get(trace.request_id)
    assert retrieved is trace


def test_trace_store_len_matches_added():
    store = TraceStore(max_size=100)
    for i in range(5):
        r = TraceRecorder(f"query {i}")
        store.add(r.finish())
    assert len(store) == 5


def test_trace_store_evicts_oldest_at_max_size():
    store = TraceStore(max_size=3)
    ids = []
    for i in range(5):
        r = TraceRecorder(f"q{i}")
        t = r.finish()
        store.add(t)
        ids.append(t.request_id)
    assert store.get(ids[0]) is None
    assert store.get(ids[4]) is not None


def test_trace_store_recent_returns_limited():
    store = TraceStore(max_size=100)
    for i in range(20):
        r = TraceRecorder(f"q{i}")
        store.add(r.finish())
    assert len(store.recent(limit=5)) == 5


def test_average_latency_ms_empty_store_returns_zero():
    store = TraceStore()
    assert average_latency_ms(store) == 0.0


def test_trace_error_rate_no_errors():
    store = TraceStore()
    r = TraceRecorder("ok query")
    store.add(r.finish(error=None))
    assert trace_error_rate(store) == pytest.approx(0.0, abs=1e-4)


def test_trace_error_rate_all_errors():
    store = TraceStore()
    for i in range(4):
        r = TraceRecorder(f"failing query {i}")
        store.add(r.finish(error="timeout"))
    assert trace_error_rate(store) == pytest.approx(1.0, abs=1e-4)


def test_trace_error_rate_mixed():
    store = TraceStore()
    for i in range(3):
        r = TraceRecorder(f"ok {i}")
        store.add(r.finish())
    for i in range(1):
        r = TraceRecorder(f"bad {i}")
        store.add(r.finish(error="fail"))
    rate = trace_error_rate(store)
    assert 0.0 < rate < 1.0
