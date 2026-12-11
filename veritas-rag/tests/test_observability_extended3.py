"""Extended tests for veritas-rag observability tracing utilities."""

from __future__ import annotations

import pytest

from app.observability import (
    Trace,
    TraceRecorder,
    TraceStore,
    average_latency_ms,
    trace_error_rate,
)


# ---------------------------------------------------------------------------
# TraceRecorder
# ---------------------------------------------------------------------------

def test_trace_recorder_creates_trace():
    recorder = TraceRecorder("what is RAG?")
    trace = recorder.finish()
    assert trace.query == "what is RAG?"
    assert trace.request_id != ""


def test_trace_recorder_stage_timing():
    recorder = TraceRecorder("test query")
    recorder.start_stage("retrieval")
    recorder.end_stage("retrieval", num_chunks=5)
    trace = recorder.finish()
    assert "retrieval" in trace.stage_timings_ms
    assert trace.stage_timings_ms["retrieval"] >= 0.0


def test_trace_recorder_multiple_stages():
    recorder = TraceRecorder("multi-stage query")
    for stage in ("retrieval", "rerank", "generation"):
        recorder.start_stage(stage)
        recorder.end_stage(stage)
    trace = recorder.finish()
    stage_names = [s["stage"] for s in trace.stages]
    assert stage_names == ["retrieval", "rerank", "generation"]


def test_trace_recorder_finish_outcome():
    recorder = TraceRecorder("q")
    trace = recorder.finish(answered=True, error=False)
    assert trace.outcome["answered"] is True
    assert "total_ms" in trace.outcome


def test_trace_to_dict():
    recorder = TraceRecorder("dict test")
    recorder.start_stage("retrieval")
    recorder.end_stage("retrieval", hits=3)
    trace = recorder.finish(answered=True)
    d = trace.to_dict()
    assert "request_id" in d
    assert "stages" in d
    assert "outcome" in d


# ---------------------------------------------------------------------------
# TraceStore
# ---------------------------------------------------------------------------

def test_trace_store_add_and_get():
    store = TraceStore(max_size=10)
    recorder = TraceRecorder("store test")
    trace = recorder.finish()
    store.add(trace)
    retrieved = store.get(trace.request_id)
    assert retrieved is trace


def test_trace_store_get_missing():
    store = TraceStore()
    assert store.get("nonexistent-id") is None


def test_trace_store_len():
    store = TraceStore()
    for i in range(5):
        t = TraceRecorder(f"q{i}").finish()
        store.add(t)
    assert len(store) == 5


def test_trace_store_evicts_oldest():
    store = TraceStore(max_size=3)
    traces = [TraceRecorder(f"q{i}").finish() for i in range(5)]
    for t in traces:
        store.add(t)
    assert len(store) == 3
    # Oldest two evicted
    assert store.get(traces[0].request_id) is None
    assert store.get(traces[1].request_id) is None
    assert store.get(traces[4].request_id) is not None


def test_trace_store_recent():
    store = TraceStore()
    for i in range(5):
        store.add(TraceRecorder(f"q{i}").finish())
    recent = store.recent(limit=3)
    assert len(recent) == 3


# ---------------------------------------------------------------------------
# average_latency_ms
# ---------------------------------------------------------------------------

def test_average_latency_empty_store():
    store = TraceStore()
    assert average_latency_ms(store) == 0.0


def test_average_latency_total():
    store = TraceStore()
    r1 = TraceRecorder("q1")
    r1.finish(total_ms=100.0)
    r1.trace.outcome = {"total_ms": 100.0}
    r2 = TraceRecorder("q2")
    r2.trace.outcome = {"total_ms": 200.0}
    store.add(r1.trace)
    store.add(r2.trace)
    avg = average_latency_ms(store)
    assert avg == pytest.approx(150.0, rel=1e-3)


def test_average_latency_stage():
    store = TraceStore()
    recorder = TraceRecorder("stage latency test")
    recorder.start_stage("retrieval")
    recorder.end_stage("retrieval")
    store.add(recorder.finish())
    # Stage timing may be ~0 but should be a valid float
    result = average_latency_ms(store, stage="retrieval")
    assert isinstance(result, float)
    assert result >= 0.0


# ---------------------------------------------------------------------------
# trace_error_rate
# ---------------------------------------------------------------------------

def test_trace_error_rate_empty():
    assert trace_error_rate(TraceStore()) == 0.0


def test_trace_error_rate_no_errors():
    store = TraceStore()
    for _ in range(3):
        t = TraceRecorder("ok").finish(error=False)
        store.add(t)
    assert trace_error_rate(store) == 0.0


def test_trace_error_rate_all_errors():
    store = TraceStore()
    for _ in range(4):
        t = TraceRecorder("err").finish(error=True)
        store.add(t)
    assert trace_error_rate(store) == pytest.approx(1.0)


def test_trace_error_rate_partial():
    store = TraceStore()
    store.add(TraceRecorder("ok").finish(error=False))
    store.add(TraceRecorder("err").finish(error=True))
    store.add(TraceRecorder("ok2").finish(error=False))
    rate = trace_error_rate(store)
    assert rate == pytest.approx(1 / 3, rel=1e-3)
