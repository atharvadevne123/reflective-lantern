"""Extended tests for veritas-rag observability module."""

from __future__ import annotations

import pytest

from app.observability import (
    Trace,
    TraceRecorder,
    TraceStore,
    average_latency_ms,
    trace_error_rate,
)


class TestTrace:
    def test_to_dict_has_expected_keys(self):
        t = Trace(request_id="abc", query="q", started_at=0.0)
        d = t.to_dict()
        assert set(d.keys()) == {"request_id", "query", "stages", "stage_timings_ms", "outcome"}

    def test_to_dict_empty_defaults(self):
        t = Trace(request_id="abc", query="q", started_at=0.0)
        d = t.to_dict()
        assert d["stages"] == []
        assert d["stage_timings_ms"] == {}
        assert d["outcome"] == {}


class TestTraceRecorder:
    def test_creates_trace_with_uuid(self):
        rec = TraceRecorder("test query")
        assert len(rec.trace.request_id) > 0

    def test_query_stored(self):
        rec = TraceRecorder("my query")
        assert rec.trace.query == "my query"

    def test_end_stage_records_stage(self):
        rec = TraceRecorder("q")
        rec.start_stage("retrieval")
        rec.end_stage("retrieval", hits=5)
        assert rec.trace.stages[0]["stage"] == "retrieval"
        assert rec.trace.stages[0]["hits"] == 5

    def test_stage_timing_recorded(self):
        rec = TraceRecorder("q")
        rec.start_stage("retrieval")
        rec.end_stage("retrieval")
        assert "retrieval" in rec.trace.stage_timings_ms

    def test_finish_returns_trace(self):
        rec = TraceRecorder("q")
        trace = rec.finish(answer="result")
        assert isinstance(trace, Trace)

    def test_finish_records_outcome(self):
        rec = TraceRecorder("q")
        trace = rec.finish(answer="result")
        assert trace.outcome["answer"] == "result"

    def test_finish_has_total_ms(self):
        rec = TraceRecorder("q")
        trace = rec.finish()
        assert "total_ms" in trace.outcome
        assert trace.outcome["total_ms"] >= 0.0

    def test_multiple_stages(self):
        rec = TraceRecorder("q")
        rec.start_stage("stage_a")
        rec.end_stage("stage_a")
        rec.start_stage("stage_b")
        rec.end_stage("stage_b")
        assert len(rec.trace.stages) == 2


class TestTraceStore:
    def test_add_and_get(self):
        store = TraceStore()
        rec = TraceRecorder("q")
        trace = rec.finish()
        store.add(trace)
        assert store.get(trace.request_id) is trace

    def test_get_missing_returns_none(self):
        store = TraceStore()
        assert store.get("nonexistent") is None

    def test_len_increases(self):
        store = TraceStore()
        for i in range(3):
            rec = TraceRecorder(f"q{i}")
            store.add(rec.finish())
        assert len(store) == 3

    def test_max_size_evicts_oldest(self):
        store = TraceStore(max_size=2)
        traces = []
        for i in range(3):
            rec = TraceRecorder(f"q{i}")
            t = rec.finish()
            traces.append(t)
            store.add(t)
        assert len(store) == 2
        assert store.get(traces[0].request_id) is None

    def test_recent_returns_up_to_limit(self):
        store = TraceStore()
        for i in range(5):
            store.add(TraceRecorder(f"q{i}").finish())
        assert len(store.recent(limit=3)) == 3

    def test_recent_all_when_fewer_than_limit(self):
        store = TraceStore()
        store.add(TraceRecorder("q").finish())
        assert len(store.recent(limit=10)) == 1


class TestAverageLatencyMs:
    def test_empty_store_returns_zero(self):
        store = TraceStore()
        assert average_latency_ms(store) == 0.0

    def test_returns_float(self):
        store = TraceStore()
        store.add(TraceRecorder("q").finish())
        result = average_latency_ms(store)
        assert isinstance(result, float)

    def test_total_ms_nonnegative(self):
        store = TraceStore()
        for _ in range(3):
            store.add(TraceRecorder("q").finish())
        assert average_latency_ms(store) >= 0.0


class TestTraceErrorRate:
    def test_empty_store_returns_zero(self):
        store = TraceStore()
        assert trace_error_rate(store) == 0.0

    def test_no_errors_returns_zero(self):
        store = TraceStore()
        store.add(TraceRecorder("q").finish(answer="ok"))
        assert trace_error_rate(store) == pytest.approx(0.0)

    def test_all_errors_returns_one(self):
        store = TraceStore()
        for _ in range(3):
            store.add(TraceRecorder("q").finish(error=True))
        assert trace_error_rate(store) == pytest.approx(1.0)

    def test_half_errors(self):
        store = TraceStore()
        store.add(TraceRecorder("q1").finish(error=True))
        store.add(TraceRecorder("q2").finish(answer="ok"))
        assert trace_error_rate(store) == pytest.approx(0.5)
