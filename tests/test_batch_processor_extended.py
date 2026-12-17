"""Extended tests for app.batch_processor – error handling and callbacks."""

from __future__ import annotations

import pytest

from app.batch_processor import BatchProcessor, BatchResult


def _double(items: list) -> list:
    return [x * 2 for x in items]


def _fail_all(items: list) -> list:
    raise RuntimeError("boom")


class TestBatchProcessorErrorHandling:
    def test_raise_mode_propagates_exception(self) -> None:
        bp = BatchProcessor(_fail_all, batch_size=5, error_handling="raise")
        with pytest.raises(RuntimeError, match="boom"):
            bp.run([1, 2, 3])

    def test_collect_mode_continues_after_error(self) -> None:
        calls = []

        def sometimes_fail(items: list) -> list:
            calls.append(items)
            if len(calls) == 1:
                raise RuntimeError("first batch fail")
            return items

        bp = BatchProcessor(sometimes_fail, batch_size=3, error_handling="collect")
        summary = bp.run(list(range(9)))
        assert summary.total_errors >= 1

    def test_invalid_batch_size_raises(self) -> None:
        with pytest.raises(ValueError):
            BatchProcessor(_double, batch_size=0)


class TestBatchProcessorCallback:
    def test_on_batch_done_called_per_batch(self) -> None:
        results: list[BatchResult] = []
        bp = BatchProcessor(_double, batch_size=4, on_batch_done=results.append)
        bp.run(list(range(10)))
        assert len(results) == 3  # ceil(10/4)

    def test_callback_receives_batch_result(self) -> None:
        seen: list[BatchResult] = []
        bp = BatchProcessor(_double, batch_size=5, on_batch_done=seen.append)
        bp.run([1, 2, 3, 4, 5])
        assert seen[0].batch_index == 0
        assert seen[0].items_processed == 5


class TestBatchProcessorSummary:
    @pytest.mark.parametrize(
        "total,batch_size,expected_batches",
        [(10, 3, 4), (10, 10, 1), (10, 11, 1), (0, 5, 0)],
    )
    def test_batch_count(self, total: int, batch_size: int, expected_batches: int) -> None:
        bp = BatchProcessor(_double, batch_size=batch_size)
        summary = bp.run(list(range(total)))
        assert summary.total_batches == expected_batches

    def test_empty_input_zero_results(self) -> None:
        bp = BatchProcessor(_double, batch_size=10)
        summary = bp.run([])
        assert summary.total_items == 0
        assert summary.total_results == 0
