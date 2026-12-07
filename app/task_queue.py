"""Priority task queue with worker-thread execution.

Provides a simple in-process task queue backed by Python's :mod:`heapq`
module.  Tasks are consumed by a configurable number of daemon threads.

Key components:

- :class:`Task` — a dataclass wrapping a callable, its arguments, and a
  numeric priority (lower value = higher urgency).
- :class:`TaskQueue` — thread-safe priority queue that spawns worker threads
  via :meth:`~TaskQueue.start` and shuts them down via :meth:`~TaskQueue.stop`.

Operational notes:

- Worker threads are daemon threads and will not block process exit.
- Exceptions inside a task are caught, logged, and stored in
  :attr:`~TaskQueue.errors`; they do not stop other tasks.
- :meth:`~TaskQueue.drain` removes and returns all pending tasks without
  executing them — useful for graceful shutdown logging.

Example::

    from app.task_queue import TaskQueue

    q = TaskQueue(workers=4)
    q.start()
    q.submit(lambda: logger.info("hello"), priority=1)
    q.stop()
"""

from __future__ import annotations

import heapq
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


class _CallableList(list):
    """List subclass that is also callable, returning a copy of itself."""

    def __call__(self) -> list:
        """Return a plain list copy of this callable list."""
        return list(self)


class _CallableInt(int):
    """Int subclass that is also callable, returning itself."""

    def __call__(self) -> int:
        """Return this callable int as a plain int."""
        return int(self)


__all__ = [
    "Task",
    "TaskQueue",
]

logger = logging.getLogger(__name__)


@dataclass(order=True)
class Task:
    """A unit of work with a numeric priority (lower = higher priority)."""

    priority: int
    fn: Callable[..., Any] = field(compare=False)
    args: tuple = field(default_factory=tuple, compare=False)
    kwargs: dict = field(default_factory=dict, compare=False)
    created_at: float = field(default_factory=time.monotonic, compare=False)

    def run(self) -> Any:
        """Execute the task and return its result."""
        return self.fn(*self.args, **self.kwargs)


class TaskQueue:
    """Thread-safe priority queue that executes tasks on worker threads."""

    def __init__(self, workers: int = 2) -> None:
        """Initialise the queue with *workers* daemon threads (not yet started)."""
        self._heap: list[Task] = []
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._running = False
        self._threads: list[threading.Thread] = []
        self._workers = workers
        self._completed = 0
        self._errors: list[Exception] = []

    def submit(self, fn: Callable[..., Any], priority: int = 5, *args: Any, **kwargs: Any) -> None:
        """Enqueue a task; lower *priority* values run first.

        Args:
            fn: Callable to execute on a worker thread.
            priority: Execution priority — lower numbers are dequeued first.
            *args: Positional arguments forwarded to *fn*.
            **kwargs: Keyword arguments forwarded to *fn*.
        """
        task = Task(priority=priority, fn=fn, args=args, kwargs=kwargs)
        with self._not_empty:
            heapq.heappush(self._heap, task)
            self._not_empty.notify()

    def start(self) -> None:
        """Start worker threads.

        Spawns :attr:`_workers` daemon threads that continuously pull tasks
        from the heap.  Call :meth:`stop` to shut them down cleanly.
        """
        self._running = True
        for _ in range(self._workers):
            t = threading.Thread(target=self._worker, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self, timeout: float = 2.0) -> None:
        """Signal workers to stop and wait for them.

        Args:
            timeout: Maximum seconds to wait per worker thread before giving
                up on a clean shutdown.
        """
        with self._not_empty:
            self._running = False
            self._not_empty.notify_all()
        for t in self._threads:
            t.join(timeout=timeout)
        self._threads.clear()

    def _worker(self) -> None:
        """Worker thread loop: pop tasks from the heap and execute them until stopped."""
        while True:
            with self._not_empty:
                while not self._heap and self._running:
                    self._not_empty.wait(timeout=0.1)
                if not self._heap:
                    return
                task = heapq.heappop(self._heap)
            try:
                task.run()
                with self._lock:
                    self._completed += 1
            except Exception as exc:
                logger.exception("Task failed: %s", exc)
                with self._lock:
                    self._errors.append(exc)

    @property
    def completed(self) -> _CallableInt:
        """Number of tasks that have finished successfully (thread-safe)."""
        with self._lock:
            return _CallableInt(self._completed)

    @property
    def errors(self) -> _CallableList:
        """Snapshot list of exceptions raised by failed tasks (thread-safe)."""
        with self._lock:
            return _CallableList(self._errors)

    def clear_errors(self) -> None:
        """Remove all recorded errors."""
        with self._lock:
            self._errors.clear()

    def peek(self) -> Task | None:
        """Return the highest-priority pending task without removing it.

        Returns:
            The Task with the lowest priority value, or None if queue is empty.
        """
        with self._lock:
            return self._heap[0] if self._heap else None

    def drain(self) -> list[Task]:
        """Remove and return all pending (not-yet-started) tasks.

        Useful for graceful shutdown where you want to log dropped work.
        """
        with self._not_empty:
            drained = list(self._heap)
            self._heap.clear()
            return drained

    def __len__(self) -> int:
        """Return the number of tasks currently waiting in the queue."""
        with self._lock:
            return len(self._heap)

    def is_empty(self) -> bool:
        """Return True when no tasks are waiting in the queue.

        Returns:
            True if the queue holds zero pending tasks.
        """
        with self._lock:
            return len(self._heap) == 0

    def priority_range(self) -> tuple[int, int] | None:
        """Return the (min, max) priority among pending tasks.

        Returns:
            Tuple (min_priority, max_priority) or ``None`` if the queue is empty.
        """
        with self._lock:
            if not self._heap:
                return None
            priorities = [t.priority for t in self._heap]
            return (min(priorities), max(priorities))
