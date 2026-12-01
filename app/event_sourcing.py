"""Lightweight event-sourcing utilities for audit-log replay and projection.

Provides an in-memory event store, projections (read models rebuilt from
events), and a simple command dispatcher.  Intended for small audit-log
replay use cases rather than full CQRS infrastructure.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "Event",
    "EventStore",
    "Projection",
    "CommandDispatcher",
]


@dataclass(frozen=True)
class Event:
    """An immutable domain event.

    Attributes:
        event_type: Category or name of the event (e.g. ``"meter_reading_recorded"``).
        aggregate_id: Identifier of the entity the event belongs to.
        payload: Arbitrary event data.
        event_id: Unique identifier generated at construction.
        timestamp: Unix epoch in seconds at which the event was created.
        version: Monotonically increasing version within the aggregate.
    """

    event_type: str
    aggregate_id: str
    payload: dict[str, Any] = field(default_factory=dict)
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "aggregate_id": self.aggregate_id,
            "version": self.version,
            "timestamp": self.timestamp,
            "payload": self.payload,
        }


class EventStore:
    """In-memory append-only event store.

    Events are stored per aggregate and globally.  All writes are ordered
    by append sequence; no event can be mutated or deleted.
    """

    def __init__(self) -> None:
        """Initialise an empty in-memory event store."""
        self._global: list[Event] = []
        self._by_aggregate: dict[str, list[Event]] = defaultdict(list)

    def append(self, event: Event) -> None:
        """Append an event to the store.

        Args:
            event: The immutable event to store.
        """
        self._global.append(event)
        self._by_aggregate[event.aggregate_id].append(event)
        logger.debug(
            "Event stored: type=%s aggregate=%s version=%d",
            event.event_type,
            event.aggregate_id,
            event.version,
        )

    def load(self, aggregate_id: str) -> list[Event]:
        """Return all events for a given aggregate in append order.

        Args:
            aggregate_id: The aggregate whose events to retrieve.

        Returns:
            Ordered list of events (oldest first).
        """
        return list(self._by_aggregate.get(aggregate_id, []))

    def load_all(self, event_type: str | None = None) -> list[Event]:
        """Return all events, optionally filtered by type.

        Args:
            event_type: If given, only events with this type are returned.

        Returns:
            Ordered list of matching events.
        """
        if event_type is None:
            return list(self._global)
        return [e for e in self._global if e.event_type == event_type]

    @property
    def total_events(self) -> int:
        """Total number of stored events."""
        return len(self._global)

    def aggregate_ids(self) -> list[str]:
        """Return a sorted list of all known aggregate IDs."""
        return sorted(self._by_aggregate.keys())


class Projection:
    """Rebuild a read model by replaying events from an :class:`EventStore`.

    Subclass and register handlers with :meth:`register` to define how each
    event type mutates the projected state.

    Example::

        class MeterProjection(Projection):
            def __init__(self):
                super().__init__()
                self.readings: dict[str, list[float]] = {}
                self.register("meter_reading_recorded", self._on_reading)

            def _on_reading(self, event: Event) -> None:
                mid = event.aggregate_id
                self.readings.setdefault(mid, []).append(event.payload["kwh"])
    """

    def __init__(self) -> None:
        """Initialise an empty projection with no registered event handlers."""
        self._handlers: dict[str, Callable[[Event], None]] = {}

    def register(self, event_type: str, handler: Callable[[Event], None]) -> None:
        """Register a handler for an event type.

        Args:
            event_type: The event type to handle.
            handler: Callable that receives the event and mutates state.
        """
        self._handlers[event_type] = handler

    def apply(self, event: Event) -> None:
        """Apply a single event to the projection.

        Args:
            event: The event to process.  Unregistered types are ignored.
        """
        handler = self._handlers.get(event.event_type)
        if handler:
            handler(event)

    def replay(self, events: list[Event]) -> None:
        """Replay a sequence of events to rebuild state.

        Args:
            events: Ordered list of events to apply.
        """
        for event in events:
            self.apply(event)
        logger.debug("Projection replayed %d events", len(events))


class CommandDispatcher:
    """Map command names to handler callables and execute them.

    Args:
        store: The :class:`EventStore` passed to handlers that need it.
    """

    def __init__(self, store: EventStore) -> None:
        """Initialise the dispatcher with the given event store."""
        self._store = store
        self._handlers: dict[str, Callable[[dict[str, Any], EventStore], list[Event]]] = {}

    def register(
        self,
        command: str,
        handler: Callable[[dict[str, Any], EventStore], list[Event]],
    ) -> None:
        """Register a command handler.

        Args:
            command: Command name to map.
            handler: Callable ``(payload, store) -> list[Event]`` that
                processes the command and returns events to store.
        """
        self._handlers[command] = handler

    def dispatch(self, command: str, payload: dict[str, Any]) -> list[Event]:
        """Execute a command and persist the resulting events.

        Args:
            command: Command name to dispatch.
            payload: Command data forwarded to the handler.

        Returns:
            List of events produced and stored by the handler.

        Raises:
            KeyError: If no handler is registered for *command*.
        """
        handler = self._handlers.get(command)
        if handler is None:
            raise KeyError(f"no handler registered for command: {command!r}")

        events = handler(payload, self._store)
        for event in events:
            self._store.append(event)
        logger.info(
            "Command '%s' dispatched; %d event(s) produced",
            command,
            len(events),
        )
        return events
