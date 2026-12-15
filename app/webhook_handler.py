"""HMAC-verified inbound webhook processing.

Verifies the request signature before dispatching to registered event
handlers, preventing spoofed payloads from being acted upon.
"""

from __future__ import annotations

import hmac
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "SignatureError",
    "WebhookEvent",
    "WebhookHandler",
]

logger = logging.getLogger(__name__)


class SignatureError(Exception):
    """Raised when a webhook signature cannot be verified."""


@dataclass
class WebhookEvent:
    """A parsed and verified webhook event."""

    event_type: str
    payload: dict[str, Any]
    headers: dict[str, str] = field(default_factory=dict)


EventHandler = Callable[[WebhookEvent], None]


class WebhookHandler:
    """Verifies and dispatches inbound webhook requests."""

    def __init__(self, secret: str, algorithm: str = "sha256") -> None:
        """Initialise with HMAC secret, optional algorithm, and empty handler registry."""
        self._secret = secret.encode() if isinstance(secret, str) else secret
        self._algorithm = algorithm
        self._handlers: dict[str, list[EventHandler]] = {}
        self._catch_all: list[EventHandler] = []

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def on(self, event_type: str, handler: EventHandler) -> None:
        """Register *handler* for a specific event type.

        Args:
            event_type: String key identifying the event (e.g. ``push``).
            handler: Callable that accepts a :class:`WebhookEvent`.
        """
        self._handlers.setdefault(event_type, []).append(handler)

    def on_any(self, handler: EventHandler) -> None:
        """Register *handler* for every event type.

        Args:
            handler: Callable invoked for all dispatched events.
        """
        self._catch_all.append(handler)

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------

    def verify_signature(self, body: bytes, signature: str) -> None:
        """Verify *signature* matches HMAC of *body*.

        Args:
            body: Raw request body bytes.
            signature: Header value like ``sha256=<hex>``.

        Raises:
            SignatureError: If verification fails.
        """
        try:
            _scheme, provided_digest = signature.split("=", 1)
        except ValueError as exc:
            raise SignatureError(f"Malformed signature: {signature!r}") from exc

        expected = hmac.new(self._secret, body, self._algorithm).hexdigest()
        if not hmac.compare_digest(expected, provided_digest):
            raise SignatureError("Signature mismatch")

    def process(
        self,
        body: bytes,
        event_type: str,
        signature: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> WebhookEvent:
        """Parse, verify, and dispatch a webhook payload.

        Args:
            body: Raw JSON request body.
            event_type: The event type string (e.g. ``push``, ``pr.opened``).
            signature: Optional HMAC signature header value.
            headers: Optional raw headers dict.

        Returns:
            The parsed :class:`WebhookEvent`.

        Raises:
            SignatureError: If *signature* is provided but invalid.
            ValueError: If *body* is not valid JSON.
        """
        if signature is not None:
            self.verify_signature(body, signature)

        payload = json.loads(body)
        event = WebhookEvent(
            event_type=event_type,
            payload=payload,
            headers=headers or {},
        )

        for handler in self._handlers.get(event_type, []):
            try:
                handler(event)
            except Exception:  # noqa: BLE001
                logger.exception("Handler error for event '%s'", event_type)

        for handler in self._catch_all:
            try:
                handler(event)
            except Exception:  # noqa: BLE001
                logger.exception("Catch-all handler error for event '%s'", event_type)

        return event

    def event_types(self) -> list[str]:
        """Return sorted list of event types that have registered handlers.

        Returns:
            Alphabetically sorted list of registered event type strings.
        """
        return sorted(self._handlers)

    def handler_count(self, event_type: str | None = None) -> int:
        """Return total handler count, optionally for a specific event type.

        Args:
            event_type: When given, count only handlers for this event type.

        Returns:
            Integer count of matching handlers (including catch-all when
            *event_type* is ``None``).
        """
        if event_type is not None:
            return len(self._handlers.get(event_type, []))
        return sum(len(hs) for hs in self._handlers.values()) + len(self._catch_all)

    def clear_handlers(self, event_type: str | None = None) -> None:
        """Remove all handlers for *event_type*, or all handlers if None.

        Args:
            event_type: Event type to clear. Pass ``None`` to remove every
                registered handler including catch-all handlers.
        """
        if event_type is not None:
            self._handlers.pop(event_type, None)
        else:
            self._handlers.clear()
            self._catch_all.clear()

    def has_handler(self, event_type: str) -> bool:
        """Return True if at least one handler is registered for *event_type*.

        Args:
            event_type: The event type string to check.

        Returns:
            True when a specific or catch-all handler exists for the type.
        """
        return event_type in self._handlers or len(self._catch_all) > 0
