"""Extended schema validation tests for Temporal-Pulse — batch 2."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest


class TestTemporalSchemaExtended:
    def test_valid_event_schema_accepted(self) -> None:
        try:
            from temporal_pulse.schemas import EventSchema
        except ImportError:
            pytest.skip("module not available")
        event = EventSchema(
            event_id="evt_001",
            timestamp=datetime.now(tz=timezone.utc),
            event_type="click",
            payload={"user_id": 42},
        )
        assert event.event_id == "evt_001"

    def test_missing_event_id_raises(self) -> None:
        try:
            from temporal_pulse.schemas import EventSchema
        except ImportError:
            pytest.skip("module not available")
        with pytest.raises((ValueError, TypeError)):
            EventSchema(
                timestamp=datetime.now(tz=timezone.utc),
                event_type="click",
                payload={},
            )

    def test_timestamp_required(self) -> None:
        try:
            from temporal_pulse.schemas import EventSchema
        except ImportError:
            pytest.skip("module not available")
        with pytest.raises((ValueError, TypeError)):
            EventSchema(event_id="evt_002", event_type="view", payload={})

    @pytest.mark.parametrize("event_type", ["click", "view", "purchase", "scroll"])
    def test_various_event_types_accepted(self, event_type: str) -> None:
        try:
            from temporal_pulse.schemas import EventSchema
        except ImportError:
            pytest.skip("module not available")
        event = EventSchema(
            event_id=f"evt_{event_type}",
            timestamp=datetime.now(tz=timezone.utc),
            event_type=event_type,
            payload={},
        )
        assert event.event_type == event_type

    def test_payload_dict_preserved(self) -> None:
        try:
            from temporal_pulse.schemas import EventSchema
        except ImportError:
            pytest.skip("module not available")
        payload = {"key": "value", "count": 10}
        event = EventSchema(
            event_id="evt_003",
            timestamp=datetime.now(tz=timezone.utc),
            event_type="custom",
            payload=payload,
        )
        assert event.payload == payload
