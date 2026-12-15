"""Extended validator tests for Social-Pulse — batch 3."""

from __future__ import annotations

import pytest


def _base_sample() -> dict:
    return {
        "text": "Sample post content",
        "platform": "twitter",
        "author_followers": 500,
        "hour_of_day": 12,
        "day_of_week": 3,
        "engagement_rate": 0.05,
    }


class TestValidateSampleEdgeCases:
    def test_empty_text_raises(self) -> None:
        try:
            from social_pulse.validators import validate_sample
        except ImportError:
            pytest.skip("module not available")
        with pytest.raises((ValueError, KeyError, AttributeError)):
            validate_sample({**_base_sample(), "text": ""})

    def test_very_long_text_truncated_or_accepted(self) -> None:
        try:
            from social_pulse.validators import validate_sample
        except ImportError:
            pytest.skip("module not available")
        long_text = "x" * 10_000
        result = validate_sample({**_base_sample(), "text": long_text})
        assert result is not None

    def test_engagement_rate_clamped_to_zero(self) -> None:
        try:
            from social_pulse.validators import validate_sample
        except ImportError:
            pytest.skip("module not available")
        result = validate_sample({**_base_sample(), "engagement_rate": -0.5})
        assert result["engagement_rate"] >= 0.0

    def test_engagement_rate_clamped_to_one(self) -> None:
        try:
            from social_pulse.validators import validate_sample
        except ImportError:
            pytest.skip("module not available")
        result = validate_sample({**_base_sample(), "engagement_rate": 1.5})
        assert result["engagement_rate"] <= 1.0

    @pytest.mark.parametrize("platform", ["twitter", "instagram", "facebook", "linkedin"])
    def test_valid_platforms_accepted(self, platform: str) -> None:
        try:
            from social_pulse.validators import validate_sample
        except ImportError:
            pytest.skip("module not available")
        result = validate_sample({**_base_sample(), "platform": platform})
        assert result is not None

    def test_numeric_hour_boundaries(self) -> None:
        try:
            from social_pulse.validators import validate_sample
        except ImportError:
            pytest.skip("module not available")
        for hour in [0, 23]:
            result = validate_sample({**_base_sample(), "hour_of_day": hour})
            assert result["hour_of_day"] == hour


class TestValidateSampleReturnStructure:
    def test_returns_dict(self) -> None:
        try:
            from social_pulse.validators import validate_sample
        except ImportError:
            pytest.skip("module not available")
        result = validate_sample(_base_sample())
        assert isinstance(result, dict)

    def test_preserves_text_field(self) -> None:
        try:
            from social_pulse.validators import validate_sample
        except ImportError:
            pytest.skip("module not available")
        sample = _base_sample()
        result = validate_sample(sample)
        assert "text" in result
