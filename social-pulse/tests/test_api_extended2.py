"""Extended API edge-case tests for social-pulse."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


def test_error_response_schema_defaults():
    """ErrorResponse uses INTERNAL_ERROR code by default."""
    from app.schemas import ErrorResponse

    err = ErrorResponse(detail="something went wrong")
    assert err.detail == "something went wrong"
    assert err.code == "INTERNAL_ERROR"


def test_error_response_custom_code():
    """ErrorResponse accepts a custom code."""
    from app.schemas import ErrorResponse

    err = ErrorResponse(detail="not found", code="NOT_FOUND")
    assert err.code == "NOT_FOUND"


def test_post_features_full_valid():
    """PostFeaturesFull accepts a well-formed payload."""
    from app.schemas import PostFeaturesFull

    p = PostFeaturesFull(
        text="Hello world #test",
        author_followers=1000,
        hour_of_day=14,
        day_of_week=2,
    )
    assert p.author_followers == 1000
    assert p.has_media is False
    assert p.is_reply is False


def test_post_features_full_blank_text_raises():
    """PostFeaturesFull rejects blank text."""
    from pydantic import ValidationError

    from app.schemas import PostFeaturesFull

    with pytest.raises(ValidationError):
        PostFeaturesFull(
            text="   ",
            author_followers=1000,
            hour_of_day=10,
            day_of_week=0,
        )


def test_post_features_full_hour_out_of_range():
    """PostFeaturesFull rejects hour_of_day > 23."""
    from pydantic import ValidationError

    from app.schemas import PostFeaturesFull

    with pytest.raises(ValidationError):
        PostFeaturesFull(
            text="valid text",
            author_followers=100,
            hour_of_day=25,
            day_of_week=0,
        )


def test_post_features_full_negative_followers():
    """PostFeaturesFull rejects negative author_followers."""
    from pydantic import ValidationError

    from app.schemas import PostFeaturesFull

    with pytest.raises(ValidationError):
        PostFeaturesFull(
            text="valid text",
            author_followers=-1,
            hour_of_day=10,
            day_of_week=0,
        )


def test_batch_predict_request_max_posts():
    """BatchPredictRequest rejects more than 50 posts."""
    from pydantic import ValidationError

    from app.schemas import BatchPredictRequest, PostFeaturesFull

    post = PostFeaturesFull(text="x", author_followers=0, hour_of_day=0, day_of_week=0)
    with pytest.raises(ValidationError):
        BatchPredictRequest(posts=[post] * 51)


def test_batch_predict_request_empty_raises():
    """BatchPredictRequest rejects empty list."""
    from pydantic import ValidationError

    from app.schemas import BatchPredictRequest

    with pytest.raises(ValidationError):
        BatchPredictRequest(posts=[])


def test_similarity_search_request_valid():
    """SimilaritySearchRequest accepts valid parameters."""
    from app.schemas import SimilaritySearchRequest

    req = SimilaritySearchRequest(text="find me posts", top_k=10)
    assert req.top_k == 10
    assert req.hour_of_day == 12  # default


def test_similarity_search_request_blank_text():
    """SimilaritySearchRequest rejects blank text."""
    from pydantic import ValidationError

    from app.schemas import SimilaritySearchRequest

    with pytest.raises(ValidationError):
        SimilaritySearchRequest(text="   ")


def test_batch_predict_response_shape():
    """BatchPredictResponse stores results, total and version."""
    from app.schemas import BatchPredictResponse

    resp = BatchPredictResponse(
        results=[{"viral_probability": 0.8}],
        total=1,
        model_version="1.0.0",
    )
    assert resp.total == 1
    assert len(resp.results) == 1
