"""Extended tests for Pydantic schemas and helpers."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ErrorResponse,
    PostFeaturesFull,
    SimilaritySearchRequest,
    make_error_response,
)


def _valid_post() -> dict:
    return {
        "text": "Hello world #test",
        "author_followers": 1000,
        "hour_of_day": 10,
        "day_of_week": 1,
    }


def test_post_features_full_valid() -> None:
    post = PostFeaturesFull(**_valid_post())
    assert post.text == "Hello world #test"
    assert post.has_media is False


def test_post_features_full_strips_whitespace() -> None:
    post = PostFeaturesFull(**{**_valid_post(), "text": "  trimmed  "})
    assert post.text == "trimmed"


def test_post_features_full_blank_text_raises() -> None:
    with pytest.raises(ValidationError):
        PostFeaturesFull(**{**_valid_post(), "text": "   "})


def test_post_features_full_negative_followers_raises() -> None:
    with pytest.raises(ValidationError):
        PostFeaturesFull(**{**_valid_post(), "author_followers": -1})


def test_post_features_full_hour_out_of_range_raises() -> None:
    with pytest.raises(ValidationError):
        PostFeaturesFull(**{**_valid_post(), "hour_of_day": 24})


def test_post_features_full_engagement_cap() -> None:
    with pytest.raises(ValidationError):
        PostFeaturesFull(**{**_valid_post(), "author_avg_engagement": 20_000_000.0})


def test_batch_predict_request_valid() -> None:
    req = BatchPredictRequest(posts=[PostFeaturesFull(**_valid_post())])
    assert req.posts[0].text == "Hello world #test"


def test_batch_predict_request_empty_list_raises() -> None:
    with pytest.raises(ValidationError):
        BatchPredictRequest(posts=[])


def test_batch_predict_response() -> None:
    resp = BatchPredictResponse(results=[{"label": True}], total=1, model_version="1.0.0")
    assert resp.total == 1
    assert resp.model_version == "1.0.0"


def test_similarity_search_request_valid() -> None:
    req = SimilaritySearchRequest(text="find me", top_k=3, hour_of_day=8, day_of_week=2)
    assert req.top_k == 3
    assert req.text == "find me"


def test_similarity_search_request_blank_text_raises() -> None:
    with pytest.raises(ValidationError):
        SimilaritySearchRequest(text="  ", hour_of_day=0, day_of_week=0)


def test_error_response_defaults() -> None:
    err = ErrorResponse(detail="something went wrong")
    assert err.code == "INTERNAL_ERROR"


def test_make_error_response_dict() -> None:
    result = make_error_response("bad request", code="BAD_REQUEST")
    assert result["detail"] == "bad request"
    assert result["code"] == "BAD_REQUEST"


def test_make_error_response_default_code() -> None:
    result = make_error_response("oops")
    assert result["code"] == "INTERNAL_ERROR"
