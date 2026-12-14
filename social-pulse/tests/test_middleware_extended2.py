"""Extended tests for social-pulse middleware module."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


def test_correlation_id_middleware_exists():
    """CorrelationIdMiddleware class is importable."""
    from app.middleware import CorrelationIdMiddleware

    assert CorrelationIdMiddleware is not None


def test_correlation_id_middleware_subclass():
    """CorrelationIdMiddleware extends BaseHTTPMiddleware."""
    from starlette.middleware.base import BaseHTTPMiddleware

    from app.middleware import CorrelationIdMiddleware

    assert issubclass(CorrelationIdMiddleware, BaseHTTPMiddleware)


@pytest.mark.asyncio
async def test_correlation_id_middleware_adds_header():
    """dispatch attaches X-Request-ID header to the response."""
    from app.middleware import CorrelationIdMiddleware

    mock_app = MagicMock()
    mw = CorrelationIdMiddleware(mock_app)

    mock_request = MagicMock()
    mock_request.headers = {}
    mock_request.state = MagicMock()
    mock_request.url.path = "/predict"
    mock_request.method = "POST"

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {}

    async def call_next(req):
        return mock_response

    response = await mw.dispatch(mock_request, call_next)
    assert "X-Request-ID" in response.headers


@pytest.mark.asyncio
async def test_correlation_id_middleware_preserves_incoming_id():
    """dispatch reuses X-Request-ID from the incoming request headers."""
    from app.middleware import CorrelationIdMiddleware

    mock_app = MagicMock()
    mw = CorrelationIdMiddleware(mock_app)

    custom_id = "my-custom-request-id-123"
    mock_request = MagicMock()
    mock_request.headers = {"X-Request-ID": custom_id}
    mock_request.state = MagicMock()
    mock_request.url.path = "/predict"
    mock_request.method = "POST"

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {}

    async def call_next(req):
        return mock_response

    response = await mw.dispatch(mock_request, call_next)
    assert response.headers["X-Request-ID"] == custom_id


@pytest.mark.asyncio
async def test_correlation_id_middleware_adds_response_time():
    """dispatch adds X-Response-Time-Ms header to the response."""
    from app.middleware import CorrelationIdMiddleware

    mock_app = MagicMock()
    mw = CorrelationIdMiddleware(mock_app)

    mock_request = MagicMock()
    mock_request.headers = {}
    mock_request.state = MagicMock()
    mock_request.url.path = "/health"
    mock_request.method = "GET"

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {}

    async def call_next(req):
        return mock_response

    response = await mw.dispatch(mock_request, call_next)
    assert "X-Response-Time-Ms" in response.headers


def test_content_security_policy_middleware_exists():
    """ContentSecurityPolicyMiddleware class is importable."""
    from app.middleware import ContentSecurityPolicyMiddleware

    assert ContentSecurityPolicyMiddleware is not None


@pytest.mark.asyncio
async def test_csp_middleware_adds_header():
    """ContentSecurityPolicyMiddleware attaches Content-Security-Policy header."""
    from app.middleware import ContentSecurityPolicyMiddleware

    mock_app = MagicMock()
    mw = ContentSecurityPolicyMiddleware(mock_app)

    mock_request = MagicMock()
    mock_request.headers = {}
    mock_request.state = MagicMock()
    mock_request.url.path = "/docs"
    mock_request.method = "GET"

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {}

    async def call_next(req):
        return mock_response

    response = await mw.dispatch(mock_request, call_next)
    assert "Content-Security-Policy" in response.headers
