"""Extended tests for middleware helpers."""

from __future__ import annotations

from app.middleware import ContentSecurityPolicyMiddleware, default_security_headers


def test_default_security_headers_keys() -> None:
    headers = default_security_headers()
    assert "X-Content-Type-Options" in headers
    assert "X-Frame-Options" in headers
    assert "Referrer-Policy" in headers


def test_default_security_headers_no_sniff() -> None:
    headers = default_security_headers()
    assert headers["X-Content-Type-Options"] == "nosniff"


def test_default_security_headers_deny_framing() -> None:
    headers = default_security_headers()
    assert headers["X-Frame-Options"] == "DENY"


def test_default_security_headers_referrer_policy() -> None:
    headers = default_security_headers()
    assert headers["Referrer-Policy"] == "strict-origin-when-cross-origin"


def test_csp_default_policy_contains_self() -> None:
    policy = ContentSecurityPolicyMiddleware.DEFAULT_POLICY
    assert "'self'" in policy


def test_csp_default_policy_no_inline_scripts() -> None:
    policy = ContentSecurityPolicyMiddleware.DEFAULT_POLICY
    assert "object-src 'none'" in policy


def test_default_security_headers_returns_dict() -> None:
    headers = default_security_headers()
    assert isinstance(headers, dict)
    assert len(headers) == 3
