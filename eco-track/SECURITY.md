# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| 1.x | ✅ Yes |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Email: devneatharva@gmail.com

Include:
- Description of the vulnerability
- Steps to reproduce
- Potential impact
- Suggested fix (if any)

We aim to acknowledge reports within 48 hours and release a patch within 7 days for critical issues.

## Security Practices

- All secrets are loaded from environment variables (never hardcoded)
- Input validation via Pydantic v2 with strict field bounds
- Parameterised SQL queries via SQLAlchemy ORM (no string interpolation)
- CORS configured via environment variable `CORS_ORIGINS`
- Rate limiting middleware (configurable via `RATE_LIMIT_RPM`)
- No sensitive data logged (user IDs are stored but not personal data)
