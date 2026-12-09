# Contributing to Eco-Track

Thank you for helping improve Eco-Track!

## Getting started

```bash
git clone https://github.com/atharvadevne123/reflective-lantern
cd reflective-lantern/eco-track
pip install -r requirements.txt
pre-commit install
```

## Workflow

1. Fork the repository and create a branch: `git checkout -b feat/my-feature`
2. Make changes with tests
3. Run `make lint && make test` — both must pass
4. Open a pull request against `main`

## Code style

- **Ruff** for linting and formatting (`make format`)
- Google-style docstrings for public functions
- Full type annotations on all function signatures
- Structured logging via `logging.getLogger(__name__)` — no `print()`

## Tests

- `tests/` mirrors `app/` structure
- Every new public function needs at least one happy-path and one edge-case test
- Use `@pytest.mark.parametrize` for data-driven tests

## Commit messages

Format: `type(N): short description`

Types: `feat`, `fix`, `test`, `docs`, `chore`, `refactor`, `ci`

## Reporting issues

Open a GitHub issue with steps to reproduce, expected behaviour, and actual behaviour.
