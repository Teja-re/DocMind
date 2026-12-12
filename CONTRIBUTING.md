# Contributing to DocMind API

## Local Development Setup

This repository uses **uv** with Python 3.12.

```bash
uv sync
cp .env.example .env
```

To run local embedding models without Docker, install the optional `embeddings` extra:

```bash
uv sync --extra embeddings
```

## Checks Before Opening a Pull Request

```bash
uv run ruff check app tests scripts
uv run ruff format --check app tests scripts
uv run mypy app
uv run pytest --cov=app
```

For full PostgreSQL + pgvector integration tests, start Compose dependencies or set `TEST_DATABASE_URL` and `TEST_REDIS_URL`.
