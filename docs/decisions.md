# Architectural Decisions

This file records design choices made where [README.md](../README.md) left room for interpretation.

## 1. Optional `embeddings` extra in `pyproject.toml`
- **Decision:** Placed `sentence-transformers` and `openai` in `[project.optional-dependencies].embeddings` while locking everything in `uv.lock`.
- **Why:** Running CI lint/unit tests with `EMBEDDING_PROVIDER=fake` should not require pulling multi-gigabyte PyTorch wheels on every test job. The `Dockerfile` installs `--extra embeddings` and pre-downloads `all-MiniLM-L6-v2` at image build time.

## 2. Health endpoints at root (`/health`, `/ready`)
- **Decision:** Mounted `/health` and `/ready` at the application root instead of under `/api/v1`.
- **Why:** Both Section 9 and Section 15 (`HEALTHCHECK` hitting `/health`) refer to `/health` directly. Keeping probes at root matches standard Kubernetes/Docker conventions while business routes sit under `/api/v1`.

## 3. Single async database driver (`asyncpg`) across API and Celery worker
- **Decision:** Celery tasks execute async database operations via `asyncio.run(...)` using a task-scoped `NullPool` async engine rather than maintaining a second synchronous driver (`psycopg2`).
- **Why:** Avoids duplicating SQLAlchemy session/query helpers and keeps connection pooling safe across Celery forked processes.
