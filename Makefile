.PHONY: up down logs migrate revision test lint fmt demo

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f api worker

migrate:
	uv run alembic upgrade head

revision:
	uv run alembic revision --autogenerate -m "$(m)"

test:
	uv run pytest --cov=app --cov-report=term-missing

lint:
	uv run ruff check app tests scripts
	uv run ruff format --check app tests scripts
	uv run mypy app

fmt:
	uv run ruff check --fix app tests scripts
	uv run ruff format app tests scripts

demo:
	uv run python scripts/seed_demo.py
