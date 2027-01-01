SHELL := /bin/bash
COMPOSE := docker compose -f infra/docker-compose.yml

.DEFAULT_GOAL := help

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

build: ## build the pipeline (all extra) and web images
	$(COMPOSE) build

up: ## start db + api + web
	$(COMPOSE) up -d --build

down: ## stop everything (keeps volumes)
	$(COMPOSE) down

reset: ## DESTROY db + snapshots, then start fresh
	$(COMPOSE) down -v
	$(COMPOSE) up -d --build

discovery: ## start with SearXNG enabled
	$(COMPOSE) --profile discovery up -d --build

migrate: ## apply SQL migrations
	$(COMPOSE) run --rm api python -m fmd.cli migrate

migrate-check: ## compare migrations on disk with the DB (never applies)
	$(COMPOSE) run --rm api python -m fmd.cli migrate --check

sync: ## fetch origin and fast-forward main to origin/main (never force)
	git fetch origin
	@current=$$(git rev-parse --abbrev-ref HEAD); \
	if [ "$$current" = "main" ]; then \
		git merge --ff-only origin/main; \
	else \
		if git show-ref --verify --quiet refs/heads/main; then \
			if ! git fetch origin main:main; then \
				echo "could not fast-forward main (checked out in another worktree or diverged); leaving it untouched" >&2; \
				exit 1; \
			fi; \
			echo "main fast-forwarded to origin/main"; \
		else \
			git branch main origin/main; \
			echo "created local main at origin/main"; \
		fi; \
		echo "current checkout: $$current"; \
	fi

sync-check: ## report local main vs origin/main and the current checkout
	@git fetch origin --quiet
	@current=$$(git rev-parse --abbrev-ref HEAD); \
	echo "current checkout: $$current"; \
	if git show-ref --verify --quiet refs/heads/main; then \
		counts=$$(git rev-list --left-right --count main...origin/main); \
		ahead=$$(echo "$$counts" | cut -f1); behind=$$(echo "$$counts" | cut -f2); \
		echo "local main: $$ahead ahead, $$behind behind origin/main"; \
		if [ "$$behind" != "0" ]; then echo "run: make sync"; exit 1; fi; \
	else \
		echo "local main ref missing; run: make sync"; exit 1; \
	fi

seed: ## load config registry into the DB
	$(COMPOSE) run --rm api python -m fmd.cli seed

crawl: ## run the frontier within configured budgets (ARGS=--dry-run --limit 5)
	$(COMPOSE) run --rm api python -m fmd.cli crawl $(ARGS)

extract: ## snapshots -> extractions -> claims (ARGS=--limit 5)
	$(COMPOSE) run --rm api python -m fmd.cli extract $(ARGS)

score: ## claims -> scores + insight sets (ARGS=--dry-run)
	$(COMPOSE) run --rm api python -m fmd.cli score $(ARGS)

pipeline: ## run the e2e pipeline chain end-to-end, server cleaned up (ARGS/LIMIT forwarded)
	cd packages/pipeline && uv run python -m fmd.cli pipeline run --chain e2e $(if $(LIMIT),--limit $(LIMIT),) $(ARGS)

worker: ## run the long-running crawl -> extract -> score worker loop (ARGS/LIMIT forwarded)
	cd packages/pipeline && uv run python -m fmd.cli worker $(if $(LIMIT),--limit $(LIMIT),) $(ARGS)

eval: ## golden set, provenance gate, drift (offline; no DB, no network)
	cd packages/pipeline && uv run python -m fmd.cli eval --golden ../../data/golden --report-out ../../reports/eval.json

dev: ## local dev (uvicorn + next dev, no docker for the apps)
	cd packages/pipeline && uv run uvicorn fmd.api:app --reload --port 8000 & \
	cd apps/web && pnpm dev

# Offline test environment (CR-83): never sync against the network in `make test`.
# Unconditional `uv sync --offline --frozen --all-extras` uses only the local
# cache and guarantees every extra dependency is present (no silent skip);
# `--no-sync` stops `uv run` from re-resolving on every invocation.
UV_TEST = cd packages/pipeline && \
	uv sync --offline --frozen --all-extras --quiet && \
	uv run --no-sync

# Unit suite only (DB tests skip cleanly when DATABASE_URL is unset).
test-unit: ## offline unit tests without Postgres
	$(UV_TEST) pytest -q

# Default suite: offline unit + DB tests against a real Postgres. No silent
# DB skips (`FMD_REQUIRE_DB=1` makes conftest fail loud). When DATABASE_URL is
# not provided, an ephemeral pgvector container is started on a random
# localhost port and removed on every exit path.
test: ## offline unit + DB tests (ephemeral Postgres when DATABASE_URL unset)
	@set -euo pipefail; \
	if [ -z "$${DATABASE_URL:-}" ]; then \
	  PORT=$$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'); \
	  NAME="fmd-test-pg-$$$$"; \
	  trap 'docker rm -f "$$NAME" >/dev/null 2>&1 || true' EXIT; \
	  docker run -d --name "$$NAME" \
	    -e POSTGRES_USER=fmd -e POSTGRES_PASSWORD=fmd -e POSTGRES_DB=fmd \
	    -p "127.0.0.1:$$PORT:5432" pgvector/pgvector:pg17 >/dev/null; \
	  for _ in $$(seq 1 60); do \
	    if pg_isready -h 127.0.0.1 -p "$$PORT" -U fmd -d fmd >/dev/null 2>&1; then break; fi; \
	    sleep 0.5; \
	  done; \
	  export DATABASE_URL="postgresql://fmd:fmd@127.0.0.1:$$PORT/fmd"; \
	fi; \
	export FMD_REQUIRE_DB=1; \
	$(UV_TEST) pytest -q; \
	cd apps/web && pnpm install --offline --frozen-lockfile --silent && pnpm test

lint: ## ruff + eslint
	cd packages/pipeline && uv sync --all-extras --quiet && uv run ruff check . && uv run ruff format --check .
	cd apps/web && pnpm lint

fmt: ## auto-format
	cd packages/pipeline && uv sync --all-extras --quiet && uv run ruff format . && uv run ruff check --fix .
	cd apps/web && pnpm format

.PHONY: help build up down reset discovery migrate migrate-check sync sync-check seed crawl extract score pipeline worker eval dev test test-unit lint fmt
