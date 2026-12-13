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

test: ## unit + integration, mock provider, no network
	cd packages/pipeline && uv sync --all-extras --quiet && uv run pytest -q
	cd apps/web && pnpm test

lint: ## ruff + eslint
	cd packages/pipeline && uv sync --all-extras --quiet && uv run ruff check . && uv run ruff format --check .
	cd apps/web && pnpm lint

fmt: ## auto-format
	cd packages/pipeline && uv sync --all-extras --quiet && uv run ruff format . && uv run ruff check --fix .
	cd apps/web && pnpm format

.PHONY: help build up down reset discovery migrate migrate-check sync sync-check seed crawl extract score pipeline worker eval dev test lint fmt
