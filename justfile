# Task runner — run `just --list` to see all recipes.

default:
    @just --list

sync:
    uv sync

lint:
    uv run ruff check .

fmt:
    uv run ruff format .

fmt-check:
    uv run ruff format --check .

test:
    uv run pytest

# Full pre-push gate
check: lint fmt-check test

hooks:
    uv run pre-commit install

# Run the loop end to end on synthetic data (no cloud credentials needed)
demo *args:
    uv run python -m hp.demo {{args}}

# Compile the KFP pipelines to build/pipelines/
compile:
    uv run --extra pipelines python -m pipelines.compile

# Re-run the retrain-trigger backtest behind ADR 002 (~80 s)
backtest:
    uv run python scripts/backtest_trigger.py
