.PHONY: install test

install:
	uv sync --extra test

test:
	uv run pytest
