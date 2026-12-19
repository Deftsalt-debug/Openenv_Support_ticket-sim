.PHONY: verify lint typecheck test build
verify: lint typecheck test build
lint:
	python -m ruff check .
	python -m ruff format --check .
typecheck:
	python -m mypy .
test:
	python -m pytest -q
build:
	uv build --wheel
