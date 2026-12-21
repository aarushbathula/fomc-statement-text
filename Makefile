# uv builds the venv and installs from its cache where it can.
PYTHON ?= 3.12
VENV   := .venv
BIN    := $(VENV)/bin

.PHONY: setup test smoke lint

setup:
	test -d $(VENV) || uv venv --python $(PYTHON) $(VENV)
	uv pip install --python $(VENV) -e ".[dev]"

test:
	$(BIN)/python -m pytest -q

smoke:
	$(BIN)/pit-text smoke

# ruff is not a project dependency; uvx runs it without installing it here.
lint:
	uvx ruff check src tests
