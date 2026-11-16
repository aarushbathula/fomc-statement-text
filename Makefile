# The venv is created on PYTHON with --system-site-packages so packages that are
# already installed for that interpreter (torch, transformers, pandas, ...) are
# reused. pip (not `uv pip`) does the install because pip treats those existing
# packages as satisfied and only fetches what is missing; `uv pip` would
# download fresh copies of numpy/scipy into the venv.
PYTHON ?= /usr/bin/python3
VENV   := .venv
BIN    := $(VENV)/bin

.PHONY: setup test smoke lint

setup:
	test -d $(VENV) || uv venv --python $(PYTHON) --system-site-packages --seed $(VENV)
	$(BIN)/python -m pip install -e ".[dev]"

test:
	$(BIN)/python -m pytest -q

smoke:
	$(BIN)/pit-rbi smoke

# ruff is not a project dependency; uvx runs it without installing it here.
lint:
	uvx ruff check src tests
