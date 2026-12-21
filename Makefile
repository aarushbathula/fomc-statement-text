# uv builds the venv and installs from its cache where it can.
PYTHON ?= 3.12
VENV   := .venv
BIN    := $(VENV)/bin

.PHONY: setup test smoke lint full-design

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

# All six configured measures, including ChronoBERT (25 checkpoints, about 15 GB) and
# the contaminated benchmark. Needs `python scripts/stage_fomc_inputs.py` first.
full-design:
	HF_HUB_DISABLE_XET=1 $(BIN)/pit-text first-test --config config_fomc.yaml
	mkdir -p reports/full-design
	cp data/fomc/processed/first_test.csv reports/full-design/summary_path.csv
	cp data/fomc/processed/first_test_abs_path.csv reports/full-design/summary_abs_path.csv
	$(BIN)/python -c "import pandas as pd; pd.concat([pd.read_parquet(f'data/fomc/processed/{f}_predictions.parquet').assign(target=t) for f, t in (('first_test', 'path'), ('first_test_abs_path', 'abs_path'))]).to_csv('reports/full-design/event_predictions.csv', index=False)"
