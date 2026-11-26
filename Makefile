# Uses the parent project's virtualenv by default (pandas, pyarrow, scikit-learn,
# PyYAML, pytest). Override with: make all PY=/path/to/python
PY  ?= ../.venv/bin/python
RUN := PYTHONPATH=src $(PY) -m

PROC := data/processed
OUT  := outputs

.PHONY: all fetch load clean phrases measures plots test distclean

all: plots test

load: $(PROC)/statements.parquet
clean: $(PROC)/sentences.parquet
phrases: $(PROC)/ngram_history.parquet
measures: $(OUT)/measures.csv
plots: $(OUT)/figures/overview.svg

# The only networked step: downloads the FRASER 1994-1999 statement texts
# listed in data/external/fraser/meetings_1994_1999.csv. Skips files it has.
fetch:
	$(PY) -I scripts/fetch_fraser.py

$(PROC)/statements.parquet: config.yaml src/fomc_phrases/load.py data/external/fraser/meetings_1994_1999.csv
	$(RUN) fomc_phrases.load

$(PROC)/sentences.parquet: $(PROC)/statements.parquet src/fomc_phrases/clean.py
	$(RUN) fomc_phrases.clean

$(PROC)/ngram_history.parquet: $(PROC)/sentences.parquet src/fomc_phrases/phrases.py src/fomc_phrases/text.py
	$(RUN) fomc_phrases.phrases

$(OUT)/measures.csv: $(PROC)/ngram_history.parquet src/fomc_phrases/measures.py
	$(RUN) fomc_phrases.measures

$(OUT)/figures/overview.svg: $(OUT)/measures.csv src/fomc_phrases/plots.py
	$(RUN) fomc_phrases.plots

test:
	PYTHONPATH=src $(PY) -m pytest -q tests

# Removes only generated files inside this directory.
distclean:
	rm -rf $(PROC)/*.parquet $(OUT)/*.csv $(OUT)/*.md $(OUT)/figures/*.svg
