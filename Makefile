# Override if your interpreter is named differently: make PYTHON=python3.11 verify
PYTHON ?= python3

# Run pytest through the interpreter rather than the bare `pytest` on PATH.
# A machine with more than one Python will often have a `pytest` belonging to
# a different one, which then cannot import this project's dependencies.
PYTEST := $(PYTHON) -m pytest

.PHONY: help setup data external pipeline tune check mutation verify clean

help:
	@echo "Two Questions and a Clipboard -- ReverieHacks 2026 Datathon"
	@echo
	@echo "  make setup      install dependencies"
	@echo "  make data       download the dataset from UCI and verify its checksum"
	@echo "  make external   download the NHANES cycles used for validation"
	@echo "  make pipeline   run the full analysis (~17 min)"
	@echo "  make check      lint, type check, and run the test suite"
	@echo "  make mutation   seed 24 bugs and confirm the tests catch them"
	@echo "  make verify     everything, from nothing, then print a receipt"
	@echo
	@echo "  'make verify' is the one that matters: it deletes every generated"
	@echo "  file, rebuilds them, and confirms the report still matches."

setup:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install pytest ruff mypy

data:
	$(PYTHON) src/fetch_data.py

external:
	$(PYTHON) src/fetch_external.py

pipeline: data external
	$(PYTHON) src/train.py
	$(PYTHON) src/evaluate.py
	$(PYTHON) src/parsimony.py
	$(PYTHON) src/export_tool.py
	$(PYTHON) src/fairness.py
	$(PYTHON) src/baselines.py
	$(PYTHON) src/tune.py
	$(PYTHON) src/export_model.py
# Scores the card exported just above, so it has to follow export_tool.
	$(PYTHON) src/external_validation.py
	$(PYTHON) src/build_tool.py

tune:
	$(PYTHON) src/tune.py

check:
	ruff check src/ tests/ scripts/
	mypy
	$(PYTEST)

# Proves the test suite would actually notice if the code broke.
mutation:
	$(PYTHON) scripts/mutation_test.py

# The claim this project makes about itself is that every published number is
# reproducible and that the prose cannot drift from the data. This target is
# how a judge checks that claim without taking anyone's word for it.
verify:
	@echo "=== Deleting every generated artifact ==="
# The two eda_*.png figures come from the notebook, which is not part of
# `make pipeline`, so deleting figures/ wholesale would remove two files
# nothing here regenerates. They are preserved and restored around the wipe.
	@mkdir -p .verify-keep
	@cp figures/eda_*.png .verify-keep/ 2>/dev/null || true
	rm -rf data figures results tool
	@mkdir -p figures
	@cp .verify-keep/*.png figures/ 2>/dev/null || true
	@rm -rf .verify-keep
	@echo
	@echo "=== Rebuilding from nothing ==="
	$(MAKE) pipeline
	@echo
	@echo "=== Lint, types, tests ==="
	$(MAKE) check
	@echo
	@echo "=== Receipt ==="
	$(PYTHON) src/receipt.py

clean:
	rm -rf data figures results tool
	find . -name __pycache__ -type d -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .ruff_cache
