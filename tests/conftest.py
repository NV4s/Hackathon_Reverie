"""Shared pytest fixtures and import path setup.

The modules in src/ are scripts run as `python src/train.py`, which puts src/
on sys.path automatically. Tests import them from outside that directory, so
the path is set up here instead -- one place rather than a bootstrap line
repeated in every module.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: touches the real dataset")


@pytest.fixture(scope="session")
def dataset():
    """The real dataset, or a skip if it has not been downloaded."""
    import preprocess as P

    if not P.DATA_PATH.exists():
        pytest.skip(f"{P.DATA_PATH} missing -- run `python src/fetch_data.py`")
    return P.load_raw()


@pytest.fixture(scope="session")
def results_fairness():
    """The equity audit, or a skip if it has not been run."""
    import json

    path = ROOT / "results" / "fairness.json"
    if not path.exists():
        pytest.skip("results/fairness.json missing -- run `python src/fairness.py`")
    return json.loads(path.read_text())


@pytest.fixture(scope="session")
def results_tuning():
    """The hyperparameter search, or a skip if it has not been run."""
    import json

    path = ROOT / "results" / "tuning.json"
    if not path.exists():
        pytest.skip("results/tuning.json missing -- run `python src/tune.py`")
    return json.loads(path.read_text())


@pytest.fixture(scope="session")
def results():
    """The generated results files, or a skip if the pipeline has not been run."""
    import json

    import receipt

    # Derived from the receipt's own list rather than repeated here. When a new
    # results file was added to the pipeline, a second hand-maintained copy of
    # this list went stale and every receipt test failed with a KeyError far
    # from the cause.
    paths = {
        name.removesuffix(".json"): ROOT / "results" / name
        for name in receipt.REQUIRED_RESULTS
    }
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        pytest.skip(f"missing {missing} -- run the pipeline first")
    return {name: json.loads(path.read_text()) for name, path in paths.items()}
