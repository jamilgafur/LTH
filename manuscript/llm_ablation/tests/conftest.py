# conftest.py -- keep the study's unit tests offline and fast: the held-out
# benchmark pass is stubbed out (real runs exercise eval_benchmarks.py).
import pytest


@pytest.fixture(autouse=True)
def offline_benchmarks(monkeypatch):
    import run_experiment

    monkeypatch.setattr(
        run_experiment, "run_benchmarks",
        lambda *a, **k: {"heldout": {"skipped": "unit test"},
                         "zero_shot": {"skipped": "unit test"}})
