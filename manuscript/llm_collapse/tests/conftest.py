# conftest.py -- keep the study's unit tests offline and fast: held-out
# evaluation falls back to the local corpus and zero-shot is stubbed out.
import pytest


@pytest.fixture(autouse=True)
def offline_benchmarks(monkeypatch):
    import run_experiment
    from eval_benchmarks import load_heldout_texts

    def local(source, windows, max_length, fallback=None):
        return load_heldout_texts(f"local:{fallback}", windows, max_length)

    monkeypatch.setattr(run_experiment, "load_heldout_texts", local)
    monkeypatch.setattr(run_experiment, "zero_shot",
                        lambda *a, **k: {"skipped": "unit test"})
