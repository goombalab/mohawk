"""Function-scoped offline data and training fixtures."""
import pytest


@pytest.fixture
def offline(monkeypatch):
    import torch

    monkeypatch.setenv("MOHAWK_ALLOW_CPU_TRAINING", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1)
        torch.manual_seed(9)
        try:
            yield
        finally:
            torch.set_num_threads(threads)
