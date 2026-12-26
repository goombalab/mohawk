from types import SimpleNamespace

import datasets
import pytest
import torch

from dataloaders.streaming import batches, documents
from utils.config import Config


@pytest.fixture
def streams(monkeypatch):
    def load(source, subset, *, split, streaming):
        assert split == "train" and streaming
        if source == "HuggingFaceTB/finemath":
            assert subset == "finemath-4plus"
            return datasets.Dataset.from_dict({"text": ["9"]})
        if source == "teknium/OpenHermes-2.5":
            return datasets.Dataset.from_dict({"conversations": [
                [{"from": "human", "value": "Q"}, {"from": "gpt", "value": "A"}],
            ]})
        return datasets.Dataset.from_dict({"text": ["1", "2", "3", "4"], "score": [3.99, 4.0, 4.2, 2.0]})

    def chat(turns, tokenize):
        assert tokenize
        assert turns == [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]
        return [5, 6]

    monkeypatch.setattr(datasets, "load_dataset", load)
    return SimpleNamespace(encode=lambda text, add_special_tokens: [int(text)],
                           apply_chat_template=chat, eos_token_id=0)


def test_filter_threshold_and_chat_format(streams):
    filtered = documents("fineweb_edu_4plus", streams, 0, 1)
    assert [next(filtered) for _ in range(3)] == [[2, 0], [3, 0], [2, 0]]
    assert next(documents("hermes", streams, 0, 1)) == [5, 6, 0]


def test_balanced_by_tokens_not_dataset_size(streams):
    stage = Config(data="fineweb_finemath", max_seq_len=2048, n_tokens=4096)
    first, second = batches(stage, streams, 0, 1, 1)
    assert first.flatten().tolist() == [1, 0, 2, 0, 3, 0, 4, 0] * 256
    assert second.flatten().tolist() == [9, 0] * 1024


def test_epoch_restart_preserves_partial_packs(streams):
    stage = Config(data="c4", max_seq_len=4, n_tokens=12, epochs=2)
    packed = torch.cat(list(batches(stage, streams, 0, 1, 1)))
    assert packed.flatten().tolist() == [1, 0, 2, 0, 3, 0] * 2
    stage.epochs = 5
    with pytest.raises(ValueError, match="split evenly"):
        next(batches(stage, streams, 0, 1, 1))


def test_local_tokens_partition_by_rank_and_cycle(tmp_path):
    path = tmp_path / "tokens.pt"
    torch.save(torch.arange(19), path)
    stage = SimpleNamespace(max_seq_len=4)
    ranks = [batches(stage, None, rank, 2, 1, path) for rank in (0, 1)]
    for start in (0, 8, 0):
        batch = torch.cat([next(stream) for stream in ranks])
        assert torch.equal(batch, torch.arange(start, start + 8).view(2, 4))


@pytest.mark.parametrize("tokens", [torch.arange(7), torch.arange(8).float()])
def test_bad_local_token_tensor(tmp_path, tokens):
    path = tmp_path / "tokens.pt"
    torch.save(tokens, path)
    with pytest.raises(ValueError, match="int64"):
        next(batches(SimpleNamespace(max_seq_len=4), None, 0, 2, 1, path))
