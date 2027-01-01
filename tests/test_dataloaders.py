"""YAML data sources, validation splits and token budgets."""
import sys
from importlib import import_module
from itertools import islice
from types import SimpleNamespace

import datasets
import pytest
import torch
from transformers import AutoTokenizer

import run

from dataloaders import Batches, PackingDataLoader, Repeat, setup_dataloader
from utils.config import Config, load_config


def test_filter_threshold_and_chat_format(streams):
    filtered = streams("fineweb_edu_4plus", 2)
    assert [next(filtered).flatten().tolist() for _ in range(3)] == [[101, 2], [101, 3], [101, 2]]
    assert next(streams("hermes_packed", 4)).flatten().tolist() == [101, 5, 6, 0]


def test_balanced_by_tokens_not_dataset_size(streams):
    first, second = islice(streams("fineweb_finemath", 2048), 2)
    assert first.flatten().tolist() == ([101, 1, 0, 101, 2, 0, 101, 3, 0, 101, 4, 0] * 171)[:2048]
    assert second.flatten().tolist() == ([101, 9, 0] * 683)[:2048]


def test_epoch_restart_counts_only_emitted_tokens(streams):
    packed = torch.cat(list(islice(streams("c4_packed", 4, 6), 3)))
    assert packed.flatten().tolist() == [101, 1, 0, 101, 101, 3, 101, 1, 101, 2, 0, 101]
    with pytest.raises(ValueError, match="positive"):
        next(streams("c4_packed", 4, 0))


def local_batches(path, rank, monkeypatch):
    module = import_module("dataloaders.sources")
    monkeypatch.setattr(module, "global_rank", rank)
    monkeypatch.setattr(module, "world_size", 2)
    loader = setup_dataloader(Config(
        loaders=["TokenFile", "CycleDataLoader", "TorchDataLoader"],
        TokenFile=Config(path=path, max_seq_len=4), CycleDataLoader=Config(), TorchDataLoader=Config(),
    ))
    return (batch["input_ids"] for batch in loader)


def test_local_tokens_partition_by_rank_and_cycle(tmp_path, monkeypatch):
    path = tmp_path / "tokens.pt"
    torch.save(torch.arange(19), path)
    ranks = [local_batches(path, rank, monkeypatch) for rank in (0, 1)]
    for start in (0, 8, 0):
        batch = torch.cat([next(stream) for stream in ranks])
        assert torch.equal(batch, torch.arange(start, start + 8).view(2, 4))


@pytest.mark.parametrize("tokens", [torch.arange(7), torch.arange(8).float()])
def test_bad_local_token_tensor(tmp_path, tokens, monkeypatch):
    path = tmp_path / "tokens.pt"
    torch.save(tokens, path)
    with pytest.raises(ValueError, match="int64"):
        next(local_batches(path, 0, monkeypatch))


def test_token_override_rejects_nested_chat_mask():
    from dataloaders import token_file_config

    cfg = load_config("configs/Llama/1B/hybrid/pipeline.yaml", resolve=False).TrainDataConfig
    for child in cfg.RoundRobinLoader.train_data_configs:
        child.TrainDataConfig.Tokenize.collate_type = "conversation"
        child.TrainDataConfig.Tokenize.assistant_only_loss = True
    with pytest.raises(ValueError, match="assistant_only_loss"):
        token_file_config(cfg, "tokens.pt")


@pytest.mark.parametrize("local", [False, True])
def test_validation_prefix_uses_one_loader_contract(tmp_path, streams, local):
    from distill.distill import prepare_stages

    path = "configs/Llama/1B/pure/pipeline.yaml"
    cfg = load_config(path)
    cfg.TrainDataConfig.PackingDataLoader.max_seq_len = 2
    cfg.TrainDataConfig.HFDataset.shuffle_buffer_size = 0
    cfg.Stages[-2].TrainConfig.teacher_switch.validation_sequences = 1
    args = run._help_parser().parse_args(["--config", path])
    if local:
        torch.save(torch.arange(16384), tmp_path / "ids.pt")
        args.tokens = str(tmp_path / "ids.pt")
    stages = prepare_stages(cfg, args)
    validation = stages[-2].EvalConfig[-1].DataConfig
    first = next(iter(setup_dataloader(validation)))["input_ids"]
    assert first.tolist() == ([[0, 1]] if local else [[101, 2]])
    for stage in stages[:-1]:
        train = next(iter(setup_dataloader(stage.TrainDataConfig)))["input_ids"]
        assert train.tolist() == ([[2, 3]] if local else [[101, 3]])
    assert ("reserved_tokens" in stages[-1].TrainDataConfig.get("TokenFile", {})) == local


def test_validation_prefix_stays_out_of_later_epochs(streams):
    data = load_config("configs/data/fineweb_edu_4plus.yaml", {"TeacherConfig.dir": "test"}).TrainDataConfig
    data.HFDataset.shuffle_buffer_size = 0
    data.PackingDataLoader.max_seq_len = 2
    data.PackingDataLoader.reserved_tokens = 2
    loader = setup_dataloader(data)
    assert [b["input_ids"].tolist() for b in islice(loader, 3)] == [[[101, 3]]] * 3


def test_checkpointable_stream_matches_native_shuffle(sharded_stream):
    data = sharded_stream
    data.HFDataset.shuffle_buffer_size = 7
    actual = list(islice(setup_dataloader(data), 12))
    data.HFDataset.checkpointable = False
    expected = list(islice(setup_dataloader(data), 12))
    torch.testing.assert_close(actual, expected)


def test_workers_reserve_only_the_held_out_batch(sharded_stream):
    from dataloaders import reserve_validation
    data = sharded_stream
    data.TorchDataLoader.num_workers = 2
    validation = reserve_validation(data, [Config(TrainDataConfig=data)], 2)
    held_out = next(iter(setup_dataloader(validation)))
    assert held_out["input_ids"].tolist() == [[101, 1, 0, 101], [101, 3, 0, 101]]
    batches = list(islice(setup_dataloader(data), 2))
    assert [b["input_ids"].tolist() for b in batches] == [[[101, 5, 0, 101]], [[101, 51, 0, 101]]]


def test_single_worker_pool_and_native_mapped_source(streams, hf_rows):
    from torch.utils.data import DataLoader
    from torchdata.stateful_dataloader import StatefulDataLoader
    from dataloaders.collators import TokenizedDataLoader

    data = load_config("configs/data/c4_packed.yaml", {"TeacherConfig.dir": "test"}).TrainDataConfig
    data.HFDataset.streaming = False
    data.TorchDataLoader.num_workers = 2
    data.PackingDataLoader.max_seq_len = 2
    hf_rows({"text": ["1", "2", "3", "4"]})
    assert not issubclass(TokenizedDataLoader, DataLoader)
    loader = setup_dataloader(data)
    iterator = iter(loader)
    first = [int(next(iterator)["input_ids"][0, 1]) for _ in range(4)]
    assert isinstance(loader.loader, StatefulDataLoader)
    assert sorted(first) == [1, 2, 3, 4]
    iterator.close()
    assert loader.loader is None
    saved = loader.state_dict()
    assert saved
    resumed = setup_dataloader(data)
    resumed.load_state_dict(saved)
    assert [int(b["input_ids"][0, 1]) for b in islice(resumed, 4)] == first


def test_json_padding_eval_and_local_yaml(tmp_path):
    import json
    from evals.eval_ppl import _build_json_text_data_config

    class Tokenizer:
        special_tokens_map = {"pad_token": "pad"}
        pad_token_id = 9
        eos_token_id = 0

        def __call__(self, texts, **kwargs):
            return {"input_ids": torch.tensor([[int(s) for s in texts[0].split()]])}

    (tmp_path / "records.json").write_text(json.dumps([{"text": "1 2"}, {"text": "3 4 5 6"}]))
    cfg = _build_json_text_data_config(str(tmp_path), Tokenizer(), 3, 2, True)
    loader = setup_dataloader(cfg, split="val")
    assert loader.tokenizer is cfg.Tokenize.tokenizer
    assert next(iter(loader))["input_ids"].tolist() == [[1, 2, 9], [3, 4, 5]]
    local = load_config("configs/data/fineweb_edu_local.yaml", resolve=False).TrainDataConfig
    local.JSONIterableDataset.path = str(tmp_path)
    local.Tokenize.tokenizer = Tokenizer()
    assert next(iter(setup_dataloader(local))).tolist() == [[1, 2]]


def test_source_options_and_native_filter_shuffle(monkeypatch, streams):
    from dataloaders import HFDataset
    raw = datasets.Dataset.from_dict({"text": [str(i) for i in range(32)], "score": list(range(32))})
    source = raw.to_iterable_dataset(num_shards=2)
    observed = []

    def dataset(**kwargs):
        observed.append(kwargs)
        return {"custom": source}

    monkeypatch.setattr(datasets, "load_dataset", dataset)
    data = Config(loaders=["HFDataset"], HFDataset=Config(
        path="fixture", name="subset", streaming=True, split="custom", skip_samples=2,
        shuffle_buffer_size=5, min_score=4, data_files=Config(custom=["one", "two"])))
    loader = setup_dataloader(data, split="val")
    expected = list(source.filter(lambda row: row["score"] >= 4).shuffle(seed=42, buffer_size=5).skip(2))
    assert observed[0]["data_files"] == {"custom": ["one", "two"]}
    assert isinstance(loader, HFDataset)
    assert list(loader) == expected
    it = iter(loader)
    next(it)
    restored = setup_dataloader(data)
    restored.load_state_dict(loader.state_dict())
    assert list(restored) == expected[1:]


def test_validation_isolated_across_worker_layouts(sharded_stream):
    from copy import deepcopy
    from dataloaders import reserve_validation

    sharded_stream.HFDataset.shuffle_buffer_size = 10000
    sharded_stream.PackingDataLoader.max_seq_len = 2
    parallel = deepcopy(sharded_stream)
    parallel.TorchDataLoader.num_workers = 2
    stages = [Config(TrainDataConfig=data) for data in (parallel, sharded_stream)]
    validation = reserve_validation(sharded_stream, stages, sequences=12)
    held_out = next(iter(setup_dataloader(validation)))["input_ids"][:, 1].tolist()
    assert len(set(held_out)) == 12
    for stage in stages:
        batches = islice(setup_dataloader(stage.TrainDataConfig), 200)
        seen = {int(batch["input_ids"][0, 1]) for batch in batches}
        assert seen == set(range(1, 101)) - set(held_out)


def test_original_round_robin_yaml_with_real_collators(monkeypatch):
    class Tokenizer:
        name_or_path = "fixture"
        special_tokens_map = {"pad_token": "pad"}
        bos_token_id, eos_token_id, pad_token_id = 1, 2, 0

        def apply_chat_template(self, conversation, **kwargs):
            return torch.tensor([[int(conversation[0][0]["content"])]])

        def __call__(self, texts, **kwargs):
            return {"input_ids": torch.tensor([[int(texts[0])]])}

    def load(path, **kwargs):
        if "fineweb" in path:
            return {"train": datasets.Dataset.from_dict({"text": ["3"] * 3})}
        split, token = ("train_sft", "5") if "ultrachat" in path else ("train", "4")
        return {split: datasets.Dataset.from_dict({"messages": [[{"role": "user", "content": token}]] * 3})}

    monkeypatch.setattr(datasets, "load_dataset", load)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    data = load_config("configs/data/round_robin.yaml", {"TeacherConfig.dir": "local"}).TrainDataConfig
    for child in data.RoundRobinLoader.train_data_configs:
        child.TrainDataConfig.Tokenize.assistant_only_loss = False
    data.PackingDataLoader.max_seq_len = 6
    loader = setup_dataloader(data)
    assert next(iter(loader))["input_ids"].tolist() == [[1, 3, 1, 4, 1, 5]] * 3


def test_all_yaml_loader_names_remain_registered():
    from dataloaders import DATASETS

    expected = {
        "TokenFile", "C4DataLoader", "RandomDataLoader", "JSONIterableDataset", "HFDataset",
        "CycleDataLoader", "RoundRobinLoader", "ShuffleLoader", "PackingDataLoader",
        "Tokenize", "TokenizedDataLoader", "AggregationDataLoader", "TorchDataLoader",
        "PaddingDataLoader", "SequentialLoader", "CopyingTaskDataset", "NeedleInHaystackDataset",
        "KVRetrieval",
    }
    assert expected <= DATASETS.keys()
    assert DATASETS["Tokenize"] is DATASETS["TokenizedDataLoader"]


def test_legacy_local_c4_keeps_mosaic_shard_options(monkeypatch):
    from types import ModuleType

    calls = []
    for name in ("streaming", "streaming.base", "streaming.base.util", "streaming.text", "streaming.text.c4"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["streaming.text.c4"].StreamingC4 = lambda **options: options
    sys.modules["streaming.base.util"].clean_stale_shared_memory = lambda: calls.append("clean")
    cfg = Config(loaders=["C4DataLoader"], C4DataLoader=Config(
        data_dir="/local/c4", tokenizer="test", seed=9, max_seq_len=17, batch_size=4))
    assert setup_dataloader(cfg, split="val") == dict(
        local="/local/c4/val", tokenizer_name="test", epoch_size=None, group_method="truncate",
        max_seq_len=17, batch_size=4, shuffle=True, shuffle_seed=9)
    assert calls == ["clean"]


def test_random_and_copying_yaml_sources(monkeypatch):
    from dataloaders import synthetic

    class Tokenizer:
        vocab_size = 32
        special_tokens_map = {}
        pad_token_id = 0
        eos_token_id = 1

        def __call__(self, text, **kwargs):
            n = text.count(",") + 2
            return {"input_ids": torch.ones(1, n, dtype=torch.long)}

    monkeypatch.setattr(synthetic, "get_tokenizer", lambda *args, **kwargs: Tokenizer())
    cfg = Config(loaders=["RandomDataLoader"], RandomDataLoader=Config(
        tokenizer="test", max_seq_len=4, val=Config(n_tokens=24, batch_size=3)))
    batches = list(setup_dataloader(cfg, split="val"))
    assert [batch["input_ids"].shape for batch in batches] == [(3, 4), (3, 4)]
    cfg = Config(loaders=["CopyingTaskDataset"], CopyingTaskDataset=Config(
        tokenizer_name="test", max_seq_len=8))
    assert next(iter(setup_dataloader(cfg))).tolist() == [1] * 6 + [0, 0]


@pytest.mark.parametrize("workers", [0, 2])
def test_exact_epochs_rotate_worker_remainders(instruction_stream, workers):
    source = Repeat(setup_dataloader(instruction_stream))
    packed = PackingDataLoader(source, append_eos=True, strip_padding=False, max_seq_len=6, epoch_tokens=15, epochs=4, num_batches=10)
    loader = Batches(packed, num_workers=workers)
    batches = list(islice(loader, 10))
    assert sum(int(b["attention_mask"].sum()) for b in batches) == 60


@pytest.mark.parametrize("padded", [True, False])
def test_exact_unpacked_token_budget_uses_isolated_packs(instruction_stream, padded):
    from dataloaders import configure_epochs

    cfg = instruction_stream
    cfg.loaders.append("CycleDataLoader")
    cfg.CycleDataLoader = Config()
    if padded:
        cfg.loaders.append("PaddingDataLoader")
        cfg.PaddingDataLoader = Config(max_seq_len=8)
    else:
        cfg.Tokenize.max_seq_len = 8
    cfg.loaders.append("TorchDataLoader")
    cfg.TorchDataLoader = Config(batch_size=1)
    train = Config(epochs=2, n_tokens=24, accumulation_steps=1, steps=3, exact_epochs=True)
    configure_epochs(cfg, train, 1)
    batches = list(islice(setup_dataloader(cfg), 3))
    assert sum(int(batch["attention_mask"].sum()) for batch in batches) == 24
    assert batches[0]["position_ids"][0, 7] == 0
    assert batches[1]["position_ids"][0, 4] == 0


def test_mixture_budgets_and_validation_cover_every_branch():
    from dataloaders import configure_epochs, reserve_validation, sequence_length

    data = load_config("configs/Llama/1B/hybrid/pipeline.yaml").TrainDataConfig
    data.RoundRobinLoader.ratio = [1, 3]
    packs = [child.TrainDataConfig.PackingDataLoader for child in data.RoundRobinLoader.train_data_configs]
    train = Config(n_tokens=7_000_000_000, epochs=4, steps=1000, accumulation_steps=4)
    configure_epochs(data, train, 1)
    assert [p.epoch_tokens for p in packs] == [437_500_000, 1_312_500_000]
    valid = reserve_validation(data, [Config(TrainDataConfig=data)], 6)
    assert [p.reserved_tokens for p in packs] == [2 * sequence_length(data), 4 * sequence_length(data)]
    assert all("reserved_tokens" not in child.TrainDataConfig.PackingDataLoader
               for child in valid.RoundRobinLoader.train_data_configs)
    packs[1].max_seq_len += 1
    with pytest.raises(ValueError, match="equal sequence lengths"):
        sequence_length(data)


def test_mixture_schedule_matches_iteration_for_partial_rotations():
    from dataloaders.mixing import Rotation

    rotation = Rotation(4, [0, 3, 1, 2])
    counts = [1, 5, 7, 18]
    expected = [[0] * 4 for _ in counts]
    for row, count in zip(expected, counts):
        for i in range(count):
            row[rotation.source(i)] += 1
    assert list(rotation.shares(counts)) == list(map(list, zip(*expected)))


def test_synthetic_worker_and_rank_streams_are_distinct_and_replayable(monkeypatch):
    from dataloaders import synthetic

    def sample():
        dataset = synthetic.KVRetrieval(num_pairs=3, seed=42)
        return list(islice(torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=2), 4))

    monkeypatch.setattr(synthetic, "world_size", 2)
    monkeypatch.setattr(synthetic, "global_rank", 0)
    first = sample()
    assert first == sample()
    monkeypatch.setattr(synthetic, "global_rank", 1)
    assert len(set(first + sample())) == 8


@pytest.mark.usefixtures("offline")
def test_synthetic_generation_keeps_process_random_state(monkeypatch):
    import random
    import numpy as np
    from dataloaders import synthetic

    tokenizer = SimpleNamespace(pad_token_id=0)
    monkeypatch.setattr(synthetic, "get_tokenizer", lambda *a, **kw: tokenizer)
    monkeypatch.setattr(synthetic.NeedleInHaystackDataset, "load_resources", lambda self: None)
    python, numpy = random.getstate(), np.random.get_state()
    a, b = (synthetic.NeedleInHaystackDataset("local", random_seed=123) for _ in range(2))
    assert [a.generate_random_uuid() for _ in range(3)] == [b.generate_random_uuid() for _ in range(3)]
    assert random.getstate() == python
    np.testing.assert_equal(np.random.get_state(), numpy)


@pytest.mark.parametrize("name,subset,length,batched", [
    ("c4_packed", "en", 2048, True),
    ("fineweb_packed", "default", 2048, False),
    ("fineweb_edu_4plus", "default", 2048, True),
    ("finemath_packed", "finemath-4plus", 2048, False),
    ("hermes_packed", None, 4096, True),
])
def test_packed_presets_share_defaults(name, subset, length, batched):
    data = load_config(f"configs/data/{name}.yaml", {"TeacherConfig.dir": "local"}).TrainDataConfig
    stages = ["HFDataset", "Tokenize", "CycleDataLoader", "PackingDataLoader"]
    assert data.loaders == stages + (["TorchDataLoader"] if batched else [])
    assert data.HFDataset.get("name") == subset
    assert data.HFDataset.streaming and data.HFDataset.checkpointable
    assert data.PackingDataLoader.to_dict() == dict(max_seq_len=length, append_eos=True, strip_padding=False)
    assert "full_documents" not in data.Tokenize


@pytest.mark.parametrize("tokenize", ["Tokenize", "TokenizedDataLoader"])
def test_tokenization_follows_packer_through_cycle(tokenize, hf_rows, chat_tokenizer, monkeypatch):
    hf_rows({"text": ["one two three"]})
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: chat_tokenizer)
    cfg = Config(loaders=["HFDataset", tokenize], HFDataset=Config(path="local", shuffle_buffer_size=0))
    cfg[tokenize] = Config(tokenizer="local", collate_type="text", max_seq_len=2)
    assert next(iter(setup_dataloader(cfg))).tolist() == [[1, 9]]
    cfg.loaders += ["CycleDataLoader", "PackingDataLoader"]
    cfg.CycleDataLoader = Config()
    cfg.PackingDataLoader = Config(max_seq_len=5, append_eos=True, strip_padding=False)
    expected = next(iter(setup_dataloader(cfg)))
    assert expected["input_ids"].tolist() == [1, 9, 10, 11, 2]
    cfg[tokenize].continuous = True
    cfg.PackingDataLoader = Config(max_seq_len=5, continuous=True)
    torch.testing.assert_close(next(iter(setup_dataloader(cfg))), expected)


@pytest.mark.parametrize("chat_first", [False, True])
def test_mixed_text_and_chat_supervise_text_and_replies_only(monkeypatch, hf_rows, chat_tokenizer, chat_first):
    from distill.targets import assistant_targets

    hf_rows({"text": ["one"], "messages": [[{"role": "user", "content": "two"},
                                           {"role": "assistant", "content": "three"}]]})
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: chat_tokenizer)
    data = load_config("configs/data/round_robin.yaml", {"TeacherConfig.dir": "local"}).TrainDataConfig
    sources = data.RoundRobinLoader.train_data_configs[:2]
    data.RoundRobinLoader.train_data_configs = sources[::-1] if chat_first else sources
    data.PackingDataLoader.max_seq_len = 9
    data.TorchDataLoader.batch_size = 1
    batch = next(iter(setup_dataloader(data)))
    targets = batch["input_ids"][:, 1:][assistant_targets(batch)]
    assert targets.tolist() == ([11, 9] if chat_first else [9, 11])
