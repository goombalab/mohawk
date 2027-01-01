"""Checkpoint replay, including worker prefetch and partial conversation buffers."""
from copy import deepcopy
from io import BytesIO
from itertools import islice

import pytest
import torch
from transformers import AutoTokenizer

from dataloaders import Batches, HFDataset, PackingDataLoader, Repeat, setup_dataloader
from utils.config import Config, load_config


def restore(loader, make):
    buffer = BytesIO()
    torch.save(loader.state_dict(), buffer)
    buffer.seek(0)
    state = torch.load(buffer, weights_only=True)
    restored = make()
    restored.load_state_dict(state)
    return restored, state


def check_replay(cfg, before, after=None, *, resume_cfg=None):
    """Compare every field after a serialized checkpoint with uninterrupted iteration."""
    loader = setup_dataloader(cfg)
    stream = iter(loader)
    prefix = list(islice(stream, before))
    assert len(prefix) == before
    restored, state = restore(loader, lambda: setup_dataloader(cfg if resume_cfg is None else resume_cfg))
    expected = list(islice(stream, after))
    stream.close()
    if after is not None:
        assert len(expected) == after
    stream = iter(restored)
    actual = list(islice(stream, after))
    stream.close()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    return prefix, actual, state


@pytest.mark.parametrize("padded", [True, False])
def test_plain_text_tokenizer_batches_keep_individual_rows(instruction_stream, hf_rows, padded):
    hf_rows({"text": ["one", "two three", "one two three", "three"]}, shards=1)
    cfg = instruction_stream
    cfg.Tokenize = Config(tokenizer="fixture", collate_type="text", batch_size=3)
    if padded:
        cfg.loaders.append("PaddingDataLoader")
        cfg.PaddingDataLoader = Config(max_seq_len=4)
    cfg.loaders.append("TorchDataLoader")
    cfg.TorchDataLoader = Config(batch_size=2)
    (first,), (second,), _ = check_replay(cfg, 1, 1)
    assert first["input_ids"].shape == (2, 4 if padded else 3)
    assert first["attention_mask"].sum(1).tolist() == [2, 3]
    assert second["attention_mask"].sum(1).tolist() == [4, 2]


@pytest.mark.parametrize("workers", [0, 2])
def test_token_cursor_restores_prefetched_batches(tmp_path, workers):
    path = tmp_path / "tokens.pt"
    torch.save(torch.arange(96), path)
    cfg = Config(loaders=["TokenFile", "CycleDataLoader", "TorchDataLoader"],
                 TokenFile=Config(path=str(path), max_seq_len=4),
                 CycleDataLoader=Config(), TorchDataLoader=Config(num_workers=workers))
    _, _, state = check_replay(cfg, 19, 10)
    assert "consumed_batches" not in state
    if not workers:
        assert state["cursor"] == 19


def test_multiworker_synthetic_source_checkpoint_resume():
    class Tokenizer:
        special_tokens_map = {"pad_token": "pad"}

        def __call__(self, texts, **kwargs):
            assert "Memorize the following dictionary" in texts[0]
            return {"input_ids": torch.tensor([[sum(texts[0].encode()), len(texts[0])]])}

    cfg = load_config("configs/data/kv_retrieval.yaml", resolve=False).TrainDataConfig
    cfg.Tokenize.tokenizer = Tokenizer()
    cfg.KVRetrieval.num_pairs = 2
    cfg.loaders.append("TorchDataLoader")
    cfg.TorchDataLoader = Config(num_workers=2)
    loader = setup_dataloader(cfg)
    batches = iter(loader)
    next(batches)
    state = loader.state_dict()
    expected = list(islice(batches, 4))
    assert len({tuple(batch["input_ids"].flatten().tolist()) for batch in expected}) > 1
    resumed = setup_dataloader(cfg)
    resumed.load_state_dict(state)
    torch.testing.assert_close(list(islice(resumed, 4)), expected)


@pytest.mark.parametrize("name", ["fineweb_edu_4plus", "fineweb_finemath", "hermes_packed"])
def test_packed_resume_preserves_buffer_and_mixture_position(name, streams):
    data = load_config(f"configs/data/{name}.yaml", {"TeacherConfig.dir": "local"}).TrainDataConfig
    sources = ([item.TrainDataConfig for item in data.RoundRobinLoader.train_data_configs]
               if "RoundRobinLoader" in data else [data])
    for source in sources:
        source.PackingDataLoader.max_seq_len = 5
        source.HFDataset.shuffle_buffer_size = 2
        if name == "hermes_packed":
            source.Tokenize.assistant_only_loss = False
            source.PackingDataLoader.epoch_tokens = 8
    _, _, state = check_replay(data, 3, 5)
    assert "consumed_batches" not in state


@pytest.mark.parametrize("workers", [0, 2])
def test_stream_checkpoint_inside_later_shuffle_window(sharded_stream, workers):
    sharded_stream.TorchDataLoader.num_workers = workers
    sharded_stream.HFDataset.shuffle_buffer_size = 7
    sharded_stream.PackingDataLoader.max_seq_len = 5
    check_replay(sharded_stream, 21, 11)


@pytest.mark.parametrize("workers", [0, 2])
def test_epoch_boundary_checkpoint_and_worker_budget(sharded_stream, workers):
    data = sharded_stream
    data.TorchDataLoader.num_workers = workers
    data.PackingDataLoader.epoch_tokens = 8
    first, repeated, _ = check_replay(data, 2, 2)
    torch.testing.assert_close(repeated, first)


def test_streaming_mixture_checkpoint_with_prefetch(sharded_stream):
    left = sharded_stream
    right = deepcopy(left)
    right.HFDataset.shuffle_buffer_size = 11
    for source in (left, right):
        source.loaders.remove("TorchDataLoader")
    cfg = Config(loaders=["RoundRobinLoader", "TorchDataLoader"], TorchDataLoader=Config(num_workers=2),
                 RoundRobinLoader=Config(ratio=[2, 1], train_data_configs=[
                     Config(TrainDataConfig=left), Config(TrainDataConfig=right)]))
    check_replay(cfg, 7, 14)


def test_packed_resume_rejects_old_schedule_and_skips_consumed_rows(sharded_stream, monkeypatch):
    data = sharded_stream
    data.HFDataset.shuffle_buffer_size = 7
    source = setup_dataloader(data)
    it = iter(source)
    next(it)
    state = source.state_dict()
    legacy = deepcopy(state)
    legacy.pop("schedule")
    legacy["pending"] = torch.tensor([8])
    with pytest.raises(ValueError, match="packing schedule"):
        setup_dataloader(data).load_state_dict(legacy)
    assert "pending" not in state
    expected = next(it)
    it.close()
    calls = []
    original = type(source.tokenizer).__call__

    def observe(self, texts, **kwargs):
        calls.extend(texts)
        return original(self, texts, **kwargs)

    monkeypatch.setattr(type(source.tokenizer), "__call__", observe)
    restored = setup_dataloader(data)
    restored.load_state_dict(state)
    torch.testing.assert_close(next(iter(restored)), expected)
    assert len(calls) == 2


@pytest.mark.parametrize("workers", [0, 2])
def test_native_stream_resume_then_restart(hf_rows, workers):
    hf_rows({"text": [str(i) for i in range(64)]}, shards=2)

    def loader():
        stream = HFDataset("test", streaming=True, shuffle_buffer_size=0)
        return Batches(stream, num_workers=workers, batch_size=2)

    first = loader()
    it = iter(first)
    list(islice(it, 3))
    resumed, state = restore(first, loader)
    if not workers:
        assert "dataset" in state
    assert list(resumed) == list(it)
    assert list(resumed) == list(loader())


@pytest.mark.parametrize("skip", [0, 2])
def test_filtered_native_resume_across_shards(hf_rows, skip):
    hf_rows({"id": list(range(15)), "score": [1, 2, 3] * 5}, shards=3)

    def stream():
        return HFDataset("local", streaming=True, min_score=2, skip_samples=skip, shuffle_buffer_size=0)

    for count in range(1, 8):
        original = stream()
        it = iter(original)
        list(islice(it, count))
        resumed, _ = restore(original, stream)
        assert list(resumed) == list(it)


@pytest.fixture
def token_sources(tmp_path):
    sources = []
    for start in (1, 11):
        path = tmp_path / f"{start}.pt"
        torch.save(torch.arange(start, start + 4), path)
        sources.append(Config(TrainDataConfig=Config(
            loaders=["TokenFile"], TokenFile=Config(path=str(path), max_seq_len=1))))
    return sources


@pytest.mark.parametrize("name,options,cut,expected", [
    ("RoundRobinLoader", dict(ratio=[2, 1]), 3, [1, 2, 11, 3, 4, 12]),
    ("SequentialLoader", dict(max_samples=2), 3, [1, 2, 11, 12, 3, 4, 13, 14]),
    ("SequentialLoader", {}, 5, [1, 2, 3, 4, 11, 12, 13, 14]),
])
def test_mixer_order_exhaustion_and_resume(token_sources, name, options, cut, expected):
    cfg = Config(loaders=[name], **{name: Config(train_data_configs=token_sources, **options)})
    prefix, rest, _ = check_replay(cfg, cut)
    assert list(map(int, prefix + rest)) == expected


def test_aggregation_and_shuffled_batch_resume(token_sources, tmp_path):
    paths = []
    for i, source in enumerate(token_sources):
        source.TrainDataConfig.loaders.append("AggregationDataLoader")
        source.TrainDataConfig.AggregationDataLoader = Config(aggregation_size=3)
        paths.append(str(tmp_path / f"{i}.yaml"))
        source.save(paths[-1])
    cfg = Config(loaders=["ShuffleLoader"], ShuffleLoader=Config(loaders=paths, batch_size=1, seed=42))
    prefix, rest, _ = check_replay(cfg, 1)
    assert sorted(map(int, prefix + rest)) == [1, 2, 3, 4, 11, 12, 13, 14]


def test_legacy_aggregation_drains_checkpoint_without_read_ahead():
    from dataloaders import ReadAhead

    class Source:
        def load_state_dict(self, state):
            self.cursor = state

        def __iter__(self):
            while self.cursor < 10:
                self.cursor += 1
                yield self.cursor

    source = Source()
    loader = ReadAhead(source, aggregation_size=1000)
    loader.load_state_dict(dict(source=3, pending=[3, 2]))
    it = iter(loader)
    assert [next(it), next(it), next(it)] == [2, 3, 4]
    assert source.cursor == 4


@pytest.fixture
def reply_source(hf_rows):
    hf_rows({"instruction": ["one"] * 4, "response": ["two three"] * 4})
    return lambda: HFDataset("local", shuffle_buffer_size=0)


@pytest.mark.parametrize("full_documents", [True, False])
def test_assistant_only_packing_and_replay(chat_tokenizer, full_documents, reply_source):
    from dataloaders import TokenizedDataLoader, pad

    def tokens():
        return TokenizedDataLoader(reply_source(), chat_tokenizer, "instruction", full_documents=full_documents,
                                   assistant_only_loss=True)

    padded = next(iter(pad(tokens(), max_seq_len=10)))
    assert padded["assistant_masks"].nonzero().flatten().tolist() == [4, 5]
    length = 3 if full_documents else 8
    packed = PackingDataLoader(tokens(), max_seq_len=length, append_eos=full_documents, strip_padding=not full_documents)
    it = iter(packed)
    first = next(it)
    if not full_documents:
        assert first["assistant_masks"].nonzero().flatten().tolist() == [5, 6]
        return
    assert not first["assistant_masks"].any()
    restored, state = restore(packed, lambda: PackingDataLoader(
        tokens(), max_seq_len=length, append_eos=True, strip_padding=False))
    assert "pending_mask" not in state and "next_assistant_token" not in first
    expected = list(it)
    assert len(expected) == 3
    assert all(b["input_ids"].tolist() == [1, 5, 9] and not b["assistant_masks"].any() for b in expected)
    torch.testing.assert_close(list(restored), expected)


def test_legacy_packed_chat_resume_validates_mask_and_discards_overflow(chat_tokenizer, reply_source):
    from dataloaders import TokenizedDataLoader
    from dataloaders.checkpointing import ReadAhead

    def loader(masked):
        tokens = TokenizedDataLoader(reply_source(), chat_tokenizer, "instruction", batch_size=2, assistant_only_loss=masked)
        return ReadAhead(PackingDataLoader(tokens, max_seq_len=5), aggregation_size=3)

    original = loader(True)
    it = iter(original)
    next(it)
    restored, state = restore(original, lambda: loader(True))
    torch.testing.assert_close(list(restored), list(it))
    with pytest.raises(ValueError, match="assistant_only_loss"):
        loader(False).load_state_dict(state)
    with pytest.raises(ValueError, match="assistant_only_loss"):
        loader(True).load_state_dict(loader(False).state_dict())


def test_legacy_tokenizer_cursor_with_queued_packer_rows(instruction_stream):
    def make():
        return PackingDataLoader(setup_dataloader(instruction_stream), max_seq_len=5)

    original = make()
    it = iter(original)
    next(it)
    state = original.state_dict()
    tokenizer = state["source"]
    row, = tokenizer["pending"]
    state["source"] = tokenizer["source"]
    state["queued"] = [(row["input_ids"], row["assistant_masks"])]
    resumed = make()
    resumed.load_state_dict(state)
    torch.testing.assert_close(list(resumed), list(it))


@pytest.mark.parametrize("workers,filtered", [(2, False), (0, True), (2, True)])
def test_hermes_mask_and_epoch_replay(chat_tokenizer, monkeypatch, hf_rows, workers, filtered):
    hf_rows({
        "messages": [[{"role": "user", "content": "same"}, {"role": "assistant", "content": reply}]
                     for reply in ["one", "two three"] * 24],
        "score": [1, 2, 3] * 16,
    }, shards=4)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: chat_tokenizer)
    cfg = load_config("configs/data/hermes_packed.yaml", {"TeacherConfig.dir": "local"}).TrainDataConfig
    cfg.TorchDataLoader.num_workers = workers
    if filtered:
        cfg.HFDataset.shuffle_buffer_size = 0
        cfg.HFDataset.min_score = 2
        cfg.Tokenize.batch_size = cfg.TorchDataLoader.batch_size = 2
        cfg.PackingDataLoader = Config(append_eos=True, strip_padding=False, epoch_tokens=40, epochs=4, max_seq_len=7,
                                       num_batches=12, worker_batch_size=2)
        prefix, tail, _ = check_replay(cfg, 5, 7)
        assert sum(int(b["attention_mask"].sum()) for b in prefix + tail) == 160
    else:
        cfg.PackingDataLoader.max_seq_len = 5
        cfg.PackingDataLoader.epoch_tokens = 34
        prefix, tail, _ = check_replay(cfg, 3, 12)
    for batch in prefix + tail:
        assert torch.equal(batch["assistant_masks"], batch["input_ids"] >= 9)


@pytest.mark.parametrize("shuffle,score,workers,resize", [
    (4, None, 0, False), (0, 2, 0, False), (0, None, 0, False),
    (4, None, 0, True), (4, None, 2, True),
])
def test_batched_resume_across_epoch_boundaries(instruction_stream, shuffle, score, workers, resize):
    cfg = instruction_stream
    cfg.HFDataset.shuffle_buffer_size = shuffle
    cfg.HFDataset.min_score = score
    cfg.loaders.extend(["CycleDataLoader", "PackingDataLoader", "TorchDataLoader"])
    cfg.CycleDataLoader = Config()
    cfg.TorchDataLoader = Config(batch_size=1, num_workers=workers)
    cfg.PackingDataLoader = Config(append_eos=True, strip_padding=False, max_seq_len=5, epoch_tokens=37, epochs=4, num_batches=30)
    cfg.Tokenize.full_documents = not resize
    resumed = deepcopy(cfg)
    if resize:
        resumed.Tokenize.batch_size = 1
    cut = 5 if resize else 6
    prefix, tail, _ = check_replay(cfg, cut, 30 - cut, resume_cfg=resumed)
    assert sum(int(b["attention_mask"].sum()) for b in prefix + tail) == 148


def test_exact_mixed_epochs_distribute_partial_rounds(instruction_stream):
    from dataloaders import configure_epochs

    instruction_stream.loaders.extend(["CycleDataLoader", "PackingDataLoader"])
    instruction_stream.CycleDataLoader = Config()
    instruction_stream.PackingDataLoader = Config(max_seq_len=6, append_eos=True, strip_padding=False)
    children = [Config(TrainDataConfig=deepcopy(instruction_stream)) for _ in range(2)]
    data = Config(loaders=["RoundRobinLoader", "TorchDataLoader"],
                  RoundRobinLoader=Config(train_data_configs=children),
                  TorchDataLoader=Config(batch_size=1, num_workers=2))
    train = Config(n_tokens=60, steps=10, accumulation_steps=1, epochs=4, exact_epochs=True)
    configure_epochs(data, train, 1)
    prefix, rest, _ = check_replay(data, 3, 7)
    assert sum(int(b["attention_mask"].sum()) for b in prefix + rest) == 60


@pytest.mark.parametrize("size", [1, 3])
def test_resume_drains_pending_rows_when_tokenizer_batch_size_changes(instruction_stream, size):
    cfg = instruction_stream
    cfg.loaders.extend(["PackingDataLoader", "TorchDataLoader"])
    cfg.PackingDataLoader = Config(max_seq_len=5, append_eos=True, strip_padding=False)
    cfg.TorchDataLoader = Config(batch_size=1)
    resumed = deepcopy(cfg)
    resumed.Tokenize.batch_size = size
    _, _, state = check_replay(cfg, 1, resume_cfg=resumed)
    assert state["source"]["pending"]


@pytest.mark.parametrize("packed,masked,outer", [
    (False, True, False), (True, True, False), (True, False, True), (True, True, True),
])
def test_shuffled_chat_batching_and_replay(instruction_stream, tmp_path, packed, masked, outer):
    from distill.targets import assistant_targets

    cfg = instruction_stream
    cfg.Tokenize.assistant_only_loss = masked
    if packed:
        cfg.loaders.append("PackingDataLoader")
        cfg.PackingDataLoader = Config(max_seq_len=7, append_eos=True, strip_padding=False)
    paths = []
    for index in range(2):
        cfg.HFDataset.skip_samples = index
        paths.append(str(tmp_path / f"{index}.yaml"))
        Config(TrainDataConfig=cfg).save(paths[-1])
    data = Config(loaders=["ShuffleLoader"], ShuffleLoader=Config(loaders=paths, batch_size=2, seed=42))
    if outer:
        data.loaders.append("TorchDataLoader")
        data.TorchDataLoader = Config(batch_size=3)
    (first,), _, _ = check_replay(data, 1)
    size = 3 if outer else 2
    assert first["input_ids"].shape == (size, 7)
    if masked:
        assert assistant_targets(first).shape[0] == size
        if not outer:
            assert int(assistant_targets(first).sum()) == 3
        if packed:
            assert "next_assistant_token" not in first
            assert assistant_targets(first).shape == (size, 6)


@pytest.mark.parametrize("key,value", [("min_score", 2), ("skip_samples", 1), ("epoch_tokens", 7),
                                       ("max_seq_len", 8), ("epochs", 3)])
def test_resume_rejects_changed_stream_at_epoch_end(instruction_stream, key, value):
    options = dict(append_eos=True, strip_padding=False, max_seq_len=6, epoch_tokens=6, epochs=2, num_batches=2)

    def make():
        return PackingDataLoader(Repeat(setup_dataloader(instruction_stream)), **options)

    loader = make()
    next(iter(loader))
    state = loader.state_dict()
    assert state["remaining"] == 0
    if key in options:
        options[key] = value
    else:
        instruction_stream.HFDataset[key] = value
    with pytest.raises(ValueError, match="schedule|filters"):
        make().load_state_dict(state)


@pytest.mark.parametrize("change", ["template", "max_seq_len", "pack_length", "mode", "drop_last"])
def test_chat_resume_validates_settings_even_without_epoch_budget(instruction_stream, chat_tokenizer, change):
    opts = dict(max_seq_len=5, append_eos=True, strip_padding=False)
    original = PackingDataLoader(setup_dataloader(instruction_stream), **opts)
    next(iter(original))
    state = original.state_dict()
    if change == "template":
        chat_tokenizer.chat_template += " eos"
    elif change == "pack_length":
        opts["max_seq_len"] = 6
    elif change == "mode":
        opts["append_eos"] = False
    else:
        instruction_stream.Tokenize[change] = 4 if change == "max_seq_len" else True
    with pytest.raises(ValueError, match="tokenization|packing schedule"):
        PackingDataLoader(setup_dataloader(instruction_stream), **opts).load_state_dict(state)


def test_incompatible_shuffle_checkpoint_rejected(sharded_stream):
    sharded_stream.HFDataset.shuffle_buffer_size = 7
    source = HFDataset(**sharded_stream.HFDataset)
    with pytest.raises(ValueError, match="window-shuffled"):
        source.load_state_dict(dict(source.state_dict(), window=None))


def test_resume_checks_source_and_layout(tmp_path, sharded_stream):
    from dataloaders.sources import TokenFile

    path = tmp_path / "ids.pt"
    torch.save(torch.arange(64), path)
    source = TokenFile(path, 4)
    next(iter(source))
    state = source.state_dict()
    for other in (TokenFile(path, 8), TokenFile(path, 4, reserved_tokens=4)):
        with pytest.raises(ValueError, match="layout"):
            other.load_state_dict(state)
    with pytest.raises(ValueError, match="worker layout"):
        Batches(source, num_workers=2).load_state_dict(state)

    original = setup_dataloader(sharded_stream)
    snapshot = original.state_dict()
    sharded_stream.PackingDataLoader.max_seq_len += 1
    with pytest.raises(ValueError, match="packing schedule"):
        setup_dataloader(sharded_stream).load_state_dict(snapshot)


def test_json_resume_checks_files(tmp_path):
    from dataloaders.sources import json_files

    (tmp_path / "one.json").write_text('{"text":"one"}')
    state = json_files(tmp_path).state_dict()
    (tmp_path / "two.json").write_text('{"text":"two"}')
    with pytest.raises(ValueError, match="different dataset"):
        json_files(tmp_path).load_state_dict(state)


@pytest.mark.parametrize("legacy_policy", [True, False, (True, True), (False, False)])
def test_packing_schedule_migration_replays_exactly(reply_source, chat_tokenizer, legacy_policy):
    eos, strip = (legacy_policy, not legacy_policy) if isinstance(legacy_policy, bool) else legacy_policy

    def make(**overrides):
        from dataloaders import TokenizedDataLoader

        tokens = TokenizedDataLoader(reply_source(), chat_tokenizer, "instruction", assistant_only_loss=True)
        settings = dict(append_eos=eos, strip_padding=strip, max_seq_len=8)
        return PackingDataLoader(tokens, **(settings | overrides))

    loader = make()
    iterator = iter(loader)
    next(iterator)
    state = loader.state_dict()
    schedule = state["schedule"]
    assert schedule["append_eos"] is eos and schedule["strip_padding"] is strip
    state["schedule"] = (None, None, None, 1, 8, legacy_policy, (0, False), None, 0, "document_bos", True)
    for change in (dict(append_eos=not eos), dict(strip_padding=not strip)):
        with pytest.raises(ValueError, match="packing schedule"):
            make(**change).load_state_dict(state)
    restored = make()
    restored.load_state_dict(state)
    assert restored.state_dict()["schedule"] == schedule
    expected = list(iterator)
    assert expected
    torch.testing.assert_close(list(restored), expected, rtol=0, atol=0)


def test_inferred_packing_resumes_chat_with_pending_rows(instruction_stream):
    cfg = instruction_stream
    cfg.loaders.append("PackingDataLoader")
    cfg.PackingDataLoader = Config(max_seq_len=6, append_eos=True)
    old = deepcopy(cfg)
    old.Tokenize.full_documents = False
    original = setup_dataloader(old)
    iterator = iter(original)
    next(iterator)
    state = original.state_dict()
    assert state["source"]["pending"]
    restored = setup_dataloader(cfg)
    restored.load_state_dict(state)
    torch.testing.assert_close(list(restored), list(iterator), rtol=0, atol=0)


def test_saved_phi_chain_keeps_tokenizer_special_tokens_on_resume(hf_rows, chat_tokenizer, monkeypatch):
    from tokenizers.processors import TemplateProcessing

    chat_tokenizer.backend_tokenizer.post_processor = TemplateProcessing(
        single="bos $A eos", special_tokens=[("bos", 1), ("eos", 2)])
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: chat_tokenizer)
    hf_rows({"text": ["one", "two", "three"] * 8})
    data = Config(loaders=["HFDataset", "Tokenize", "PackingDataLoader"],
                  HFDataset=Config(path="local", shuffle_buffer_size=0),
                  Tokenize=Config(tokenizer="local", collate_type="text"),
                  PackingDataLoader=Config(max_seq_len=6))
    old = deepcopy(data)
    old.Tokenize.full_documents = False
    original = setup_dataloader(old)
    iterator = iter(original)
    assert next(iterator)["input_ids"].tolist() == [1, 9, 2, 1, 10, 2]
    restored, _ = restore(original, lambda: setup_dataloader(data))
    torch.testing.assert_close(list(restored), list(iterator), rtol=0, atol=0)
