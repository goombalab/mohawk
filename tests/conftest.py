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


@pytest.fixture
def streams(monkeypatch):
    import datasets
    import torch
    from transformers import AutoTokenizer
    from dataloaders import setup_dataloader
    from utils.config import load_config

    def load(source, subset):
        if source == "HuggingFaceTB/finemath":
            assert subset == "finemath-4plus"
            return datasets.Dataset.from_dict({"text": ["9"]})
        if source == "teknium/OpenHermes-2.5":
            return datasets.Dataset.from_dict({"conversations": [
                [{"from": "human", "value": "Q"}, {"from": "gpt", "value": "A"}],
            ]})
        return datasets.Dataset.from_dict({"text": ["1", "2", "3", "4"], "score": [3.99, 4.0, 4.2, 2.0]})

    class Tokenizer:
        name_or_path = "test"
        eos_token_id = pad_token_id = 0
        bos_token_id = 1
        special_tokens_map = {"pad_token": "pad"}

        def apply_chat_template(self, conversation, **kwargs):
            assert not kwargs["truncation"]
            assert conversation == [[{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]]
            return torch.tensor([[5, 6]])

        def __call__(self, texts, **kwargs):
            assert not kwargs["add_special_tokens"] and not kwargs["truncation"]
            return {"input_ids": torch.tensor([[int(text)] for text in texts])}

    def dataset(path, name, streaming, **kwargs):
        assert streaming
        return {"train": load(path, name).to_iterable_dataset()}

    monkeypatch.setattr(datasets, "load_dataset", dataset)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())

    def batches(name, length, epoch_tokens=None):
        cfg = load_config(f"configs/data/{name}.yaml", {"TeacherConfig.dir": "test"}).TrainDataConfig
        sources = ([item.TrainDataConfig for item in cfg.RoundRobinLoader.train_data_configs]
                   if "RoundRobinLoader" in cfg else [cfg])
        for source in sources:
            source.HFDataset.shuffle_buffer_size = 0
            source.PackingDataLoader.max_seq_len = length
            source.PackingDataLoader.epoch_tokens = epoch_tokens
        return (batch["input_ids"] for batch in setup_dataloader(cfg))

    return batches


@pytest.fixture
def sharded_stream(monkeypatch, streams):
    import datasets
    from utils.config import load_config

    rows = datasets.Dataset.from_dict({"text": [str(i) for i in range(1, 101)]})
    monkeypatch.setattr(datasets, "load_dataset", lambda **kw: {"train": rows.to_iterable_dataset(num_shards=2)})
    data = load_config("configs/data/c4_packed.yaml", {"TeacherConfig.dir": "test"}).TrainDataConfig
    data.HFDataset.shuffle_buffer_size = 0
    data.PackingDataLoader.max_seq_len = 4
    return data


@pytest.fixture
def chat_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    words = ["unknown", "bos", "eos", "pad", "system", "user", "assistant",
             "rules", "same", "one", "two", "three"]
    backend = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token="unknown"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="bos", eos_token="eos",
                                       pad_token="pad", unk_token="unknown", model_max_length=128)
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m.role + ' ' }}{{ m.content | trim }}{{ ' eos ' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ 'assistant ' }}{% endif %}"
    )
    return tokenizer


@pytest.fixture
def instruction_stream(monkeypatch, chat_tokenizer):
    import datasets
    from transformers import AutoTokenizer
    from utils.config import Config

    rows = datasets.Dataset.from_dict(dict(
        instruction=["one"] * 18, output=["one", "two three", "three", "two", "one two three", "one"] * 3,
        score=[1, 2, 3] * 6,
    ))
    monkeypatch.setattr(datasets, "load_dataset", lambda **kw: {"train": rows.to_iterable_dataset(num_shards=3)})
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: chat_tokenizer)
    return Config(loaders=["HFDataset", "Tokenize"],
                  HFDataset=Config(path="local", streaming=True, shuffle_buffer_size=0),
                  Tokenize=Config(tokenizer="fixture", collate_type="instruction",
                                  assistant_only_loss=True, batch_size=2))
