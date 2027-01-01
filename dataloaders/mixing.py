"""Compose tokenized streams. Ratios count emitted items, not raw documents."""
from bisect import bisect_right
from itertools import accumulate
from math import inf

import torch
from torch.utils.data import IterableDataset

from utils.config import Config, load_config
from .checkpointing import Stream, restore_pending, supports_checkpoints
from .collators import collate_rows, with_masks


class Rotation:
    """Source order and per-source counts for the same prefix of a weighted cycle."""

    def __init__(self, size, ratio=None):
        self.ratio = [1] * size if ratio is None else ratio
        if (len(self.ratio) != size or not any(self.ratio)
                or any(type(n) is not int or n < 0 for n in self.ratio)):
            raise ValueError("Expected nonnegative integer ratios, one per source")
        self.ends = list(accumulate(self.ratio))
        self.period = self.ends[-1]

    def source(self, index):
        return bisect_right(self.ends, index % self.period)

    def shares(self, counts):
        for width, end in zip(self.ratio, self.ends):
            share = []
            for count in counts:
                cycles, tail = divmod(count, self.period)
                share.append(cycles * width + max(0, min(tail, end) - (end - width)))
            yield share


def _text_targets(sample):
    """In a chat mixture, every real text token is an eligible target."""
    row = with_masks(sample)
    row["assistant_masks"] = row["attention_mask"].bool()
    return row


class Mixture(IterableDataset):
    def __init__(self, train_data_configs, **kwargs):
        from dataloaders import setup_dataloader

        self.loaders = [setup_dataloader(item.TrainDataConfig) for item in train_data_configs]
        if not self.loaders:
            raise ValueError("A mixture needs at least one source")
        first = self.loaders[0]
        self.chat = any(getattr(loader, "chat", False) for loader in self.loaders)
        self.variable_length = any(getattr(loader, "variable_length", False) for loader in self.loaders)
        self.tokenizer = getattr(first, "tokenizer", None)
        self.max_seq_len = getattr(first, "max_seq_len", None)
        self.batch_size = getattr(first, "batch_size", None)
        self.checkpointable = all(map(supports_checkpoints, self.loaders))
        self.assistant_only_loss = any(getattr(loader, "assistant_only_loss", False) for loader in self.loaders)
        for i, loader in enumerate(self.loaders):
            if self.assistant_only_loss and not getattr(loader, "assistant_only_loss", False):
                if getattr(loader, "chat", False):
                    raise ValueError("Chat sources must agree on assistant_only_loss")
                self.loaders[i] = Stream(loader, transform=_text_targets)
            if getattr(getattr(loader, "tokenizer", None), "name_or_path", None) != getattr(self.tokenizer, "name_or_path", None):
                raise ValueError("Mixture tokenizers must match")
            if getattr(loader, "max_seq_len", None) != self.max_seq_len:
                raise ValueError("Mixture sequence lengths must match")

    def state_dict(self):
        return {f"loader_{i}": loader.state_dict() for i, loader in enumerate(self.loaders)}

    def load_state_dict(self, state):
        for i, loader in enumerate(self.loaders):
            loader.load_state_dict(state[f"loader_{i}"])

    def reset_epoch(self):
        for loader in self.loaders:
            reset = getattr(loader, "reset_epoch", None)
            if reset is not None:
                reset()

    def close(self):
        for loader in self.loaders:
            close = getattr(loader, "close", None)
            if close:
                close()


class RoundRobinLoader(Mixture):
    """Deterministic weighted round robin with an exact checkpoint position."""

    def __init__(self, train_data_configs, ratio=None, **kwargs):
        super().__init__(train_data_configs)
        self.rotation = Rotation(len(self.loaders), ratio)

        self.index = -1

    def reset_epoch(self):
        super().reset_epoch()
        self.index = -1

    def __iter__(self):
        streams = list(map(iter, self.loaders))
        while True:
            self.index = (self.index + 1) % self.rotation.period
            try:
                yield next(streams[self.rotation.source(self.index)])
            except StopIteration:
                return

    def state_dict(self):
        return dict(super().state_dict(), _idx=self.index, ratio=self.rotation.ratio)

    def load_state_dict(self, state):
        if state["ratio"] != self.rotation.ratio:
            raise ValueError("Cannot change mixture ratios on resume")
        super().load_state_dict(state)
        self.index = state["_idx"]


class SequentialLoader(Mixture):
    """Visit each source in order, optionally switching after a sample budget."""

    def __init__(self, train_data_configs, max_samples=inf, **kwargs):
        super().__init__(train_data_configs)
        if max_samples <= 0:
            raise ValueError("max_samples must be positive")
        self.limit = max_samples
        self.index = self.seen = 0
        self.exhausted = set()

    def reset_epoch(self):
        super().reset_epoch()
        self.index = self.seen = 0
        self.exhausted.clear()

    def __iter__(self):
        streams = list(map(iter, self.loaders))
        while len(self.exhausted) < len(streams):
            if self.index not in self.exhausted:
                while self.seen < self.limit:
                    try:
                        sample = next(streams[self.index])
                    except StopIteration:
                        self.exhausted.add(self.index)
                        break
                    self.seen += 1
                    yield sample
            self.index = (self.index + 1) % len(streams)
            self.seen = 0
        self.exhausted.clear()
        self.index = 0

    def state_dict(self):
        return dict(super().state_dict(), index=self.index, seen=self.seen, limit=self.limit, exhausted=sorted(self.exhausted))

    def load_state_dict(self, state):
        super().load_state_dict(state)
        if state.get("limit", self.limit) != self.limit:
            raise ValueError("Cannot change max_samples on resume")
        self.index, self.seen = state["index"], state["seen"]
        self.exhausted = set(state["exhausted"])


class ShuffleLoader(Mixture):
    """
    This class is used to shuffle the samples from multiple dataloaders.
    """
    def __init__(self, data_cfg, unbatched=False, **kwargs):
        configs = [Config(TrainDataConfig=data) for data in self.sources(data_cfg)]
        super().__init__(configs)
        self.unbatched = unbatched
        self.batch_size = 1 if unbatched else data_cfg.batch_size
        self.pending = []
        self.rng = torch.Generator().manual_seed(data_cfg.get("seed", torch.initial_seed()))
        self.max_seq_len = data_cfg.get("max_seq_len", self.max_seq_len)

    def reset_epoch(self):
        super().reset_epoch()
        self.pending.clear()

    @classmethod
    def sources(cls, data_cfg):
        for path in data_cfg.loaders:
            data = cls._get_train_data_config(load_config(path), path)
            for key, value in data_cfg.items():
                if key not in ("loader", "loaders", "dataset_type") and key in data:
                    data[key] = value
            yield data

    @staticmethod
    def _get_train_data_config(config, path):
        if hasattr(config, "TrainDataConfig"):
            return config.TrainDataConfig
        if hasattr(config, "TrainConfig") and hasattr(config.TrainConfig, "DataConfig"):
            return config.TrainConfig.DataConfig
        raise ValueError(
            f"ShuffleLoader source config {path} must define TrainDataConfig "
            "or legacy TrainConfig.DataConfig."
        )

    def __iter__(self):
        streams = zip(*self.loaders)
        while True:
            if not self.pending:
                samples = next(streams, None)
                if samples is None:
                    return
                rows = []
                for sample in samples:
                    ids = sample["input_ids"] if isinstance(sample, dict) else sample
                    if ids.ndim == 1:
                        rows.append(sample)
                    elif isinstance(sample, dict):
                        rows.extend({k: v[i] for k, v in sample.items()} for i in range(len(ids)))
                    else:
                        rows.extend(sample)
                order = torch.randperm(len(rows), generator=self.rng)
                for indices in order.split(self.batch_size):
                    group = [rows[i] for i in indices.tolist()]
                    if self.unbatched:
                        batch = group[0]
                    elif self.tokenizer is not None or isinstance(group[0], dict):
                        batch = collate_rows(group, getattr(self.tokenizer, "pad_token_id", 0), self.max_seq_len)
                    else:
                        batch = torch.utils.data.default_collate(group)
                    self.pending.append(batch)
            yield self.pending.pop()

    def state_dict(self):
        return dict(super().state_dict(), pending=self.pending.copy(), rng=self.rng.get_state(),
                    batching=(self.batch_size, self.unbatched))

    def load_state_dict(self, state):
        if "batching" in state and state["batching"] != (self.batch_size, self.unbatched):
            raise ValueError("Cannot change shuffle batching on resume")
        super().load_state_dict(state)
        self.pending = restore_pending(state, self.assistant_only_loss)
        self.rng.set_state(state["rng"])
