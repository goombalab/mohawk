"""Keep the source cursor for one process and TorchData snapshots for workers."""

from functools import partial

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, IterableDataset
from torchdata.stateful_dataloader import StatefulDataLoader


def supports_checkpoints(stream):
    return getattr(stream, "checkpointable", hasattr(stream, "state_dict"))


def restore_pending(state, assistant_only_loss):
    pending = state["pending"].copy()
    if any((isinstance(row, dict) and "assistant_masks" in row) != assistant_only_loss for row in pending):
        raise ValueError("Cannot change assistant_only_loss on buffered checkpoint resume")
    return pending


class Stream(IterableDataset):
    """A lazy transform. Only the outer loader owns batching and workers."""

    def __init__(self, iterable, transform=None, max_seq_len=None, aggregation_size=None, **kwargs):
        if aggregation_size is not None and aggregation_size < 1:
            raise ValueError("aggregation_size must be positive")
        self.buffered = aggregation_size is not None
        self.pending = []
        self.iterable = iterable
        self.transform = transform
        self.chat = getattr(iterable, "chat", False)
        self.variable_length = getattr(iterable, "variable_length", self.chat)
        self.tokenizer = getattr(iterable, "tokenizer", None)
        self.max_seq_len = max_seq_len or getattr(iterable, "max_seq_len", None)
        self.batch_size = getattr(iterable, "batch_size", None)
        self.checkpointable = supports_checkpoints(iterable)
        self.assistant_only_loss = getattr(iterable, "assistant_only_loss", False)

    def __iter__(self):
        while self.pending:
            yield self.pending.pop()
        yield from (map(self.transform, self.iterable) if self.transform else self.iterable)

    def state_dict(self):
        if not self.checkpointable:
            raise NotImplementedError("Source does not support checkpointing")
        state = self.iterable.state_dict()
        if self.buffered:
            return dict(source=state, pending=self.pending.copy())
        return state

    def load_state_dict(self, state):
        if self.buffered:
            self.pending = restore_pending(state, self.assistant_only_loss)
            state = state["source"]
        self.iterable.load_state_dict(state)

    def reset_epoch(self):
        if self.buffered:
            self.pending.clear()
        reset = getattr(self.iterable, "reset_epoch", None)
        if reset is not None:
            reset()

    def close(self):
        close = getattr(self.iterable, "close", None)
        if close:
            close()


# Old YAML and snapshots can contain a partially consumed aggregation buffer.
# New data goes directly through the stream to TorchData's worker prefetch.
ReadAhead = partial(Stream, aggregation_size=10000)


def with_masks(sample):
    """Record real tokens before padding, even when the tokenizer pads with EOS."""
    row = dict(sample) if isinstance(sample, dict) else {"input_ids": sample}
    for key in list(row):
        if key.endswith("_ids") and key != "position_ids":
            mask = "attention_mask" if key == "input_ids" else key.replace("_ids", "_mask")
            if mask not in row:
                row[mask] = torch.ones_like(row[key], dtype=torch.bool)
    return row


def collate_rows(samples, pad_id=0, max_length=None):
    """Collate independent examples, keeping scalar boundary labels scalar."""
    if isinstance(samples[0], dict) and "next_assistant_token" in samples[0]:
        return torch.utils.data.default_collate(samples)

    def padded(rows, value):
        sequences = [seq[:max_length] for row in rows for seq in torch.atleast_2d(row)]
        if value is None:
            # Fixed-width synthetic data may have no padding token.
            return torch.stack(sequences)
        return pad_sequence(sequences, batch_first=True, padding_value=value)

    rows = [with_masks(sample) for sample in samples]
    return {key: padded((row[key] for row in rows),
                        pad_id if key.endswith("_ids") and key != "position_ids" else 0)
            for key in rows[0]}


class Batches(Stream):
    """Keep the single-process checkpoint format and snapshot worker prefetch."""

    def __init__(self, iterable, batch_size=1, num_workers=0, prefetch_factor=None, **kwargs):
        super().__init__(iterable)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.worker_snapshots = num_workers > 0 and self.checkpointable
        if (self.variable_length or self.assistant_only_loss) and batch_size is not None:
            pad_id = getattr(self.tokenizer, "pad_token_id", None)
            kwargs.setdefault("collate_fn", partial(collate_rows, pad_id=pad_id, max_length=self.max_seq_len))
        # Recreating an iterator on resume must not advance model dropout RNG.
        kwargs.setdefault("generator", torch.Generator().manual_seed(torch.initial_seed()))
        self.options = dict(batch_size=batch_size, num_workers=num_workers,
                            prefetch_factor=prefetch_factor, **kwargs)
        self.loader = None
        self.snapshot = None
        self.last_state = None

    def state_dict(self):
        if not self.worker_snapshots:
            return super().state_dict()
        return self.loader.state_dict() if self.loader is not None else self.snapshot or self.last_state or {}

    def load_state_dict(self, state):
        if self.worker_snapshots:
            self.snapshot = state
        else:
            super().load_state_dict(state)

    def __iter__(self):
        cls = StatefulDataLoader if self.worker_snapshots else DataLoader
        loader = cls(self.iterable, **self.options)
        if self.snapshot:
            loader.load_state_dict(self.snapshot)
            self.snapshot = None
        self.loader = loader
        try:
            for batch in loader:
                yield {"input_ids": batch} if isinstance(batch, torch.Tensor) else batch
        finally:
            # Release TorchData's iterator and its workers through public lifetimes.
            if self.worker_snapshots:
                self.last_state = loader.state_dict()
            self.loader = None
