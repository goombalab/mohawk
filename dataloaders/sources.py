"""Hugging Face owns filtering, shuffle, shard placement and worker dispatch."""
import os
from pathlib import Path
from itertools import islice

import datasets
import torch
from datasets.distributed import split_dataset_by_node
from torch.utils.data import IterableDataset, get_worker_info

from utils.config import Config
from utils.distributed import global_rank, world_size


# Preserve the streaming retry policy for long training jobs.
datasets.config.STREAMING_READ_MAX_RETRIES = 1_000_000
datasets.config.STREAMING_READ_RETRY_INTERVAL = 5


class HFDataset(IterableDataset):
    def __init__(self, path, name=None, streaming=False, split="train", skip_samples=0,
                 shuffle_buffer_size=10000, min_score=None, checkpointable=False, **kwargs):
        kwargs = Config(**kwargs).to_dict()
        kwargs.setdefault("cache_dir", os.environ.get("HF_DATASETS_CACHE"))
        self.path, self.name, self.split = path, name, split
        self.layout = dict(streaming=streaming, rank=global_rank, world_size=world_size,
                           data_files=kwargs.get("data_files"), revision=kwargs.get("revision"),
                           data_dir=kwargs.get("data_dir"))
        self.shuffle_buffer_size = shuffle_buffer_size
        self.min_score = min_score
        self.index = self.resume = 0
        splits = datasets.load_dataset(path=path, name=name, streaming=streaming, **kwargs)
        if split == "val" and split not in splits and "validation" in splits:
            self.split = split = "validation"
        source = splits[split]
        if min_score is not None:
            source = source.filter(lambda row: row["score"] >= min_score)
        if streaming and shuffle_buffer_size:
            source = source.shuffle(seed=42, buffer_size=shuffle_buffer_size)
        if skip_samples:
            source = source.skip(skip_samples)
        if world_size > 1:
            source = split_dataset_by_node(source, rank=global_rank, world_size=world_size)
        self.dataset = source
        # HF's filtered cursor can skip eligible rows at shard boundaries.
        # Replay transformed streams from their emitted-row count instead.
        self.native = isinstance(source, datasets.IterableDataset) and not shuffle_buffer_size and min_score is None
        self.initial_state = source.state_dict() if self.native else None
        self.snapshot = None
        self.skip_samples = skip_samples

    def reset_epoch(self):
        self.index = self.resume = 0
        self.snapshot = None

    def __iter__(self):
        source = self.dataset
        worker = get_worker_info()
        # Streaming datasets already dispatch shards to PyTorch workers.
        if worker and isinstance(source, datasets.Dataset):
            if worker.id >= len(source):
                return
            source = source.shard(num_shards=worker.num_workers, index=worker.id)
        self.index, self.resume = self.resume, 0
        if self.native:
            # HF retains the supplied starting state across iterations. Reset
            # it explicitly for every new pass after a mid-epoch resume.
            if self.snapshot is not None:
                source.load_state_dict(self.snapshot)
                self.snapshot = None
                rows = source
            else:
                source.load_state_dict(self.initial_state)
                rows = islice(source, self.index, None) if self.index else source
        elif isinstance(source, datasets.Dataset):
            if self.index >= len(source):
                return
            rows = source.select(range(self.index, len(source))) if self.index else source
        else:
            # Native snapshots omit shuffled examples still in the buffer.
            rows = islice(source, self.index, None)
        for row in rows:
            self.index += 1
            yield row

    def state_dict(self):
        state = dict(path=self.path, name=self.name, split=self.split, index=self.index,
                     buffer_size=self.shuffle_buffer_size, layout=self.layout)
        if self.min_score is not None or self.skip_samples:
            state.update(min_score=self.min_score, skip_samples=self.skip_samples)
        if self.native and self.index and (self.snapshot is not None or not self.resume):
            state["dataset"] = self.snapshot if self.snapshot is not None else self.dataset.state_dict()
        return state

    def load_state_dict(self, state):
        if (state.get("layout", self.layout) != self.layout
                or any(state[key] != getattr(self, key) for key in ("path", "name", "split"))):
            raise ValueError("Checkpoint belongs to a different dataset")
        if self.shuffle_buffer_size and "window" in state:
            raise ValueError("Cannot resume a window-shuffled checkpoint with native streaming shuffle")
        if state.get("buffer_size", state.get("shuffle_buffer_size")) != self.shuffle_buffer_size:
            raise ValueError("Cannot change the shuffle buffer size on resume")
        if state.get("min_score") != self.min_score or state.get("skip_samples", 0) != self.skip_samples:
            raise ValueError("Cannot change dataset filters or skip_samples on resume")
        self.snapshot = state.get("dataset")
        self.index = self.resume = (state["index"] if "index" in state
                                    else state["_index"] - self.skip_samples)


def json_files(data_dir=None, path=None, **kwargs):
    """Use the same streaming and sharding implementation for local JSON."""
    root = Path(data_dir or path)
    files = sorted(str(file) for file in root.glob("*.json"))
    if not files:
        raise ValueError(f"No JSON files found in {root}")
    return HFDataset(path="json", data_files=files, streaming=True, shuffle_buffer_size=0)


def streaming_c4(data_cfg, split="train", **kwargs):
    """Keep existing MosaicML shard directories usable without a hard dependency."""
    from streaming.base.util import clean_stale_shared_memory
    from streaming.text.c4 import StreamingC4

    dataset = StreamingC4(
        epoch_size=None,
        local=data_cfg.data_dir + f"/{split}",
        tokenizer_name=data_cfg.tokenizer,
        group_method="truncate",
        max_seq_len=data_cfg.get("max_seq_len", 256),
        batch_size=data_cfg.get("batch_size", 16),
        shuffle=data_cfg.get("shuffle", True),
        shuffle_seed=data_cfg.get("seed", 42),
        **kwargs,
    )
    clean_stale_shared_memory()
    return dataset


class TokenFile(IterableDataset):
    """Packed local tokens sharded by rank and worker."""
    # One flat prefix is excluded before rank and worker partitioning.
    pre_shard_reservation_key = "path"
    tokenizer = None
    continuous = True

    def __init__(self, path, max_seq_len, reserved_tokens=0, **kwargs):
        super().__init__()
        ids = torch.load(path, weights_only=True, map_location="cpu")
        if ids.dtype != torch.long:
            raise ValueError("Expected int64 token IDs")
        self.layout = (str(Path(path).resolve()), ids.numel(), max_seq_len, reserved_tokens, global_rank, world_size)
        self.modified_ns = Path(path).stat().st_mtime_ns
        self.cursor = 0
        self.max_seq_len = max_seq_len
        ids = ids.flatten()[reserved_tokens * world_size:]
        count = ids.numel() // (max_seq_len * world_size)
        if not count:
            raise ValueError("Need at least one packed int64 sequence per rank")
        self.rows = ids[:count * world_size * max_seq_len].view(-1, max_seq_len)[global_rank::world_size]

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        rows = self.rows if worker is None else self.rows[worker.id::worker.num_workers]
        if not len(rows):
            raise ValueError("Need at least one packed sequence per worker")
        while self.cursor < len(rows):
            self.cursor += 1
            yield rows[self.cursor - 1]
        self.cursor = 0

    def state_dict(self):
        return {"cursor": self.cursor, "layout": self.layout, "modified_ns": self.modified_ns}

    def load_state_dict(self, state):
        if state.get("layout") != self.layout or state.get("modified_ns", self.modified_ns) != self.modified_ns:
            raise ValueError("Token file or sharding layout differs from checkpoint")
        self.cursor = state["cursor"]
