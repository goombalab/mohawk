"""Token budgets, epoch boundaries and continuous or BOS-delimited packing."""
import torch
import torch.nn.functional as F

from utils.logging import logger
from .checkpointing import Stream


class Repeat(Stream):
    def __init__(self, iterable, **kwargs):
        super().__init__(iterable, **kwargs)
        self.cycle = 0
        self.resuming = False

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.resuming = True

    def reset_epoch(self):
        super().reset_epoch()
        self.resuming = False
        self.cycle = 0

    def __iter__(self):
        # A checkpoint can fall exactly after the last item of an epoch.
        resuming, self.resuming = self.resuming, False
        while True:
            seen = False
            for sample in self.iterable:
                seen = True
                yield sample
            if not seen and not resuming:
                raise ValueError("Cannot cycle an empty data source")
            self.cycle += 1
            resuming = False


class PackingDataLoader(Stream):
    """Pack continuous token streams or legacy BOS-delimited sequences."""

    def __init__(self, iterable, max_seq_len=2048, continuous=False, epoch_tokens=None,
                 reserved_tokens=0, reserve_before_workers=False, epochs=None, num_batches=None,
                 worker_batch_size=1, worker_blocks=None, block_offset=0, **kwargs):
        super().__init__(iterable, **kwargs)
        if epoch_tokens is not None and epoch_tokens <= 0:
            raise ValueError("epoch_tokens must be positive")
        if max_seq_len < (2 if self.assistant_only_loss else 1):
            raise ValueError("Pack length must allow a context token and a target for chat loss")
        self.variable_length = False
        self.reset_positions = not continuous or self.assistant_only_loss or self.chat
        self.epoch_index = 0
        self.epochs = epochs
        self.num_batches = num_batches
        self.worker_batch_size = worker_batch_size
        self.worker_blocks = worker_blocks
        self.block_offset = block_offset
        self.block_index = 0
        if num_batches is not None and not (num_batches > 0 and epochs and epoch_tokens and worker_batch_size > 0):
            raise ValueError("Exact packing needs positive epoch and batch budgets")
        self.epoch_tokens = epoch_tokens
        self.remaining = epoch_tokens
        self.reservation = (reserved_tokens, reserve_before_workers)
        self.reserved_tokens = reserved_tokens
        self.skip = None
        self.pending = torch.empty(0, dtype=torch.long)
        self.pending_mask = torch.empty(0, dtype=torch.bool)
        self.continuous = continuous
        self.max_seq_len = max_seq_len
        self.bos_token = iterable.tokenizer.bos_token_id
        self.eos_token = iterable.tokenizer.eos_token_id
        self.pad_token = iterable.tokenizer.pad_token_id
        if self.bos_token is None:
            logger.warning("[PackingDataLoader] BOS token is not set. Using PAD token as BOS token.")
            self.bos_token = self.pad_token

        self.queued = []
        self.held_out = {}
        if reserve_before_workers and reserved_tokens:
            # Different worker counts change HF shuffle order. Match exact
            # tokenized documents, retaining any suffix outside validation.
            remaining = reserved_tokens
            for ids, _ in self._tokenized_documents():
                key = ids.numpy().tobytes()
                self.held_out[key] = max(self.held_out.get(key, 0), min(remaining, len(ids)))
                remaining -= len(ids)
                if remaining <= 0:
                    break
            self.reserved_tokens = 0
            self.queued.clear()
            super().reset_epoch()

    def _tokens(self):
        source = iter(self.iterable)
        while True:
            if not self.queued:
                sample = next(source, None)
                if sample is None:
                    return
                self.queued = list(self._rows(sample))
                self.queued.reverse()
            while self.queued:
                yield self.queued.pop()

    def _rows(self, sample):
        row = torch.as_tensor(sample["input_ids"] if isinstance(sample, dict) else sample)
        if not row.numel():
            return
        rows = row.reshape(-1, row.shape[-1])
        masks = sample["assistant_masks"].reshape_as(rows) if self.assistant_only_loss else None
        attention = sample.get("attention_mask") if isinstance(sample, dict) else None
        for i, ids in enumerate(rows):
            mask = masks[i] if masks is not None else None
            if attention is not None:
                keep = attention.reshape_as(rows)[i].bool()
            elif not self.continuous and self.pad_token not in (None, self.eos_token):
                keep = ids != self.pad_token
            else:
                yield ids, mask
                continue
            yield ids[keep], None if mask is None else mask[keep]

    def _legacy_documents(self):
        for ids, mask in self._tokens():
            if not len(ids) or ids[0] != self.bos_token:
                ids = F.pad(ids, (1, 0), value=self.bos_token)
                if mask is not None:
                    mask = F.pad(mask, (1, 0))
            if self.pad_token == self.eos_token and self.eos_token is not None and ids[-1] != self.eos_token:
                ids = F.pad(ids, (0, 1), value=self.eos_token)
                if mask is not None:
                    mask = F.pad(mask, (0, 1))
            yield ids, mask

    def _worker_budget(self):
        worker = torch.utils.data.get_worker_info()
        workers, index = (worker.num_workers, worker.id) if worker else (1, 0)
        if self.num_batches is None:
            if self.epoch_tokens is None:
                return (None,), None
            share, extra = divmod(self.epoch_tokens, workers)
            if not share:
                raise ValueError("Epoch budget must cover all workers")
            return (share + int(index < extra),), None

        # Split cumulative tokens, not a rounded per-epoch quota multiplied
        # by epochs. This rotates the remainder without overflowing a worker.
        counts = self.worker_blocks
        if counts is None:
            rounds, extra = divmod(self.num_batches, workers)
            counts = [(rounds + int(i < extra)) * self.worker_batch_size for i in range(workers)]
        if len(counts) != workers:
            raise ValueError("Mixture budget requires the configured worker count")
        first = self.block_offset + sum(counts[:index])
        count = counts[index]
        total = self.num_batches * self.worker_batch_size

        def cumulative(epoch):
            tokens = epoch * self.epoch_tokens
            if self.epoch_tokens < total:
                # When an epoch is shorter than the number of blocks, rotate
                # whole tokens so a worker's cumulative count never decreases.
                rounds, tail = divmod(tokens, total)
                return rounds * count + min(count, max(0, tail - first))
            return tokens * (first + count) // total - tokens * first // total

        budgets = tuple(cumulative(i + 1) - cumulative(i) for i in range(self.epochs))
        return budgets, count

    def __iter__(self):
        budgets, blocks = self._worker_budget()
        if blocks == 0:
            return
        documents = self._documents(budgets)
        total = sum(budgets) if blocks else None
        length = self.max_seq_len
        while True:
            limit = length
            if blocks:
                # Spread the partial final batch over the phase so that no
                # optimizer update consists entirely of synthetic padding.
                i = self.block_index
                limit = (i + 1) * total // blocks - i * total // blocks
                if not 0 <= limit <= length:
                    raise ValueError("Token budget incompatible with worker layout")
                self.block_index = (i + 1) % blocks
            # Fill each block once. Only the unfinished document survives a yield.
            ids = torch.empty(length, dtype=torch.long)
            masks = torch.zeros(length, dtype=torch.bool) if self.assistant_only_loss else None
            positions = torch.empty_like(ids) if self.reset_positions else None
            used = 0
            while used < limit:
                if not self.pending.numel():
                    document = next(documents, None)
                    if document is None:
                        break
                    self.pending, self.pending_mask = document
                count = min(limit - used, len(self.pending))
                dest = slice(used, used + count)
                ids[dest] = self.pending[:count]
                if positions is not None:
                    positions[dest] = torch.arange(count)
                if masks is not None:
                    masks[dest] = self.pending_mask[:count]
                    self.pending_mask = self.pending_mask[count:]
                self.pending = self.pending[count:]
                used = dest.stop
            if used < length:
                if used < limit and (masks is None or not masks[1:used].any()):
                    return
                ids[used:] = self.pad_token if self.pad_token is not None else 0
                if positions is not None:
                    positions[used:] = 0
            batch = {"input_ids": ids}
            if positions is not None:
                batch["position_ids"] = positions
            if positions is not None or blocks:
                batch["attention_mask"] = torch.arange(length) < used
            if masks is not None:
                batch["assistant_masks"] = masks
                # The last logit can predict the next token in this document.
                # Do not replay context or charge it to the epoch twice.
                batch["next_assistant_token"] = (
                    self.pending[0].clone() if len(self.pending) and self.pending_mask[0]
                    else ids.new_tensor(-100)
                )
            yield batch
            if used < limit:
                return

    def state_dict(self):
        state = {"source": super().state_dict(), "pending": self.pending.clone(),
                 "remaining": self.remaining, "skip": self.skip}
        if self.num_batches is not None:
            state.update(block_index=self.block_index, epoch_index=self.epoch_index)
        if self.epoch_tokens is not None or self.chat or self.reserved_tokens or self.held_out:
            state["schedule"] = self._schedule()
        if self.queued and self.remaining != 0:
            state["queued"] = self.queued.copy()
        if self.assistant_only_loss:
            state["pending_mask"] = self.pending_mask.clone()
        return state

    def _schedule(self):
        return (self.epoch_tokens, self.epochs, self.num_batches, self.worker_batch_size,
                self.max_seq_len, self.continuous, self.reservation, self.worker_blocks, self.block_offset)

    def load_state_dict(self, state):
        if "schedule" in state:
            if tuple(state["schedule"]) != self._schedule():
                raise ValueError("Cannot change packing schedule on resume")
        elif self.epoch_tokens is not None or state.get("remaining") is not None:
            raise ValueError("Checkpoint lacks a compatible packing schedule")
        if not self.continuous and "pending" not in state and not self.assistant_only_loss:
            return super().load_state_dict(state)
        if self.assistant_only_loss != ("pending_mask" in state):
            raise ValueError("Cannot change assistant_only_loss on packed checkpoint resume")
        self.block_index = state.get("block_index", 0)
        self.epoch_index = state.get("epoch_index", 0)
        self.queued = state.get("queued", []).copy()
        self.pending = state["pending"]
        if self.assistant_only_loss:
            self.pending_mask = state["pending_mask"]
            if self.pending_mask.shape != self.pending.shape:
                raise ValueError("Checkpoint assistant mask does not match pending tokens")
        self.remaining, self.skip = state["remaining"], state["skip"]
        super().load_state_dict(state["source"])

    def _tokenized_documents(self):
        for ids, mask in self._tokens():
            if not ids.numel():
                continue
            if self.eos_token is not None and ids[-1] != self.eos_token:
                ids = torch.cat((ids, ids.new_tensor([self.eos_token])))
                if mask is not None:
                    mask = F.pad(mask, (0, 1))
            yield ids, mask

    def _documents(self, budgets):
        worker = torch.utils.data.get_worker_info()
        # The held-out batch is produced by the first worker on each rank.
        reserved = 0 if worker and worker.id else self.reserved_tokens
        if self.skip is None:
            self.remaining = budgets[self.epoch_index]
            self.skip = reserved
        cycle = getattr(self.iterable, "cycle", 0)
        emitted = False
        while True:
            while self.remaining == 0:
                # A restored cursor may still be deferred if queued rows
                # completed the epoch before the first underlying read.
                super().reset_epoch()
                self.queued.clear()
                self.epoch_index = (self.epoch_index + 1) % len(budgets)
                self.remaining = budgets[self.epoch_index]
                cycle = getattr(self.iterable, "cycle", 0)
                self.skip = reserved
                emitted = False
            documents = self._tokenized_documents() if self.continuous else self._legacy_documents()
            for ids, mask in documents:
                start = self.held_out.get(ids.numpy().tobytes(), 0) if self.held_out else 0
                if (reserved or self.held_out) and getattr(self.iterable, "cycle", 0) != cycle:
                    if cycle and not emitted:
                        raise ValueError("Validation prefix leaves no training tokens")
                    cycle = self.iterable.cycle
                    emitted = False
                    self.skip = reserved
                if self.skip:
                    count = min(self.skip, ids.numel() - start)
                    self.skip -= count
                    start += count
                if start == ids.numel():
                    continue
                emitted = True
                end = None if self.remaining is None else start + self.remaining
                ids = ids[start:end]
                if self.remaining is not None:
                    self.remaining -= ids.numel()
                yield ids, None if mask is None else mask[start:end]
                if self.remaining == 0:
                    break
            else:
                return
