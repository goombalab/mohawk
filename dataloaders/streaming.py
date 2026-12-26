"""Stream and pack tokenized documents into rank-sharded training batches."""
import itertools

import torch


def documents(name, tokenizer, rank, world_size):
    from datasets import load_dataset
    from datasets.distributed import split_dataset_by_node

    sources = {
        "fineweb": ("HuggingFaceFW/fineweb-edu", "default"),
        "fineweb_edu_4plus": ("HuggingFaceFW/fineweb-edu", "default"),
        "math": ("HuggingFaceTB/finemath", "finemath-4plus"),
        "c4": ("allenai/c4", "en"),
        "hermes": ("teknium/OpenHermes-2.5", None),
    }
    dataset = load_dataset(*sources[name], split="train", streaming=True)
    dataset = split_dataset_by_node(dataset, rank=rank, world_size=world_size)
    while True:
        seen = False
        for row in dataset:
            if name == "fineweb_edu_4plus" and row["score"] < 4.0:
                continue
            if name == "hermes":
                roles = {"human": "user", "gpt": "assistant"}
                turns = [{"role": roles.get(t["from"], t["from"]), "content": t["value"]}
                         for t in row["conversations"]]
                ids = tokenizer.apply_chat_template(turns, tokenize=True)
            else:
                ids = tokenizer.encode(row["text"], add_special_tokens=False)
            if ids:
                seen = True
                yield ids + [tokenizer.eos_token_id]
        if not seen:
            raise ValueError(f"No documents in {name} for rank {rank}")


def packed_tokens(name, tokenizer, rank, world_size):
    if name == "fineweb_finemath":
        # Equal token counts even when document lengths differ.
        streams = [packed_tokens(source, tokenizer, rank, world_size)
                   for source in ("fineweb", "math")]
        while True:
            for stream in streams:
                yield from itertools.islice(stream, 2048)
    else:
        yield from itertools.chain.from_iterable(documents(name, tokenizer, rank, world_size))


def batches(stage, tokenizer, rank, world_size, batch_size, token_file=None, reserved_tokens=0):
    size = batch_size * stage.max_seq_len
    if token_file:
        ids = torch.load(token_file, map_location="cpu", weights_only=True).flatten()
        ids = ids[reserved_tokens * world_size:]
        if ids.dtype != torch.long or ids.numel() < size * world_size:
            raise ValueError("Local tokens must be int64 with at least one global microbatch")
        usable = (ids.numel() // (size * world_size)) * size * world_size
        while True:
            yield from ids[:usable].view(-1, world_size, batch_size, stage.max_seq_len)[:, rank]
    else:
        epochs = stage.get("epochs", 1)
        if epochs <= 0 or stage.n_tokens % (epochs * world_size):
            raise ValueError("Epoch token budget must split evenly across ranks")
        # Restart the same rank's shard at each epoch. Carry a partial pack
        # across the boundary so only the final optimizer step is rounded down.
        budget = stage.n_tokens // (epochs * world_size)
        stream = itertools.chain.from_iterable(
            itertools.islice(packed_tokens(stage.data, tokenizer, rank, world_size), reserved_tokens, reserved_tokens + budget)
            for _ in range(epochs)
        )
        for _ in range(stage.n_tokens // (size * world_size)):
            yield torch.tensor(list(itertools.islice(stream, size))).view(batch_size, -1)
