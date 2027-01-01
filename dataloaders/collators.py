"""Normalize supported dataset schemas at the tokenizer boundary."""
import re
from functools import partial
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from utils.tokenizer import get_tokenizer
from .checkpointing import Stream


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


def _first(row, *keys):
    return next((row[key] for key in keys if key in row), None)


def _conversation(row, add_generation_prompt):
    roles = {"system": "system", "human": "user", "user": "user", "gpt": "assistant",
             "assistant": "assistant", "bot": "assistant", "agent": "assistant"}
    messages = []
    prompt = _first(row, "prompt", "instruction")
    if add_generation_prompt and prompt is not None:
        messages.append({"role": "system", "content": prompt})
    for turn in _first(row, "conversations", "messages", "text"):
        messages.append({"role": roles[_first(turn, "from", "role")],
                         "content": _first(turn, "content", "value")})
    return messages


def _instruction(row):
    context = _first(row, "context", "input", "query", "problem") or ""
    response = _first(row, "response", "output", "generated_solution", "solution")
    return row.get("instruction", "") + context, response


def _preference(row, tokenizer, template):
    prompt = _first(row, "prompt", "input", "query", "context", "instruction")
    replies = [_first(row, "chosen", "preferred", "response", "output"),
               _first(row, "rejected", "dispreferred")]
    history = prompt if isinstance(prompt, list) else None
    for index, turns in enumerate(replies):
        if not isinstance(turns, list):
            continue
        if not turns or turns[-1].get("role") != "assistant":
            raise ValueError("Preference conversations must end in an assistant reply")
        if len(turns) > 1:
            if history is not None and turns[:-1] != history:
                raise ValueError("Preference conversations must have the same history")
            history = turns[:-1]
        replies[index] = turns[-1]["content"]
    if history:
        if len(history) == 1 and history[0]["role"] == "user" and not isinstance(prompt, list):
            prompt = prompt or history[0]["content"]
        else:
            prompt = tokenizer.apply_chat_template(history, tokenize=False, chat_template=template,
                                                   add_generation_prompt=True)
            bos = getattr(tokenizer, "bos_token", None)
            if bos and prompt.startswith(bos):
                prompt = prompt[len(bos):]
    if not prompt or not all(replies):
        raise ValueError("Preference data requires a prompt, chosen response and rejected response")
    return prompt, *replies


def _assistant_batch(tokenizer, conversations, template, add_generation_prompt, options):
    """Return a target-aligned mask. Only the loss applies the causal shift."""
    template = tokenizer.get_chat_template(template)
    render = partial(tokenizer.apply_chat_template, chat_template=template,
                     add_generation_prompt=add_generation_prompt)
    if not tokenizer.is_fast:
        raise ValueError("assistant_only_loss requires a fast tokenizer for character offsets")
    if re.search(r"{%[-+]?\s*generation\b", template):
        # HF's char_to_token on whitespace can return None, which extends
        # the generated span through subsequent turns or drops later replies.
        from transformers.utils.chat_template_utils import render_jinja_template

        texts, spans = render_jinja_template(
            conversations, chat_template=template, add_generation_prompt=add_generation_prompt,
            return_assistant_tokens_mask=True, **tokenizer.special_tokens_map,
        )
    else:
        texts = render(conversations, tokenize=False)
        spans = _content_spans(conversations, texts, render)

    encoded = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True,
                        **dict(options, return_attention_mask=True))
    masks = torch.zeros_like(encoded["input_ids"], dtype=torch.bool)
    for text, intervals, offsets, mask in zip(texts, spans, encoded["offset_mapping"], masks, strict=True):
        for start, end in intervals:
            if start < end:
                # A token crossing a role boundary cannot be supervised in
                # part. Allow adjacent whitespace (common with byte BPE).
                overlap = (offsets[:, 0] < end) & (offsets[:, 1] > start)
                inside = (offsets[:, 0] >= start) & (offsets[:, 1] <= end)
                mask |= overlap & inside
                for idx in (overlap & ~inside).nonzero().flatten().tolist():
                    left, right = offsets[idx].tolist()
                    if not text[left:start].strip() and not text[end:right].strip():
                        mask[idx] = True
    return {"input_ids": encoded["input_ids"], "assistant_masks": masks,
            "attention_mask": encoded["attention_mask"]}


def _content_spans(conversations, texts, render):
    """Locate replies in templates without generation blocks, even for repeated text."""
    marker = "\ue000"
    annotated = []
    for messages, text in zip(conversations, texts, strict=True):
        if marker in text:
            raise ValueError("Reserved assistant span marker appears in rendered chat")
        turns = []
        for turn in messages:
            content = turn["content"]
            if turn["role"] == "assistant" and content.strip():
                body = content.strip()
                content = content.replace(body, marker + body + marker, 1)
            turns.append(dict(turn, content=content))
        annotated.append(turns)

    marked = render(annotated, tokenize=False)
    for text, tagged in zip(texts, marked, strict=True):
        if tagged.replace(marker, "") != text or tagged.count(marker) % 2:
            raise ValueError("Cannot identify assistant spans safely. Use a template with generation blocks.")
        intervals = []
        start = 0
        for i, part in enumerate(tagged.split(marker)):
            end = start + len(part)
            if i % 2:
                intervals.append((start, end))
            start = end
        yield intervals


def _collate(batch, *, tokenizer, kind, chat_template, add_generation_prompt, return_dict,
             continuous, assistant_only_loss, include_attention=False, packing=False, max_length=None):
    if kind == "kv_retrieval":
        example, = batch
        prefix, _ = example.rsplit(" ", 1)
        prompt = tokenizer.encode(prefix + " ")
        ids = tokenizer.encode(example)
        if ids[:len(prompt)] != prompt:
            raise ValueError("Tokenizer merged the answer with the prompt")
        bos = getattr(tokenizer, "bos_token_id", None)
        if bos is not None and ids[:1] != [bos]:
            return torch.tensor([bos, *ids]), len(prompt) + 1
        return torch.tensor(ids), len(prompt)
    if kind == "classic":
        return torch.cat([torch.as_tensor(row["input_ids"]) for row in batch]).int()

    options = dict(padding=True, truncation=not packing, return_tensors="pt", return_attention_mask=include_attention)
    if max_length is not None and not packing and not continuous:
        options["max_length"] = max_length
    if kind == "raw":
        encoded = tokenizer(batch, **options)
        return dict(encoded) if include_attention else encoded["input_ids"]
    if kind == "preference" or (kind == "instruction" and return_dict):
        if kind == "preference":
            fields = ("input_ids", "chosen_ids", "rejected_ids")
            rows = [_preference(row, tokenizer, chat_template) for row in batch]
        else:
            fields = ("input_ids", "response_ids")
            rows = [_instruction(row) for row in batch]
            if any(answer is None for _, answer in rows):
                raise ValueError("Missing instruction response in sample")
        result = {}
        for key, values in zip(fields, zip(*rows), strict=True):
            tokens = tokenizer(list(values), **options, add_special_tokens=key == "input_ids")
            result[key] = tokens["input_ids"]
            if include_attention:
                result[key.replace("_ids", "_mask")] = tokens["attention_mask"]
        return result

    if continuous:
        options.update(padding=len(batch) > 1, truncation=False)
    if kind == "text":
        if continuous:
            options["add_special_tokens"] = False
        texts = [_first(row, "text", "data", "content") for row in batch]
        encoded = tokenizer(texts, **options)
        # Packed streams add BOS at the document boundary in the packer.
        # Unpacked text (including perplexity) may use a tokenizer whose
        # special-token processor does not prepend BOS.
        bos = getattr(tokenizer, "bos_token_id", None)
        if not continuous and bos is not None:
            ids = encoded["input_ids"]
            if not ids.size(1) or (ids[:, 0] != bos).any():
                mask = encoded.get("attention_mask", torch.ones_like(ids))
                rows = [row[valid.bool()] for row, valid in zip(ids, mask, strict=True)]
                rows = [row if len(row) and row[0] == bos else F.pad(row, (1, 0), value=bos) for row in rows]
                encoded = collate_rows(rows, pad_id=tokenizer.pad_token_id, max_length=options.get("max_length"))
        return dict(encoded) if include_attention else encoded["input_ids"]
    if kind == "instruction":
        conversations = [[{"role": "user", "content": prompt},
                          {"role": "assistant", "content": answer or ""}]
                         for prompt, answer in map(_instruction, batch)]
        # Instruction examples include the assistant response.
        add_generation_prompt = False
    else:
        conversations = [_conversation(row, add_generation_prompt) for row in batch]
    if assistant_only_loss:
        return _assistant_batch(tokenizer, conversations, chat_template, add_generation_prompt, options)
    encoded = tokenizer.apply_chat_template(conversation=conversations, **options, return_dict=include_attention,
                                            chat_template=chat_template, add_generation_prompt=add_generation_prompt)
    return dict(encoded) if include_attention else encoded


def setup_collate_fn(collate_type, tokenizer, chat_template=None, add_generation_prompt=False,
                     return_dict=False, continuous=False, assistant_only_loss=False):
    if assistant_only_loss and (collate_type not in {"instruction", "conversation"} or return_dict):
        raise ValueError("assistant_only_loss requires conversation or instruction chat formatting")
    if collate_type not in {"raw", "classic", "instruction", "conversation", "preference", "text", "kv_retrieval"}:
        raise ValueError(f"Dataset type {collate_type} not found.")
    return partial(_collate, tokenizer=tokenizer, kind=collate_type, chat_template=chat_template,
                   add_generation_prompt=add_generation_prompt, return_dict=return_dict, continuous=continuous,
                   assistant_only_loss=assistant_only_loss)


def _pad(sample, *, length, value, record_mask=False):
    if record_mask:
        sample = with_masks(sample)
    if isinstance(sample, dict):
        return {key: _pad(item, length=length, value=value if key.endswith("_ids") and key != "position_ids" else 0)
                if item.ndim else item for key, item in sample.items()}
    # A tokenizer can supply a singleton batch dimension. Never concatenate
    # separate conversations along the sequence axis.
    if sample.ndim == 2 and sample.size(0) == 1:
        sample = sample.squeeze(0)
    seq = sample[..., :length]
    return F.pad(seq, (0, length - seq.size(-1)), value=value)


def pad(iterable, max_seq_len=2048, **kwargs):
    collate = partial(_pad, length=max_seq_len, value=iterable.tokenizer.pad_token_id,
                      record_mask=True)
    return Stream(iterable, transform=collate, max_seq_len=max_seq_len)


class TokenizedDataLoader(Stream):
    """Map the existing collator over documents without a nested DataLoader."""

    def __init__(self, iterable, tokenizer, collate_type, chat_template=None,
                 add_generation_prompt=False, return_dict=False, continuous=False,
                 local_files_only=False, batch_size=1, drop_last=False, assistant_only_loss=False,
                 max_seq_len=None, unbatched=False, **kwargs):
        super().__init__(iterable, max_seq_len=max_seq_len)
        if isinstance(tokenizer, (str, Path)):
            tokenizer = get_tokenizer(tokenizer, local_files_only=local_files_only)
        if collate_type != "kv_retrieval" and "pad_token" not in tokenizer.special_tokens_map:
            tokenizer.pad_token = tokenizer.eos_token
        if chat_template is not None:
            chat_template = Path(chat_template).read_text()
        self.tokenizer = tokenizer
        self.assistant_only_loss = assistant_only_loss
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.responses = collate_type == "preference" or (collate_type == "instruction" and return_dict)
        self.chat = collate_type in {"conversation", "instruction", "preference"}
        self.buffered = self.chat or (unbatched and collate_type in {"text", "raw"})
        self.variable_length = self.buffered
        self.include_attention = self.responses or (batch_size > 1 and (
            self.buffered or continuous or getattr(tokenizer, "pad_token_id", None) == getattr(tokenizer, "eos_token_id", None)
        ))
        # The tokenizer batch size is only an optimization. Saved rows can
        # be drained with any batch size before reading from the source.
        self.tokenization = (collate_type, return_dict, continuous, assistant_only_loss, max_seq_len,
                             add_generation_prompt, chat_template or getattr(tokenizer, "chat_template", None),
                             getattr(tokenizer, "name_or_path", None), getattr(tokenizer, "pad_token_id", None),
                             getattr(tokenizer, "eos_token_id", None), getattr(tokenizer, "bos_token_id", None),
                             batch_size if drop_last else None)
        self.collate = setup_collate_fn(collate_type, tokenizer, chat_template,
                                        add_generation_prompt, return_dict, continuous, assistant_only_loss)

    def state_dict(self):
        state = super().state_dict()
        if self.buffered:
            state["tokenization"] = self.tokenization
        return state

    def load_state_dict(self, state):
        if "tokenization" in state and state["tokenization"] != self.tokenization:
            raise ValueError("Cannot change tokenization or assistant_only_loss on resume")
        # Older tokenizers handed whole batches to the packer. In those
        # snapshots the packer already owns the remaining rows.
        if self.buffered and "pending" not in state:
            state = dict(source=state, pending=[])
        super().load_state_dict(state)

    def __iter__(self):
        while self.pending:
            yield self.pending.pop()
        source = iter(self.iterable)
        while batch := list(islice(source, self.batch_size)):
            if self.drop_last and len(batch) < self.batch_size:
                return
            encoded = self.collate(batch, include_attention=self.include_attention,
                                   packing=self.chat or self.max_seq_len is None, max_length=self.max_seq_len)
            if not self.buffered:
                yield encoded
                continue
            for i in reversed(range(len(batch))):
                if self.responses:
                    row = {}
                    for key in encoded:
                        if key.endswith("_ids"):
                            mask = encoded[key.replace("_ids", "_mask")][i].bool()
                            row[key] = encoded[key][i, mask]
                    self.pending.append(row)
                elif isinstance(encoded, torch.Tensor):
                    self.pending.append(encoded[i])
                else:
                    keep = encoded["attention_mask"][i].bool()
                    row = {key: value[i, keep] for key, value in encoded.items()}
                    self.pending.append(row if self.assistant_only_loss else row["input_ids"])
            while self.pending:
                yield self.pending.pop()
