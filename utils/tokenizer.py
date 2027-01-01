"""Locate tokenizer assets for Hugging Face and native checkpoints."""
import os
from functools import partial

import torch

from transformers import AutoTokenizer

from utils.checkpoints import RELEASE_TOKENIZERS, load_checkpoint_config, resolve_hf_model_source
from utils.config import checkpoint_dir, load_config


def get_tokenizer(model_id, **kwargs):
    if os.path.isdir(model_id):
        checkpoint_dir(model_id)
    else:
        model_id = RELEASE_TOKENIZERS.get(model_id, model_id)
    model_source = resolve_hf_model_source(
        model_id,
        local_files_only=kwargs.get("local_files_only", False),
    )
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_source, **kwargs)
    except Exception as exc:
        if "sentencepiece" in str(exc).lower():
            from transformers import PreTrainedTokenizerFast
            from transformers.utils.hub import cached_file

            file = cached_file(model_source, "tokenizer.json", local_files_only=kwargs.get("local_files_only", False),
                               _raise_exceptions_for_missing_entries=False)
            if file:
                return PreTrainedTokenizerFast(tokenizer_file=file)
        tokenizer_source, offline = _checkpoint_tokenizer(model_source)
        if tokenizer_source is None:
            raise ValueError(f"Tokenizer not found for {model_id}.") from exc
        if offline:
            kwargs["local_files_only"] = True
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, **kwargs)

    return tokenizer


def _checkpoint_tokenizer(path):
    """Read the tokenizer and offline policy once, preferring saved JSON."""
    if not os.path.isdir(path):
        return None, False
    directory = checkpoint_dir(path)
    source = offline = None
    for name in ("config.json", "config.yaml", "config.yml"):
        if not (directory / name).is_file():
            continue
        cfg = load_checkpoint_config(directory) if name == "config.json" else load_config(directory / name)
        tokenize = cfg.get("TrainDataConfig", {}).get("Tokenize", {})
        source = (source or cfg.get("TrainConfig", {}).get("tokenizer") or tokenize.get("tokenizer")
                  or cfg.get("TeacherConfig", {}).get("tokenizer"))
        if offline is None:
            offline = tokenize.get("local_files_only")
        if source and offline is not None:
            break
    return source, bool(offline)


def ensure_bos(ids, mask, tokenizer, *, max_length=None, padding_side="right", truncation_side="right"):
    """Restore a missing BOS after tokenization or truncation, preserving the requested context side."""
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is None or (padding_side == "right" and ids.size(1) and (ids[:, 0] == bos).all()):
        return ids, mask
    if mask is None:
        mask = torch.ones_like(ids)
    rows = [row[valid.bool()] for row, valid in zip(ids, mask, strict=True)]
    if padding_side == "left" and all(len(row) and row[0] == bos for row in rows):
        return ids, mask

    for i, row in enumerate(rows):
        if not len(row) or row[0] != bos:
            if max_length and truncation_side == "left":
                row = row[max(0, len(row) - max_length + 1):]
            rows[i] = torch.nn.functional.pad(row, (1, 0), value=bos)[:max_length]
    pad = partial(torch.nn.utils.rnn.pad_sequence, batch_first=True, padding_side=padding_side)
    return pad(rows, padding_value=tokenizer.pad_token_id), pad([mask.new_ones(len(row)) for row in rows])
