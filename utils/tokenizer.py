"""Locate tokenizer assets for Hugging Face and native checkpoints."""
import os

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
