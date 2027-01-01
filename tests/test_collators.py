"""Tokenization, padding, response masks and packed document boundaries."""
from itertools import islice

import pytest
import torch
from transformers import AutoTokenizer

from dataloaders import Batches, PackingDataLoader, Repeat, RoundRobinLoader, TokenizedDataLoader, pad, setup_dataloader
from dataloaders.collators import setup_collate_fn
from distill.targets import assistant_targets
from utils.config import Config


@pytest.mark.parametrize("full_documents", [False, True])
def test_instruction_collation_preserves_padding_policy(full_documents):
    class Tokenizer:
        def apply_chat_template(self, **kwargs):
            return kwargs

    collate = setup_collate_fn("instruction", Tokenizer(), full_documents=full_documents, assistant_only_loss=False)
    result = collate([{"instruction": "Say ", "input": "hi", "output": "Hello"}])
    assert result["conversation"][0][0]["content"] == "Say hi"
    assert result["padding"] == result["truncation"] == (not full_documents)


def test_preference_and_instruction_collation_keeps_response_fields():
    def tokenizer(texts, add_special_tokens, **kwargs):
        return {"input_ids": (texts, add_special_tokens)}

    preference = setup_collate_fn("preference", tokenizer)
    chat = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "yes"}]
    assert preference([{"chosen": chat, "rejected": "no"},
                       {"input": "r", "preferred": "ok", "dispreferred": "bad"}]) == {
        "input_ids": (["q", "r"], True), "chosen_ids": (["yes", "ok"], False),
        "rejected_ids": (["no", "bad"], False)}
    instruction = setup_collate_fn("instruction", tokenizer, return_dict=True)
    assert instruction([{"instruction": "Ask ", "problem": "q", "solution": "yes"}]) == {
        "input_ids": (["Ask q"], True), "response_ids": (["yes"], False)}


@pytest.mark.parametrize("generation_blocks", [False, True])
def test_assistant_only_multiturn_and_padding(chat_tokenizer, generation_blocks):
    if generation_blocks:
        chat_tokenizer.chat_template = (
            "{% for m in messages %}{{ m.role + ' ' }}{% if m.role == 'assistant' %}"
            "{% generation %}{{ m.content | trim }}{% endgeneration %}"
            "{% else %}{{ m.content | trim }}{% endif %}{{ ' eos ' }}{% endfor %}"
        )
    rows = [{"conversations": [{"from": "system", "value": "rules"},
                               {"from": "human", "value": "same"},
                               {"from": "gpt", "value": " same "},
                               {"from": "human", "value": "one"},
                               {"from": "gpt", "value": "two three"}]},
            {"messages": [{"role": "user", "content": "same"}]}]
    collate = setup_collate_fn("conversation", chat_tokenizer)
    masked = collate(rows)
    ids = setup_collate_fn("conversation", chat_tokenizer, assistant_only_loss=False)(rows)
    assert torch.equal(masked["input_ids"], ids)
    assert masked["assistant_masks"].dtype == torch.bool
    assert masked["assistant_masks"].nonzero().tolist() == [[0, 7], [0, 13], [0, 14]]
    assert ids[masked["assistant_masks"]].tolist() == [8, 10, 11]


@pytest.mark.parametrize("content", ["' ' + m.content", "m.content + ' '"])
def test_generation_whitespace_and_left_truncation(chat_tokenizer, content):
    chat_tokenizer.chat_template = (
        "{% for m in messages %}{{ m.role + ' ' }}{% if m.role == 'assistant' %}"
        "{% generation %}{{ " + content + " }}{% endgeneration %}"
        "{% else %}{{ m.content }}{% endif %}{{ ' eos ' }}{% endfor %}"
    )
    rows = [{"messages": [{"role": role, "content": text} for role, text in
                          [("user", "one"), ("assistant", "two"), ("user", "one"), ("assistant", "three")]]}]
    collate = setup_collate_fn("conversation", chat_tokenizer, assistant_only_loss=True)
    for length, expected in [(12, [10, 11]), (6, [11])]:
        chat_tokenizer.truncation_side = "left"
        chat_tokenizer.model_max_length = length
        batch = collate(rows)
        assert batch["input_ids"][batch["assistant_masks"]].tolist() == expected


def test_assistant_only_instruction_uses_same_custom_template(chat_tokenizer):
    template = "{{ 'bos ' }}" + chat_tokenizer.chat_template
    rows = [{"instruction": "one", "output": "two"}]
    ids = setup_collate_fn("instruction", chat_tokenizer, chat_template=template, assistant_only_loss=False)(rows)
    masked = setup_collate_fn("instruction", chat_tokenizer, chat_template=template)(rows)
    assert ids.tolist() == [[1, 5, 9, 2, 6, 10, 2]]
    assert torch.equal(ids, masked["input_ids"])
    assert ids[masked["assistant_masks"]].tolist() == [10]


def test_token_shared_by_user_and_reply_is_excluded(chat_tokenizer):
    chat_tokenizer.chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
    rows = [{"messages": [{"role": "user", "content": "same o"},
                          {"role": "assistant", "content": "ne two"}]}]
    batch = setup_collate_fn("conversation", chat_tokenizer, assistant_only_loss=True)(rows)
    assert batch["input_ids"].tolist() == [[8, 9, 10]]
    assert batch["assistant_masks"].tolist() == [[False, False, True]]


def test_unpacked_chat_collation_and_masked_perplexity(chat_tokenizer, monkeypatch, hf_rows):
    from types import SimpleNamespace
    from evals import eval_ppl

    hf_rows({"instruction": ["one", "one"], "output": ["two", "two three"]})
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: chat_tokenizer)
    cfg = Config(loaders=["HFDataset", "Tokenize", "TorchDataLoader"], HFDataset=Config(path="local"),
                 Tokenize=Config(tokenizer="fixture", collate_type="instruction", max_seq_len=8,
                                 assistant_only_loss=True), TorchDataLoader=Config(batch_size=2))
    loader = setup_dataloader(cfg)
    batch = next(iter(loader))
    assert loader.max_seq_len == 8
    assert batch["input_ids"].shape == batch["assistant_masks"].shape == (2, 7)
    assert batch["input_ids"][batch["assistant_masks"]].tolist() == [10, 10, 11]
    assert assistant_targets(batch).sum() == 3
    monkeypatch.setattr(eval_ppl, "setup_dataloader", lambda **kw: loader)

    class Model(torch.nn.Module):
        def forward(self, input_ids, **kwargs):
            logits = torch.zeros(*input_ids.shape, 12, device=input_ids.device)
            logits[:, 3, 10] = logits[1, 4, 11] = 30
            return SimpleNamespace(logits=logits)

    for mode in ("all_tokens", "last_token"):
        evaluator = eval_ppl.evaluator(Config(), Config(), 1, eval_type=mode)
        result = evaluator(eval_ppl.HfEvalWrapper(Model()))
        assert result["accuracy"] == 1
        assert result["perplexity"] == pytest.approx(1)


def test_legacy_packing_and_batched_tokenization():
    class Tokenizer:
        name_or_path = "local"
        special_tokens_map = {"pad_token": "pad"}
        bos_token_id, pad_token_id, eos_token_id = 1, 0, 2

        def __call__(self, texts, **kwargs):
            return {"input_ids": torch.tensor([[int(s), 0] for s in texts])}

    tokens = TokenizedDataLoader([{"text": str(i)} for i in range(3, 6)], Tokenizer(), "text")
    packed = next(iter(PackingDataLoader(tokens, max_seq_len=5)))
    assert packed["input_ids"].tolist() == [1, 3, 1, 4, 1]
    assert packed["position_ids"].tolist() == [0, 1, 0, 1, 0]
    assert packed["attention_mask"].tolist() == [1] * 5
    batches = TokenizedDataLoader(tokens.iterable, tokens.tokenizer, "text", batch_size=2, drop_last=True)
    assert [b.tolist() for b in batches] == [[[1, 3, 0], [1, 4, 0]]]


@pytest.mark.parametrize("padding", [False, True])
def test_tokenization_does_not_multiply_or_drop_rows(instruction_stream, padding):
    def make(batch_size):
        tokens = setup_dataloader(instruction_stream)
        return Batches(pad(tokens, max_seq_len=8) if padding else tokens, batch_size=batch_size)

    loader = make(2)
    batches = list(loader)
    assert len(batches) == 9
    assert batches[0]["input_ids"].shape == (loader.batch_size, 8 if padding else 7)
    assert batches[0]["input_ids"][batches[0]["assistant_masks"]].tolist() == [9, 10, 11]
    single = make(1)
    it = iter(single)
    next(it)
    resumed = make(1)
    resumed.load_state_dict(single.state_dict())
    torch.testing.assert_close(next(iter(resumed)), next(it))


def test_unmasked_batched_tokenization_pads_variable_replies(instruction_stream):
    instruction_stream.Tokenize.assistant_only_loss = False
    batch = next(iter(Batches(setup_dataloader(instruction_stream), batch_size=2)))
    assert batch["input_ids"].shape == (2, 7)


def test_padding_keeps_prebatched_chat_rows(chat_tokenizer):
    class Prebatched:
        tokenizer = chat_tokenizer
        assistant_only_loss = True

        def __iter__(self):
            collate = setup_collate_fn("instruction", self.tokenizer, assistant_only_loss=True)
            yield collate([dict(instruction="one", output="two"), dict(instruction="two", output="three")])

    padded = pad(Prebatched(), max_seq_len=8)
    sample = next(iter(padded))
    assert sample["input_ids"].shape == (2, 8)
    assert sample["input_ids"][sample["assistant_masks"]].tolist() == [10, 11]
    torch.testing.assert_close(next(iter(Batches(padded))), sample)


@pytest.mark.parametrize("inner,outer", [(1, 1), (1, 2), (3, 2)])
@pytest.mark.parametrize("kind", ["instruction", "preference"])
def test_response_fields_batch_once_with_explicit_masks(instruction_stream, hf_rows, chat_tokenizer,
                                                        kind, inner, outer):
    hf_rows(dict(instruction=["one", "two three"], output=["two", "one two"],
                                           rejected=["three one", "one"]), shards=1)
    chat_tokenizer.pad_token = chat_tokenizer.eos_token
    cfg = instruction_stream
    cfg.Tokenize = Config(tokenizer="fixture", collate_type=kind, return_dict=True, batch_size=inner)
    cfg.loaders.append("TorchDataLoader")
    cfg.TorchDataLoader = Config(batch_size=outer)
    batch = next(iter(setup_dataloader(cfg)))
    assert batch["input_ids"].shape == batch["attention_mask"].shape == (outer, outer)
    field = "response" if kind == "instruction" else "chosen"
    assert batch[field + "_ids"].shape == (outer, outer)
    assert batch[field + "_mask"].sum(1).tolist() == [1, 2][:outer]
    if kind == "preference":
        assert batch["rejected_mask"].sum(1).tolist() == [2, 1][:outer]


def test_unmasked_padding_records_real_eos(instruction_stream, chat_tokenizer):
    cfg = instruction_stream
    cfg.Tokenize.assistant_only_loss = False
    chat_tokenizer.pad_token = chat_tokenizer.eos_token
    cfg.loaders.extend(["PaddingDataLoader", "TorchDataLoader"])
    cfg.PaddingDataLoader = Config(max_seq_len=8)
    cfg.TorchDataLoader = Config(batch_size=2)
    batch = next(iter(setup_dataloader(cfg)))
    assert batch["input_ids"][0, 5:].tolist() == [2, 2, 2]
    assert batch["attention_mask"][0, 5:].tolist() == [True, False, False]


@pytest.mark.parametrize("masked", [False, True])
def test_assistant_padding_preserves_turn_delimiters(chat_tokenizer, masked):
    chat_tokenizer.pad_token = chat_tokenizer.eos_token
    rows = [{"instruction": "one", "output": text} for text in ("two", "two three")]
    stream = TokenizedDataLoader(rows, chat_tokenizer, "instruction", batch_size=2, assistant_only_loss=masked)
    pack = next(iter(PackingDataLoader(stream, max_seq_len=15)))
    assert pack["input_ids"].tolist() == [1, 5, 9, 2, 6, 10, 2, 1, 5, 9, 2, 6, 10, 11, 2]
    if masked:
        assert pack["input_ids"][pack["assistant_masks"]].tolist() == [10, 10, 11]


@pytest.mark.parametrize("masked", [False, True])
def test_full_document_chat_resets_positions_at_turn_group_boundary(chat_tokenizer, masked):
    rows = [{"instruction": "one", "output": "two"}] * 2
    stream = TokenizedDataLoader(rows, chat_tokenizer, "instruction", full_documents=True, assistant_only_loss=masked)
    batch = next(iter(PackingDataLoader(stream, max_seq_len=14, append_eos=True, strip_padding=False)))
    assert batch["position_ids"].tolist() == list(range(7)) * 2


@pytest.mark.parametrize("full_documents,mixed", [(False, False), (True, False), (False, True)])
def test_packer_limits_reply_targets_to_retained_prefix(instruction_stream, chat_tokenizer, full_documents, mixed):
    chat_tokenizer.model_max_length = 4
    instruction_stream.Tokenize.full_documents = full_documents
    if mixed:
        source = Config(TrainDataConfig=instruction_stream)
        tokens = RoundRobinLoader([source, source])
    else:
        instruction_stream.Tokenize.max_seq_len = 4
        tokens = setup_dataloader(instruction_stream)
    packs = PackingDataLoader(tokens, max_seq_len=6, append_eos=full_documents, strip_padding=not full_documents)
    batches = list(Batches(packs))
    expected = 18 * (2 if mixed else 1)
    # Six slots retain just the first reply token in each conversation.
    assert all("next_assistant_token" not in b for b in batches)
    assert sum(int(b["assistant_masks"][:, 1:].sum()) for b in batches) == expected
    assert sum(int(assistant_targets(b).sum()) for b in batches) == expected


def packed_replies(packs, length):
    replies, consumed = [], 0
    for pack in packs:
        batch = {k: v[None] for k, v in pack.items()}
        assert batch["input_ids"].size(1) == length
        consumed += int(batch["attention_mask"].sum())
        shifted = batch["input_ids"][:, 1:]
        targets = assistant_targets(batch)
        assert targets.shape == shifted.shape
        replies.extend(shifted[targets].tolist())
    return replies, consumed


@pytest.mark.parametrize("full_documents", [True, False])
@pytest.mark.parametrize("length", [2, 4, 5, 6, 7, 8])
def test_packed_reply_targets_stop_at_boundaries(chat_tokenizer, full_documents, length):
    chat_tokenizer.pad_token = chat_tokenizer.eos_token
    rows = [{"instruction": "one", "output": "two three"}] * 4
    loader = TokenizedDataLoader(rows, chat_tokenizer, "instruction", full_documents=full_documents,
                                 assistant_only_loss=True)
    packs = PackingDataLoader(loader, max_seq_len=length, append_eos=full_documents, strip_padding=not full_documents)
    replies, _ = packed_replies(packs, length)
    assert replies == [10, 11][:max(0, length - 5)] * 4


@pytest.mark.parametrize("length", [5, 6, 9])
def test_masked_epoch_budget_excludes_discarded_targets(chat_tokenizer, length):
    from distill.schedule import configure_schedule

    rows = [{"instruction": "one", "output": "one two three"}] * 10
    stream = TokenizedDataLoader(rows, chat_tokenizer, "instruction", assistant_only_loss=True, full_documents=True)
    train = Config(n_tokens=360, effective_batch_size=1, exact_epochs=True)
    configure_schedule(train, 1, length)
    loader = PackingDataLoader(Repeat(stream), max_seq_len=length, append_eos=True, strip_padding=False,
                               epoch_tokens=90, epochs=4, num_batches=train.steps)
    replies, consumed = packed_replies(islice(loader, train.steps), length)
    assert consumed == 360
    assert replies == [9, 10, 11][:length - 5] * train.steps


def test_dpo_preserves_shared_history_and_scores_only_final_reply(chat_tokenizer):
    history = [{"role": "user", "content": "one"}, {"role": "assistant", "content": "two"},
               {"role": "user", "content": "three"}]
    pair = {key: history + [{"role": "assistant", "content": text}]
            for key, text in (("chosen", "one"), ("rejected", "three"))}
    collate = setup_collate_fn("preference", chat_tokenizer)
    batch = collate([pair])
    expected = chat_tokenizer.apply_chat_template(history, tokenize=True, add_generation_prompt=True)
    assert batch["input_ids"].tolist() == [expected]
    for key in ("chosen", "rejected"):
        ids = chat_tokenizer.encode(pair[key][-1]["content"], add_special_tokens=False)
        assert batch[key + "_ids"].tolist() == [ids]
    pair["rejected"][0] = {"role": "user", "content": "other"}
    with pytest.raises(ValueError, match="same history"):
        collate([pair])


@pytest.mark.parametrize("append_eos,strip_padding,expected", [
    (True, True, [1, 9, 2]),
    (False, False, [1, 9, 0]),
])
def test_packing_eos_and_padding_are_independent(append_eos, strip_padding, expected):
    class Documents:
        tokenizer = Config(bos_token_id=1, eos_token_id=2, pad_token_id=0)

        def __iter__(self):
            yield torch.tensor([9, 0])

    batch = next(iter(PackingDataLoader(Documents(), max_seq_len=3, append_eos=append_eos,
                                        strip_padding=strip_padding)))
    assert batch["input_ids"].tolist() == expected
    assert batch["attention_mask"].all()


def test_text_bos_preserves_prefix_and_right_padding(chat_tokenizer):
    collate = setup_collate_fn("text", chat_tokenizer)
    batch = collate([{"text": "bos one"}, {"text": "one two three"}], include_attention=True, max_length=3)
    assert batch["input_ids"].tolist() == [[1, 9, chat_tokenizer.pad_token_id], [1, 9, 10]]
    assert batch["attention_mask"].tolist() == [[1, 1, 0], [1, 1, 1]]
