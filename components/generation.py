# Copyright (c) 2023, Albert Gu, Tri Dao.
import gc
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
from torch import Tensor
from transformers.generation import (
    GenerateDecoderOnlyOutput, LogitsProcessorList, MinPLogitsWarper,
    RepetitionPenaltyLogitsProcessor, TemperatureLogitsWarper, TopKLogitsWarper,
    TopPLogitsWarper, StoppingCriteriaList, EosTokenCriteria,
)


def random_prompt(model, batch_size, length, device):
    config = model.config
    vocab = config.vocab_size if hasattr(config, "vocab_size") else config.input.vocab_size
    return torch.randint(vocab, (batch_size, length), device=device)


@dataclass
class InferenceParams:
    """Inference parameters that are passed to the main model in order
    to efficiently calculate and store the context during inference."""

    max_seqlen: int
    max_batch_size: int
    seqlen_offset: int = 0
    batch_size_offset: int = 0
    key_value_memory_dict: dict = field(default_factory=dict)
    lengths_per_sample: Optional[Tensor] = None

    def reset(self, max_seqlen, max_batch_size):
        self.max_seqlen = max_seqlen
        self.max_batch_size = max_batch_size
        self.seqlen_offset = 0
        if self.lengths_per_sample is not None:
            # Preserve storage referenced by the captured graph.
            self.lengths_per_sample.zero_()
        else:
            self.key_value_memory_dict.clear()


def _processors(top_k, top_p, min_p, temperature, repetition_penalty, do_sample, extra=None):
    processors = LogitsProcessorList(extra or [])
    if repetition_penalty != 1:
        processors.append(RepetitionPenaltyLogitsProcessor(float(repetition_penalty)))
    if do_sample and top_k != 1:
        if temperature != 1:
            processors.append(TemperatureLogitsWarper(float(temperature)))
        if top_k:
            processors.append(TopKLogitsWarper(top_k))
        if top_p and top_p < 1:
            processors.append(TopPLogitsWarper(float(top_p)))
        if min_p:
            processors.append(MinPLogitsWarper(float(min_p)))
    return processors


def sample(logits, top_k=1, top_p=0.0, min_p=0.0, temperature=1.0, *,
           context=None, do_sample=True):
    processors = _processors(top_k, top_p, min_p, temperature, 1, do_sample)
    return _select_token(processors(context, logits), do_sample and top_k != 1)


def _select_token(scores, do_sample):
    if not do_sample:
        return scores.argmax(-1)
    return torch.multinomial(scores.softmax(-1), 1).squeeze(-1)


def supports_cuda_graphs(model):
    return hasattr(model, "allocate_inference_cache") and not any(
        hasattr(layer, "self_attn") or not getattr(layer, "supports_graph_decode", True)
        for layer in model.modules()
    )


def _prompts(ids, mask):
    """Group equal lengths so padding never enters a recurrent state."""
    if mask is None or mask.bool().all():
        yield slice(None), ids
        return
    mask = mask.bool()
    lengths = mask.sum(1)
    for length in lengths.unique().tolist():
        rows = (lengths == length).nonzero().flatten()
        yield rows, ids[rows][mask[rows]].view(-1, length)


@torch.inference_mode()
def decode(input_ids, model, max_length, top_k=1, top_p=0.0, min_p=0.0, temperature=1.0,
           repetition_penalty=1.0, eos_token_id=None, teacher_outputs=None, vocab_size=None,
           cg=False, enable_timing=False, streamer=None, output_scores=False,
           stopping_criteria=None, pad_token_id=None, attention_mask=None, do_sample=True,
           synced_gpus=False, logits_processor=None, **kwargs):
    batch, width = input_ids.shape
    valid = batch > 0 and width > 0 and max_length >= width
    if attention_mask is not None:
        valid = valid and attention_mask.shape == input_ids.shape and bool(attention_mask.bool().any(1).all())
    if synced_gpus:
        # All ranks must agree to proceed before entering any FSDP forward.
        ready = input_ids.new_tensor(int(valid))
        torch.distributed.all_reduce(ready, op=torch.distributed.ReduceOp.MIN)
        valid = bool(ready)
    if not valid:
        raise ValueError("Every prompt must contain at least one token and fit within max_length")
    processors = _processors(top_k, top_p, min_p, temperature, repetition_penalty, do_sample, logits_processor)
    criteria = StoppingCriteriaList(stopping_criteria or [])
    if eos_token_id is not None:
        eos = EosTokenCriteria(eos_token_id)
        criteria.append(eos)
        if pad_token_id is None:
            pad_token_id = int(eos.eos_token_id[0])
    if enable_timing:
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
    if streamer is not None:
        streamer.put(input_ids.cpu())

    local_limit = max_length
    prompts = list(_prompts(input_ids, attention_mask))
    if synced_gpus:
        # FSDP needs the same number of forwards per step on every rank.
        # Give each missing length group a private cache and discard its logits.
        limits = input_ids.new_tensor([max_length - width, len(prompts)])
        torch.distributed.all_reduce(limits, op=torch.distributed.ReduceOp.MAX)
        budget, count = limits.tolist()
        max_length = width + budget
        prompts.extend((None, prompts[0][1][:1]) for _ in range(count - len(prompts)))
        cg = False
    graph = None
    if cg and len(prompts) == 1 and max_length > width:
        graph = model._decoding_cache = update_graph_cache(
            model, getattr(model, "_decoding_cache", None), batch, prompts[0][1].size(1), max_length
        )
        graph.inference_params.reset(max_length, batch)
    groups = [(rows, prompt, graph.inference_params if graph else InferenceParams(max_length, len(prompt)))
              for rows, prompt in prompts]
    history = input_ids
    scores = []
    finished = torch.zeros(batch, dtype=torch.bool, device=input_ids.device)
    for step in range(max_length - width):
        next_ids = torch.empty_like(input_ids[:, :1])
        for rows, prompt, cache in groups:
            if step:
                tokens = history[rows, -1:] if rows is not None else history[:1, -1:]
            else:
                tokens = prompt
            pos = torch.full_like(tokens, cache.seqlen_offset) if step else None
            if graph and step:
                logits = graph.run(tokens, pos, cache.seqlen_offset)
            else:
                logits = model(tokens, position_ids=pos, inference_params=cache, num_last_tokens=1).logits
            cache.seqlen_offset += tokens.size(1)
            if rows is None:
                continue
            logits = logits[:, -1, :vocab_size]
            context = history if attention_mask is None else torch.cat((prompt, history[rows, width:]), dim=1)
            logits = processors(context, logits)
            if output_scores:
                if cache is groups[0][2]:
                    processed = logits.new_empty(batch, logits.size(-1))
                processed[rows] = logits
            if teacher_outputs is not None and history.size(1) < teacher_outputs.size(1):
                next_ids[rows] = teacher_outputs[rows, history.size(1):history.size(1)+1]
                continue
            next_ids[rows] = _select_token(logits, do_sample and top_k != 1)[:, None]
        if output_scores:
            scores.append(processed)
        next_ids.masked_fill_(finished[:, None], pad_token_id or 0)
        history = torch.cat((history, next_ids), dim=1)
        if streamer is not None and history.size(1) <= local_limit:
            streamer.put(next_ids.cpu())
        if criteria:
            finished |= criteria(history, tuple(scores))
        if synced_gpus:
            if history.size(1) >= local_limit:
                finished.fill_(True)
            active = (~finished).any().int()
            torch.distributed.all_reduce(active)
            if not active:
                break
        elif criteria and finished.all():
            break
    if streamer is not None:
        streamer.end()
    if enable_timing:
        end.record()
        end.synchronize()
        print(f"Prompt processing + decoding time: {start.elapsed_time(end):.0f}ms")
    return GenerateDecoderOnlyOutput(sequences=history[:, :local_limit],
                                     scores=tuple(scores[:local_limit - width]) if output_scores else None)


class GenerationMixin:
    def generate(self, input_ids, max_length=None, max_new_tokens=None,
                 return_dict_in_generate=False, **kwargs):
        if max_new_tokens is not None:
            max_length = input_ids.size(1) + max_new_tokens
        if max_length is None:
            raise ValueError("Provide max_length or max_new_tokens")
        output = decode(input_ids, self, max_length, **kwargs)
        return output if return_dict_in_generate else output.sequences


@dataclass
class DecodingCGCache:
    max_batch_size: int = 0
    max_seqlen: int = 0
    device = None
    dtype = None
    callables: dict = field(default_factory=dict)
    mempool = None
    inference_params: Optional[InferenceParams] = None
    run: Optional[Callable] = None


@torch.inference_mode()
def update_graph_cache(
    model,
    cache,
    batch_size,
    seqlen_og,
    max_seqlen,
    decoding_seqlens=(1,),
    dtype=None,
    n_warmups=4,
):
    if cache is None:
        cache = DecodingCGCache()
    param_example = next(iter(model.parameters()))
    device = param_example.device
    if dtype is None:
        dtype = param_example.dtype
    if (
        (device, dtype) != (cache.device, cache.dtype)
        or batch_size != cache.max_batch_size
        or max_seqlen > cache.max_seqlen
    ):  # Invalidate the cache
        cache.callables = {}
        cache.mempool = None
        cache.inference_params = None
        gc.collect()
        cache.device, cache.dtype = device, dtype
        cache.max_batch_size, cache.max_seqlen = batch_size, max_seqlen
        assert hasattr(model, "allocate_inference_cache"), "CUDA graph decoding requires that the model has a method allocate_inference_cache"
        inf_cache = model.allocate_inference_cache(batch_size, max_seqlen, dtype)
        lengths_per_sample = torch.full((batch_size,), seqlen_og, dtype=torch.int32, device=device)
        cache.inference_params = InferenceParams(
            max_seqlen=max_seqlen,
            max_batch_size=batch_size,
            seqlen_offset=seqlen_og,
            key_value_memory_dict=inf_cache,
            lengths_per_sample=lengths_per_sample,
        )
        cache.mempool = torch.cuda.graphs.graph_pool_handle()
    for decoding_seqlen in decoding_seqlens:
        if (batch_size, decoding_seqlen) not in cache.callables:
            cache.callables[batch_size, decoding_seqlen] = capture_graph(
                model,
                cache.inference_params,
                batch_size,
                max_seqlen,
                decoding_seqlen=decoding_seqlen,
                mempool=cache.mempool,
                n_warmups=n_warmups,
            )

    def dispatch(input_ids, position_ids, seqlen):
        batch_size, decoding_seqlen = input_ids.shape[:2]
        return cache.callables[batch_size, decoding_seqlen](input_ids, position_ids, seqlen)

    cache.run = dispatch
    cache.inference_params.seqlen_offset = 0  # Reset so it's not confusing
    return cache


def capture_graph(
    model, inference_params, batch_size, max_seqlen, decoding_seqlen=1, mempool=None, n_warmups=2
):
    device = next(iter(model.parameters())).device
    input_ids = torch.full((batch_size, decoding_seqlen), 0, dtype=torch.long, device=device)
    position_ids = torch.full((batch_size, decoding_seqlen), 0, dtype=torch.long, device=device)
    seqlen_offset_og = inference_params.seqlen_offset
    inference_params.seqlen_offset = max_seqlen - decoding_seqlen
    inference_params.lengths_per_sample[:] = inference_params.seqlen_offset

    # Warmup before capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(n_warmups):
            logits = model(
                input_ids,
                position_ids=position_ids,
                inference_params=inference_params,
                num_last_tokens=decoding_seqlen,
            ).logits
        s.synchronize()
        # This might be needed for correctness if we run with NCCL_GRAPH_MIXING_SUPPORT=0,
        # which requires that graph launch and non-captured launch to not overlap (I think,
        # that's how I interpret the documentation). I'm not sure if this is required.
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
    torch.cuda.current_stream().wait_stream(s)
    # Captures the graph
    # To allow capture, automatically sets a side stream as the current stream in the context
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=mempool):
        logits = model(
            input_ids,
            position_ids=position_ids,
            inference_params=inference_params,
            num_last_tokens=decoding_seqlen,
        ).logits

    def run(new_input_ids, new_position_ids, seqlen):
        inference_params.lengths_per_sample[:] = seqlen
        input_ids.copy_(new_input_ids)
        position_ids.copy_(new_position_ids)
        graph.replay()
        return logits.clone()

    inference_params.seqlen_offset = seqlen_offset_og
    return run
