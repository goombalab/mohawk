"""Optional fused execution of Transformers decoder layers."""
from contextlib import contextmanager
from functools import cache, lru_cache

import torch

from components.mlp import swiglu_mlp
from components.normalization import residual_rmsnorm
from utils.compilation import compiled_pointwise


def _teacher_forward(self, hidden_states, **kwargs):
    # Leave attention outside compiled regions for layerwise distillation hooks.
    x, _ = residual_rmsnorm(self.input_layernorm, hidden_states)
    mixed, _ = self.self_attn(hidden_states=x, **kwargs)
    x, residual = residual_rmsnorm(self.post_attention_layernorm, mixed, hidden_states)
    return residual + swiglu_mlp(self.mlp, x)


def _teacher_attention_forward():
    # Bind RoPE only inside this teacher's Transformers forward. Keep attention
    # hooks, cache handling and backend dispatch intact, including for students
    # using the same Transformers class in the same process.
    from types import FunctionType
    from transformers.models.llama.modeling_llama import LlamaAttention, apply_rotary_pos_emb

    forward = LlamaAttention.forward
    if not isinstance(forward, FunctionType) or "apply_rotary_pos_emb" not in forward.__code__.co_names:
        return forward

    def rotary(query, *args, **kwargs):
        fn = apply_rotary_pos_emb
        if query.is_cuda and not torch.compiler.is_compiling():
            fn = compiled_pointwise(fn)
        return fn(query, *args, **kwargs)

    namespace = dict(forward.__globals__, apply_rotary_pos_emb=rotary)
    fused = FunctionType(forward.__code__, namespace, forward.__name__, forward.__defaults__, forward.__closure__)
    fused.__kwdefaults__ = forward.__kwdefaults__
    return fused


def fuse_teacher_layers(model):
    from types import MethodType
    from transformers.models.llama.modeling_llama import LlamaAttention, LlamaDecoderLayer

    if model.config.hidden_act != "silu" or any(type(layer) is not LlamaDecoderLayer for layer in model.model.layers):
        raise ValueError("Teacher fusion requires Llama decoder layers with SiLU")

    attention_forward = _teacher_attention_forward()
    for layer in model.model.layers:
        if type(layer.self_attn) is LlamaAttention and "forward" not in vars(layer.self_attn):
            layer.self_attn.forward = MethodType(attention_forward, layer.self_attn)
        layer.forward = MethodType(_teacher_forward, layer)


@cache
def _register_attention(name, implementation):
    from transformers import AttentionInterface

    AttentionInterface.register(name, implementation)


@lru_cache(maxsize=16)
def _dense_offsets(batch, length, device):
    return torch.arange(batch + 1, device=device, dtype=torch.int32) * length


def _fa3_forward(module, query, key, value, attention_mask, dropout=0., scaling=None, **kwargs):
    """Frozen causal teacher prefill, with one variable-length span per document."""
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    if (attention_mask is not None or dropout or not module.is_causal or kwargs.get("sliding_window")
            or query.size(2) != key.size(2) or any(t.requires_grad for t in (query, key, value))):
        raise ValueError("vllm_fa3 requires frozen, unpadded causal teacher prefill")
    batch, heads, length, dim = query.shape
    offsets = kwargs.get("cu_seq_lens_q")
    if offsets is None:
        offsets = _dense_offsets(batch, length, query.device)
    maximum = kwargs.get("max_length_q", length)
    q, k, v = (t.transpose(1, 2).flatten(0, 1) for t in (query, key, value))
    output = flash_attn_varlen_func(
        q, k, v, maximum, offsets, maximum, offsets, softmax_scale=scaling, causal=True, fa_version=3,
    )
    return output.view(batch, length, heads, dim), None


def register_teacher_fa3():
    """Register only on Hopper with a compatible optional vLLM extension."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return False
    try:
        from vllm.vllm_flash_attn import FA3_AVAILABLE
    except (ImportError, OSError):
        return False
    if not FA3_AVAILABLE:
        return False
    from transformers.masking_utils import AttentionMaskInterface, flash_attention_mask

    _register_attention("vllm_fa3", _fa3_forward)
    AttentionMaskInterface.register("vllm_fa3", flash_attention_mask)
    return True


@contextmanager
def attention_backend(model, name, implementation):
    _register_attention(name, implementation)
    config = model.config
    previous = config._attn_implementation
    try:
        config._attn_implementation = name
        yield
    finally:
        config._attn_implementation = previous


def teacher_forward(teacher, tokens, positions, packing=None, **kwargs):
    """Preserve packed layer inputs for hooks, including recurrent HF teachers."""
    from contextlib import ExitStack
    from components.cores.attention import teacher_options
    from components.packing import sequence_packing

    model = getattr(teacher, "module", teacher)
    if getattr(getattr(model, "config", None), "model_type", None) != "falcon_mamba":
        return teacher(input_ids=tokens, **kwargs,
                       **teacher_options(teacher, positions, packing, batch_size=tokens.size(0)))

    packing = packing if packing is not None else sequence_packing(positions)
    if packing.cu_seqlens is None:
        return teacher(input_ids=tokens, **kwargs)

    # Falcon has no variable-length scan. Each mixer sees a batch of independent
    # right-padded documents. Restore the packed residual before leaving the mixer.
    lengths = packing.offsets(*tokens.shape).diff().tolist()

    def unpack(module, args):
        docs = args[0].flatten(0, 1).split(lengths)
        return (torch.nn.utils.rnn.pad_sequence(docs, batch_first=True), *args[1:])

    def repack(module, args, output):
        return torch.cat([row[:n] for row, n in zip(output, lengths, strict=True)]).view(*tokens.shape, -1)

    with ExitStack() as stack:
        for layer in model.backbone.layers:
            stack.callback(layer.mixer.register_forward_pre_hook(unpack).remove)
            stack.callback(layer.mixer.register_forward_hook(repack).remove)
        return teacher(input_ids=tokens, **kwargs)
