import torch.nn as nn
from torch import Tensor
from transformers.models.llama.modeling_llama import (
    LlamaConfig,
    LlamaMLP,
    LlamaRMSNorm,
)
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2Config,
    Qwen2MLP,
    Qwen2RMSNorm,
)
import torch
from components._factory import apply_module_factory_kwargs, compiled_pointwise
from components.registry import Registry


def _residual_norm(norm, x, residual=None):
    if residual is not None:
        x = residual + x.to(residual.dtype)
    return norm(x), x


def _compiled_residual_norm():
    return compiled_pointwise(_residual_norm)


def _swiglu(gate, up):
    return torch.nn.functional.silu(gate) * up


class _GateUpProjections(torch.autograd.Function):
    """Accumulate both input gradients in one buffer using the second GEMM."""

    @staticmethod
    def forward(ctx, x, gate, up):
        ctx.save_for_backward(x, gate, up)
        return torch.nn.functional.linear(x, gate), torch.nn.functional.linear(x, up)

    @staticmethod
    def backward(ctx, dgate, dup):
        x, gate, up = ctx.saved_tensors
        inputs = x.reshape(-1, x.size(-1))
        dgate = dgate.reshape(-1, gate.size(0))
        dup = dup.reshape(-1, up.size(0))
        dx = torch.mm(dup, up)
        dx.addmm_(dgate, gate)
        return (
            dx.view_as(x),
            dgate.T @ inputs if ctx.needs_input_grad[1] else None,
            dup.T @ inputs if ctx.needs_input_grad[2] else None,
        )


def _gated_mlp(mlp, x):
    projections = (mlp.gate_proj, mlp.up_proj)
    amp = x.is_cuda and torch.is_autocast_enabled()
    # Keep module dispatch for instrumented, adapter and biased projections.
    if (
        x.requires_grad and x.is_cuda and x.dtype == torch.bfloat16
        and torch.is_grad_enabled() and not torch.compiler.is_compiling()
        and (not amp or torch.get_autocast_dtype("cuda") == x.dtype)
        and all(
            type(p) is nn.Linear and p.bias is None and "forward" not in vars(p)
            and not (p._forward_hooks or p._forward_pre_hooks or p._backward_hooks or p._backward_pre_hooks)
            and (p.weight.dtype == x.dtype or (amp and p.weight.dtype == torch.float32))
            for p in projections
        )
    ):
        gate, up = _GateUpProjections.apply(x, *(p.weight.to(x.dtype) for p in projections))
    else:
        gate, up = mlp.gate_proj(x), mlp.up_proj(x)
    return mlp.down_proj(compiled_pointwise(_swiglu)(gate, up))


def _residual_square(x, residual):
    if residual is not None:
        x = residual + x
    return x, x.float().square()


def _rms_scale(x, variance, weight, eps):
    return (x.float() * torch.rsqrt(variance + eps)).to(x.dtype) * weight


def _teacher_norm(norm, x, residual=None):
    from torch.utils._triton import has_triton

    width = x.shape[-1]
    # Match ATen's single-warp, vectorized FP32 mean. Smaller row counts
    # or wider reductions can change its reduction tree.
    if (
        x.is_cuda and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
        and x.dtype == norm.weight.dtype == torch.bfloat16
        and x.is_contiguous() and norm.weight.is_contiguous()
        and 128 <= width < 4096 and width & (width - 1) == 0
        and x.numel() >= 16 * width
        and (residual is None or (
            residual.shape == x.shape and residual.dtype == x.dtype and residual.is_contiguous()
        ))
        and torch.version.cuda is not None and has_triton()
    ):
        from .teacher_rms import teacher_rms
        return teacher_rms(x, residual, norm.weight, norm.variance_epsilon)

    # Keep the native reduction order. Fusing mean changes BF16 teacher targets.
    x, square = compiled_pointwise(_residual_square)(x, residual)
    variance = square.mean(-1, keepdim=True)
    return compiled_pointwise(_rms_scale)(x, variance, norm.weight, norm.variance_epsilon), x


def _teacher_forward(self, hidden_states, **kwargs):
    # Leave attention outside compiled regions for layerwise distillation hooks.
    x, _ = _teacher_norm(self.input_layernorm, hidden_states)
    mixed, _ = self.self_attn(hidden_states=x, **kwargs)
    x, residual = _teacher_norm(self.post_attention_layernorm, mixed, hidden_states)
    return residual + _gated_mlp(self.mlp, x)


def _teacher_attention_forward():
    # Bind RoPE only inside this teacher's Transformers forward. Keep attention
    # hooks, cache handling and backend dispatch intact, including for students
    # using the same Transformers class in the same process.
    from types import FunctionType
    from transformers.models.llama.modeling_llama import LlamaAttention, apply_rotary_pos_emb

    forward = LlamaAttention.forward
    if "apply_rotary_pos_emb" not in forward.__code__.co_names:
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
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer

    if model.config.hidden_act != "silu" or any(type(layer) is not LlamaDecoderLayer for layer in model.model.layers):
        raise ValueError("Teacher fusion requires Llama decoder layers with SiLU")
    from transformers.models.llama.modeling_llama import LlamaAttention

    attention_forward = _teacher_attention_forward()
    for layer in model.model.layers:
        if type(layer.self_attn) is LlamaAttention and "forward" not in vars(layer.self_attn):
            layer.self_attn.forward = MethodType(attention_forward, layer.self_attn)
        layer.forward = MethodType(_teacher_forward, layer)


def _stats_grad(x, mean, std, direct, dmean, dstd):
    # Preserve std_backward's BF16 rounding and zero-variance convention.
    width = x.shape[-1]
    grad = torch.where(std == 0, 0.0, dstd / (2 * std))
    var = (grad * (2.0 / (width - 1))) * (x - mean)
    return (var if direct is None else direct + var) + dmean / width


class _BranchStats(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        ctx.save_for_backward(x, mean, std)
        ctx.set_materialize_grads(False)
        return x, mean, std

    @staticmethod
    def backward(ctx, direct, dmean, dstd):
        return compiled_pointwise(_stats_grad)(*ctx.saved_tensors, direct, dmean, dstd)


class Normalize(nn.Module):
    def __init__(self, eps=1e-5):
        super().__init__()
        self.eps = eps

    def __repr__(self):
        return f"normalize(eps={self.eps})"

    def forward(self, out_attn, out_mamba):
        # Preserve native BF16 reduction order for both branches.
        scale = _scale_branches
        if self.training and out_attn.is_cuda and not torch.compiler.is_compiling():
            scale = compiled_pointwise(scale)
            if (out_attn.dtype == out_mamba.dtype == torch.bfloat16
                    and min(out_attn.size(-1), out_mamba.size(-1)) > 1):
                # Return the attention input too, so its direct gradient can be
                # accumulated before the mean gradient in the same kernel.
                attn = _BranchStats.apply(out_attn)
                _, mean, std = _BranchStats.apply(out_mamba)
                return scale(*attn, mean, std, self.eps)
        return scale(
            out_attn, out_attn.mean(-1, keepdim=True), out_attn.std(-1, keepdim=True),
            out_mamba.mean(-1, keepdim=True), out_mamba.std(-1, keepdim=True), self.eps,
        )


def _scale_branches(attention, mean_attn, std_attn, mean_mamba, std_mamba, eps):
    unit = (attention - mean_attn) / (std_attn + eps)
    return unit * (std_mamba + eps) + mean_mamba


class DoubleMixerBlock(nn.Module):
    """Retained attention slots followed by complementary recurrent slots."""

    def __init__(self, d_model, config, factory_kwargs, layer_idx, backbone_rope=None, **kwargs):
        super().__init__()
        self.d_model = d_model
        self.config = config
        self.layer_idx = layer_idx

        self.head_dim = config.ssm_layer.input.headdim
        self.ssm_heads = config.ssm_layer.input.n_v_heads
        self.att_heads = config.attn_layer.input.num_attention_heads
        ssm_input = dict(config.ssm_layer.input)
        if self.ssm_heads * self.head_dim != d_model or not 0 <= self.att_heads <= self.ssm_heads:
            raise ValueError("Expected one head slot per head_dim features")
        self.ssm_heads -= self.att_heads
        ssm_input.update(n_v_heads=self.ssm_heads, n_qk_heads=self.ssm_heads)
        self.mixer1 = None
        if self.ssm_heads:
            self.mixer1 = Registry(config.ssm_layer.name)(
                d_model=d_model, d_inner=self.head_dim * self.ssm_heads,
                layer_idx=layer_idx, **kwargs, **ssm_input, **factory_kwargs
            )

        # Attention
        attn_layer_name = config.attn_layer.name
        if self.att_heads > 0:
            AttnClass = Registry(attn_layer_name)
            self.mixer2 = AttnClass(
                d_model=self.d_model,
                layer_idx=layer_idx,
                **kwargs,
                backbone_rope=backbone_rope,
                **config.attn_layer.input,
                **factory_kwargs
            )

        if attn_layer_name == "LlamaAttention":
            RMSNorm = LlamaRMSNorm
            MLP = LlamaMLP
            MLPConfig = LlamaConfig
        elif attn_layer_name == "Qwen2Attention":
            RMSNorm = Qwen2RMSNorm
            MLP = Qwen2MLP
            MLPConfig = Qwen2Config
        else:
            raise ValueError(f"Attention layer {attn_layer_name} not supported")

        # Other components
        eps = config.input.get("norm_epsilon", 1e-5)
        self.input_layernorm = RMSNorm(hidden_size=self.d_model, eps=eps)
        self.post_attention_layernorm = RMSNorm(hidden_size=self.d_model, eps=eps)
        self.use_swiglu = config.input.mlp_act_fn == "silu"
        self.mlp = MLP(
            MLPConfig(
                hidden_size=self.d_model,
                intermediate_size=config.input.mlp_intermediate_size,
                hidden_act=config.input.mlp_act_fn,
            )
        )
        self.input_layernorm = apply_module_factory_kwargs(
            self.input_layernorm, factory_kwargs
        )
        self.post_attention_layernorm = apply_module_factory_kwargs(
            self.post_attention_layernorm, factory_kwargs
        )
        self.mlp = apply_module_factory_kwargs(self.mlp, factory_kwargs)

        self.normalize = Normalize()
        if self.att_heads:
            self.mixer2.self_attn.o_proj = nn.Identity()
        if self.ssm_heads:
            self.mixer1.out_proj = nn.Identity()
        self.out_proj = nn.Linear(d_model, d_model, bias=False, **factory_kwargs)

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        cache = {}
        for mixer in (self.mixer1, getattr(self, "mixer2", None)):
            if mixer is not None:
                cache.update(mixer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs))
        return cache

    def forward(
        self,
        hidden_states: Tensor,
        position_ids=None,
        position_embeddings=None,
        inference_params=None,
        **kwargs
    ):
        run_mlp = kwargs.pop("run_mlp_component", True)
        normalize = _residual_norm
        if self.training and hidden_states.is_cuda and not torch._dynamo.is_compiling():
            normalize = _compiled_residual_norm()
        x, _ = normalize(self.input_layernorm, hidden_states)
        options = dict(position_ids=position_ids, position_embeddings=position_embeddings,
                       inference_params=inference_params, **kwargs)
        # Both the output projection and visualization use attention-first order.
        recurrent = self.mixer1(x, **options) if self.ssm_heads else None
        attention = self.mixer2(x, **options) if self.att_heads else None
        branches = [part for part in (attention, recurrent) if part is not None]
        if len(branches) == 1:
            mixed = branches[0]["hidden_states"]
        else:
            r = recurrent["hidden_states"]
            mixed = torch.cat((self.normalize(attention["hidden_states"], r), r), dim=-1)
        mixed = self.out_proj(mixed)
        outputs = {}
        if options.get("return_mixer_matrix"):
            matrices = [part.get("transfer_matrix") for part in branches]
            if any(matrix is None for matrix in matrices):
                raise ValueError("Retrieval matrices require eager attention and a full sequence")
            outputs["transfer_matrix"] = torch.cat(matrices, dim=1) if len(matrices) > 1 else matrices[0]
        if not run_mlp:
            return dict(outputs, hidden_states=mixed.to(hidden_states.dtype))
        hidden_states, residual = normalize(self.post_attention_layernorm, mixed, hidden_states)
        if self.use_swiglu and self.training and hidden_states.is_cuda and not torch.compiler.is_compiling():
            # Keep projections visible to selective activation checkpointing.
            hidden_states = _gated_mlp(self.mlp, hidden_states)
        else:
            hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return dict(outputs, hidden_states=hidden_states)
