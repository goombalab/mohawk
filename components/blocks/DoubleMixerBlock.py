import torch.nn as nn
from torch import Tensor
import torch
from components.mlp import swiglu_mlp
from components.normalization import residual_norm
from utils.compilation import compiled_pointwise
from components.registry import Registry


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

        family = {"LlamaAttention": "LlamaBlock", "Qwen2Attention": "Qwen2Block"}
        decoder = Registry(family[attn_layer_name])
        self.input_layernorm, self.post_attention_layernorm, self.mlp = decoder.decoder_modules(
            d_model, config.input, factory_kwargs
        )
        self.use_swiglu = config.input.mlp_act_fn == "silu"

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
        x, _ = residual_norm(self.input_layernorm, hidden_states, training=self.training)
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
        if options.get("return_mixer_hidden_states"):
            outputs["mixer_hidden_states"] = mixed.to(hidden_states.dtype)
        if options.get("return_mixer_matrix"):
            matrices = [part.get("transfer_matrix") for part in branches]
            if any(matrix is None for matrix in matrices):
                raise ValueError("Retrieval matrices require eager attention and a full sequence")
            outputs["transfer_matrix"] = torch.cat(matrices, dim=1) if len(matrices) > 1 else matrices[0]
        if not run_mlp:
            return dict(outputs, hidden_states=mixed.to(hidden_states.dtype))
        hidden_states, residual = residual_norm(
            self.post_attention_layernorm, mixed, hidden_states, training=self.training
        )
        if self.use_swiglu and self.training and hidden_states.is_cuda and not torch.compiler.is_compiling():
            # Keep projections visible to selective activation checkpointing.
            hidden_states = swiglu_mlp(self.mlp, hidden_states)
        else:
            hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return dict(outputs, hidden_states=hidden_states)
