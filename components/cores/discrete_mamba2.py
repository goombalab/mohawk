from importlib.util import find_spec

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from transformers.activations import ACT2FN

# Importing the full FLA package can register unrelated Transformers models.
_HAS_FLA = find_spec("fla") is not None

try:
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
except ImportError:
    causal_conv1d_fn, causal_conv1d_update = None, None

try:
    from causal_conv1d.cpp_functions import causal_conv1d_fwd_function, causal_conv1d_bwd_function
except ImportError:
    causal_conv1d_fwd_function = None

try:
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
except ImportError:
    mamba_chunk_scan_combined = None

from utils.compilation import compiled_pointwise
from components.packing import sequence_packing
from .discrete_mamba2_ref import materialize_mixer
from .discrete_mamba2_ref import ssd_minimal_discrete as ref_ssd_minimal_discrete
from .discrete_mamba2_ref import step as ref_step

try:
    from mamba_ssm.ops.triton.selective_state_update import selective_state_update
except ImportError:
    selective_state_update = None

try:
    from mamba_ssm.ops.triton.layer_norm import RMSNorm
except ImportError:
    RMSNorm = None

from einops import repeat
from functools import partial

from components.initialization import init_weights


def _skip_gate(y, x, skip, z, bias):
    mixed = y + skip[:, None] * x
    return mixed.flatten(-2) * F.silu(z + bias)


def _fla_scan(x, A_log, B, C, cu_seqlens):
    """Discrete SSD uses unit input gain and a scalar log decay per head."""
    from fla.ops.simple_gla import chunk_simple_gla

    shape = x.shape
    if cu_seqlens is not None:
        x, A_log, B, C = (v.flatten(0, 1).unsqueeze(0) for v in (x, A_log, B, C))
    y, _ = chunk_simple_gla(
        q=C, k=B, v=x, g=-F.softplus(A_log.float()), scale=1.0, cu_seqlens=cu_seqlens,
    )
    return y.reshape(shape)


class _InputProjection(nn.Linear):
    """Keep the logical weight shape while aligning CUDA sequence strides."""

    def forward(self, input, *, keep_padding=False):
        pad = -self.out_features % 8
        if not pad or not input.is_cuda or input.ndim != 3:
            return super().forward(input)

        # Leave the padded stride intact for the channel-last causal convolution.
        # Single-token decoding uses the unpadded weights without a copy.
        weight = F.pad(self.weight, (0, 0, 0, pad))
        bias = F.pad(self.bias, (0, pad)) if self.bias is not None else None
        projected = F.linear(input, weight, bias)
        return projected if keep_padding else projected[..., :self.out_features]


class _ProjectedConv(torch.autograd.Function):
    """Write the convolution gradient directly into the padded projection gradient."""

    @staticmethod
    def forward(ctx, projected, weight, bias, seq_idx, inner, heads, silu, split=False):
        channels = weight.shape[0]
        x = projected[..., :channels].transpose(1, 2)
        ctx.save_for_backward(x, weight, bias, seq_idx)
        ctx.width, ctx.silu = projected.size(-1), silu
        # Depthwise channels are independent. Give FLA dense inputs directly.
        state = (channels - inner) // 2
        outputs = []
        start = 0
        for size in ((inner, state, state) if split else (channels,)):
            sl = slice(start, start + size)
            out = causal_conv1d_fwd_function(
                x[:, sl], weight[sl], None if bias is None else bias[sl],
                seq_idx, None, None, silu,
            )
            outputs.append(out.transpose(1, 2))
            start += size
        end = channels + inner
        return *outputs, projected[..., channels:end], projected[..., end:end + heads]

    @staticmethod
    def backward(ctx, *grads):
        *douts, dz, da = grads
        x, weight, bias, seq_idx = ctx.saved_tensors
        batch, channels, length = x.shape
        grad = x.new_empty(batch, length, ctx.width)
        weights, biases = [], []
        start = 0
        for dout in douts:
            sl = slice(start, start + dout.size(-1))
            dx = grad[..., sl].transpose(1, 2)
            dout = dout.transpose(1, 2)
            if dout.stride(2) != 1 and dout.stride(1) != 1:
                dout = dout.contiguous()
            _, dw, db, _ = causal_conv1d_bwd_function(
                x[:, sl], weight[sl], None if bias is None else bias[sl],
                dout, seq_idx, None, None, dx, False, ctx.silu,
            )
            weights.append(dw)
            if db is not None:
                biases.append(db)
            start = sl.stop
        # Only the small filter parameters need joining, never token gradients.
        if len(douts) > 1:
            dw = torch.cat(weights)
            db = torch.cat(biases) if biases else None
        end = channels + dz.size(-1)
        grad[..., channels:end].copy_(dz)
        grad[..., end:end + da.size(-1)].copy_(da)
        grad[..., end + da.size(-1):].zero_()
        return grad, dw, db, None, None, None, None, None


class Mixer(nn.Module):
    def __init__(
        self,
        d_model,
        d_inner=None,
        d_state=64,
        n_qk_heads=None,
        n_v_heads=32,
        d_conv=4,
        norm_cls="rms",
        activation="swish",
        bias=False,
        conv_bias=True,
        chunk_size=128,
        use_ref_impl=False,
        layer_idx=None,
        device='cpu',
        dtype=torch.float32,
        initializer: dict = None,
        n_layer=1,
        **kwargs, # Absorb kwarg for general module
    ):
        """
        See the class .kernel.SSKernel for the kernel constructor which accepts kernel_args.
        Relevant options that are worth considering and tuning include "mode" + "measure", "dt_min", "dt_max", "lr"

        Other options are all experimental and should not need to be configured
        """
        super().__init__()
        self.rotary_emb = None
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = self.d_model if d_inner is None else d_inner
        self.n_v_heads = n_v_heads
        self.n_qk_heads = n_qk_heads if n_qk_heads is not None else self.n_v_heads
        self.headdim = self.d_inner // self.n_v_heads
        assert self.n_v_heads == self.d_inner // self.headdim
        assert self.d_inner % self.headdim == 0
        assert self.n_v_heads % self.n_qk_heads == 0
        self.norm_cls = norm_cls
        self.activation = activation
        self.chunk_size = chunk_size
        self.use_ref_impl = use_ref_impl
        self.layer_idx = layer_idx
        self.bias = bias
        self.weight_init_cfg = initializer
        self.factory_kwargs = {"device": device, "dtype": dtype}

        # Projections
        self.in_proj = _InputProjection(
            self.d_model,
            2 * self.d_inner + 2 * self.n_qk_heads * self.d_state + self.n_v_heads,
            bias=bias,
            **self.factory_kwargs,
        )
        

        # Convolutional layer
        conv_dim = self.d_inner + 2 * self.n_qk_heads * self.d_state
        self.conv_bias = conv_bias
        self.conv1d = nn.Conv1d(
            in_channels=conv_dim,
            out_channels=conv_dim,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=conv_dim,
            padding=d_conv - 1,
            **self.factory_kwargs,
        )

        # Activation after conv
        if self.activation in [None, "id", "identity", "linear", "none"]:
            self.act = nn.Identity()
        else:
            self.act = ACT2FN[self.activation]

        # D "skip" parameter
        self.D = nn.Parameter(torch.ones(self.n_v_heads, **self.factory_kwargs))
        self.D._optim = {"weight_decay": 0.0}

        # Norm before out_proj
        if self.norm_cls in ["rms", "rmsnorm"]:
            assert RMSNorm is not None
            self.norm = RMSNorm(self.d_inner, eps=1e-5, **self.factory_kwargs)
        elif self.norm_cls in ["layer", "layernorm"]:
            self.norm = nn.LayerNorm(self.d_inner, eps=1e-5, **self.factory_kwargs)
        elif self.norm_cls in ["none", "identity"]:
            self.norm = nn.Identity()
        else:
            raise ValueError(f"Unknown norm class {self.norm_cls}")

        # out_proj
        self.out_proj = nn.Linear(
            self.d_inner, self.d_model, bias=bias, **self.factory_kwargs
        )

        # Initializations
        self.apply(
            partial(
                init_weights,
                n_layer=n_layer,
            )
        )
        self.init_z()
        self.init_conv1d()
        self.init_out_proj()

    def forward(self, 
                u: torch.Tensor,
                position_ids: torch.Tensor = None,
                return_mixer_matrix=False, 
                inference_params=None,
                return_transfer_factors=False,
                **kwargs):
        """
        u: (B, L, D)
        Returns: same shape as u
        """
        outputs = {}
        # assert state is None
        batch, seqlen, dim = u.shape

        state = None
        chunk_size = self.chunk_size
        use_ref_impl = self.use_ref_impl
        if inference_params is not None:
            # States are updated inplace
            state = self._get_states_from_cache(inference_params, batch)
            if inference_params.seqlen_offset > 0:
                # A single step
                u = u.squeeze(1) if len(u.shape) == 3 else u
                if self.rotary_emb is not None and position_ids is None:
                    position_ids = torch.full((batch, 1), inference_params.seqlen_offset, device=u.device)
                out, _ = self.step(u, state, position_ids=position_ids, position_embeddings=kwargs.get("position_embeddings"))
                out = out.unsqueeze(1) if len(u.shape) == 2 else out
                return {"hidden_states": out}

        packing = kwargs.get("packing")
        if packing is None:
            packing = sequence_packing(position_ids)
        seq_idx = packing.seq_idx
        use_fla = (
            state is None and (self.training or seq_idx is not None) and u.is_cuda and not use_ref_impl
            and _HAS_FLA and self.n_v_heads == self.n_qk_heads
            # FLA's 16-bit value gradient requires even key and value widths.
            and self.d_state % 2 == 0 and self.headdim % 2 == 0
        )
        # Padding a cached scan would advance its final state past the prompt.
        padded_len = seqlen
        if not use_fla and state is None and not return_transfer_factors:
            padded_len += -seqlen % chunk_size
        if padded_len > seqlen:
            u = F.pad(u, (0, 0, 0, padded_len - seqlen))

        if seq_idx is not None:
            if state is not None:
                raise ValueError("Packed prefill with a shared inference cache is unsupported")
            seq_idx = seq_idx.expand(batch, -1)
            if padded_len > seqlen:
                seq_idx = torch.cat((seq_idx, seq_idx[:, -1:].expand(-1, padded_len - seqlen)), dim=1)
            seq_idx = seq_idx.contiguous()

        channels = self.conv1d.in_channels
        state_width = self.n_qk_heads * self.d_state
        if (self.training and u.is_cuda and state is None and channels % 8 == 0
                and self.activation in ("silu", "swish", "identity")
                and causal_conv1d_fwd_function is not None and not torch.compiler.is_compiling()):
            *parts, z, A_log = _ProjectedConv.apply(
                self.in_proj(u, keep_padding=True), self.conv1d.weight.squeeze(1),
                self.conv1d.bias, seq_idx, self.d_inner, self.n_v_heads, self.activation != "identity",
                use_fla and self.d_inner % 8 == 0 and state_width % 8 == 0,
            )
        else:
            xBC, z, A_log = self._project(u)
            if state is not None:
                # If we just take xBC[:, :, -self.d_conv :], it will error if seqlen < self.d_conv
                # Instead F.pad will pad with zeros if seqlen < self.d_conv, and truncate otherwise.
                xBC_t = rearrange(xBC[:, :seqlen, :], "b l d -> b d l")
                state["conv"].copy_(
                    F.pad(xBC_t, (self.d_conv - xBC_t.shape[-1], 0))
                )  # Update state (B D W)

            # Convolutional layer
            parts = (self.convolutional_forward(xBC, padded_len, seq_idx),)

        x, B, C = self._heads(*parts)

        if self.rotary_emb is not None:
            x, B = self._rotate(x, B, position_ids, kwargs.get("position_embeddings"))

        if return_transfer_factors:
            # FSDP can reshard the parameter as soon as forward returns.
            # Clone only the small skip vector, preserving its gradient edge.
            return {"transfer_factors": dict(A_log=A_log[:, :seqlen], B=B[:, :seqlen],
                                             C=C[:, :seqlen], D=self.D.clone())}

        # The combined kernel masks states but subtracts decay prefix sums
        # spanning documents. Use per-document FLA offsets or the masked SSD.
        use_reference = use_ref_impl or not u.is_cuda or (
            not use_fla and (seq_idx is not None or mamba_chunk_scan_combined is None)
        )
        if return_mixer_matrix:
            outputs["transfer_matrix"] = materialize_mixer(
                A_log[:, :seqlen], B[:, :seqlen], C[:, :seqlen], self.D, seq_idx=packing.seq_idx
            )

        if use_reference and self.n_v_heads != self.n_qk_heads:
            groups = self.n_v_heads // self.n_qk_heads
            B = B.repeat_interleave(groups, dim=2)
            C = C.repeat_interleave(groups, dim=2)

        if use_fla:
            cu = packing.offsets(batch, seqlen)
            result = _fla_scan(x, A_log, B, C, cu)
        elif use_reference and state is not None:
            # Carry the exact last state across bounded chunks, including a short tail.
            outputs_by_chunk = []
            final = None
            for start in range(0, seqlen, chunk_size):
                span = slice(start, start + chunk_size)
                y, final = ref_ssd_minimal_discrete(
                    X=x[:, span], A_log=-F.softplus(A_log[:, span]).to(B.dtype),
                    B=B[:, span], C=C[:, span], block_len=x[:, span].size(1), initial_states=final,
                )
                outputs_by_chunk.append(y)
            result = torch.cat(outputs_by_chunk, dim=1), final
        elif use_reference:
            result = ref_ssd_minimal_discrete(
                X=x, A_log=-F.softplus(A_log).to(B.dtype), B=B, C=C,
                block_len=chunk_size, seq_idx=seq_idx,
            )
        else:
            scale = F.softplus(A_log).to(x.dtype).unsqueeze(-1)
            result = mamba_chunk_scan_combined(
                x=x / scale,
                dt=A_log,
                dt_softplus=True,
                A=-torch.ones(self.n_v_heads, device=A_log.device),
                B=B,
                C=C,
                chunk_size=chunk_size,
                seq_idx=seq_idx,
                return_final_states=(state is not None),
            )


        if state is not None:
            y, ssm_state = result
            state["ssm"].copy_(ssm_state)
        else:
            y = result[0] if isinstance(result, tuple) else result

        out = self._output(y, x, z)
        outputs["hidden_states"] = out[:, :seqlen, :]

        return outputs

    def step(self, u, state, **kwargs):
        """
        u: (B D)
        state: dict of states
        Returns: same shape as u
        """

        xBC, z, A_log = self._project(u)
        xBC, conv_state = self.convolutional_step(xBC, state["conv"])
        state["conv"].copy_(conv_state)
        x, B, C = self._heads(xBC)
        if self.rotary_emb is not None:
            x, B = self._rotate(x[:, None], B[:, None], kwargs.get("position_ids"), kwargs.get("position_embeddings"))
            x, B = x[:, 0], B[:, 0]

        if self.use_ref_impl or not x.is_cuda or selective_state_update is None:
            y, ssm_state = ref_step(
                x=x,
                B=B,
                C=C,
                A_log=A_log,
                state=state,
            )
            state["ssm"].copy_(ssm_state)
        else:
            zeros = torch.zeros((self.n_v_heads, self.headdim), device=A_log.device).to(dtype=x.dtype)
            ones = torch.ones((self.n_v_heads, self.headdim, self.d_state), device=A_log.device).to(dtype=x.dtype)
            y = selective_state_update(
                x=x/F.softplus(A_log).to(x.dtype).unsqueeze(-1),
                dt=repeat(A_log, "b h -> b h p", p=self.headdim),
                dt_softplus=True,
                A=-ones,
                B=B,
                C=C,
                state=state["ssm"], # will be updated in place
                dt_bias=zeros,
                D=zeros,
            )

        return self._output(y, x, z), state

    def _project(self, u):
        return self.in_proj(u).split((self.conv1d.in_channels, self.d_inner, self.n_v_heads), dim=-1)

    @property
    def _xbc_sizes(self):
        state = self.n_qk_heads * self.d_state
        return self.d_inner, state, state

    def _heads(self, *parts):
        # Fused convolutions can already return separate X, B and C tensors.
        x, B, C = parts if len(parts) == 3 else parts[0].split(self._xbc_sizes, -1)
        return (x.unflatten(-1, (self.n_v_heads, self.headdim)),
                B.unflatten(-1, (self.n_qk_heads, self.d_state)),
                C.unflatten(-1, (self.n_qk_heads, self.d_state)))

    def _output(self, y, x, z):
        ignored = getattr(self, "ignore_heads", ())
        if isinstance(self.norm, nn.Identity) and not len(ignored):
            gate = _skip_gate
            if self.training and y.is_cuda and not torch.compiler.is_compiling():
                gate = compiled_pointwise(_skip_gate)
            y = gate(y, x, self.D, z, self.z_bias)
        else:
            y = y + self.D[:, None] * x
            if len(ignored):
                y[..., ignored, :] = 0.0
            y = y.flatten(-2)
            if self.norm_cls in ["rms", "rmsnorm"]:
                y = self.norm(y, z)
            else:
                y = self.norm(y) * F.silu(z + self.z_bias)

        return self.out_proj(y)

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        device = self.in_proj.weight.device
        if dtype is None and torch.is_autocast_enabled(device.type):
            dtype = torch.get_autocast_dtype(device.type)
        # conv_state:
        conv_dtype = self.conv1d.weight.dtype if dtype is None else dtype
        conv_state = torch.zeros(
            batch_size,
            self.d_conv,
            self.conv1d.weight.shape[0],
            device=device,
            dtype=conv_dtype,
        ).transpose(1, 2)
        # ssm_state:
        ssm_dtype = self.in_proj.weight.dtype if dtype is None else dtype
        ssm_state = torch.zeros(
            batch_size,
            self.n_v_heads,
            self.headdim,
            self.d_state,
            device=device,
            dtype=ssm_dtype,
        )
        return {"conv": conv_state, "ssm": ssm_state}

    def _get_states_from_cache(
        self, inference_params, batch_size, initialize_states=False
    ):
        """
        conv_state: (batch, d_conv, conv1d.weight.shape[0])
        ssm_state: (batch, n_qk_heads, headdim, d_state)
        """
        assert self.layer_idx is not None
        # Allocate memory if not exists
        if self.layer_idx not in inference_params.key_value_memory_dict:
            inference_params.key_value_memory_dict[
                self.layer_idx
            ] = self.allocate_inference_cache(
                batch_size, inference_params.max_seqlen
            )
        # Get states
        states = inference_params.key_value_memory_dict[self.layer_idx]
        if initialize_states:
            states["conv"].zero_()
            states["ssm"].zero_()
        return states

    def convolutional_forward(self, xBC, padded_len, seq_idx=None):
        xBC_fast = xBC.transpose(1, 2)
        fast_conv_supported = (
            xBC.is_cuda and causal_conv1d_fn is not None
            and self.activation in ["silu", "swish", "identity"]
            and xBC_fast.stride(0) % 8 == 0
            and xBC_fast.stride(2) % 8 == 0
        )
        if not fast_conv_supported and seq_idx is not None:
            # Keep the same depthwise convolution, resetting history per document.
            rows = []
            for row, ids in zip(xBC, seq_idx, strict=True):
                cuts = (ids[1:] != ids[:-1]).nonzero().flatten() + 1
                parts = row.tensor_split(cuts.cpu())
                rows.append(torch.cat([self.convolutional_forward(part[None], len(part)) for part in parts], dim=1))
            return torch.cat(rows)
        if not fast_conv_supported:
            xBC = self.act(
                self.conv1d(xBC.transpose(1, 2))[..., :padded_len].transpose(1, 2)
            )
        else:
            xBC = causal_conv1d_fn(
                xBC_fast,
                rearrange(self.conv1d.weight, "d 1 w -> d w"),
                self.conv1d.bias,
                seq_idx=seq_idx,
                activation=None if self.activation == "identity" else self.activation,
            ).transpose(1, 2)
        return xBC

    def convolutional_step(self, xBC, conv_state):
        # Convolutional layer
        conv_state = conv_state.to(xBC.dtype)
        if xBC.is_cuda and causal_conv1d_update:
            # from causal_conv1d.causal_conv1d_interface import causal_conv1d_update_ref
            xBC = causal_conv1d_update(
                xBC,
                conv_state,
                rearrange(self.conv1d.weight, "d 1 w -> d w"),
                self.conv1d.bias,
                self.activation if self.activation != "identity" else None,
            )
        else:
            conv_state.copy_(
                torch.roll(conv_state, shifts=-1, dims=-1)
            )  # Update state (B D W)
            conv_state[:, :, -1] = xBC
            xBC = torch.sum(
                conv_state * rearrange(self.conv1d.weight, "d 1 w -> d w"), dim=-1
            )  # (B D)
            if self.conv_bias:
                xBC = xBC + self.conv1d.bias
            xBC = self.act(xBC).to(xBC.dtype)  # Some activations change dtype

        return xBC, conv_state


    ##################################################################################
    ############################ PARAMETER INITIALIZATION ############################
    ##################################################################################

    @torch.no_grad()
    def init_z(self):
        mode = self.weight_init_cfg["z"]
        self.z_bias = 0
        if mode == "default":
            return
        if mode not in ("identity", "zeros"):
            raise ValueError(f"Unknown gate initialization: {mode}")
        start = sum(self._xbc_sizes)
        self.in_proj.weight[start:start + self.d_inner].zero_()
        if mode == "identity":
            self.z_bias = nn.Parameter(torch.full((self.d_inner,), 1.278464542761, **self.factory_kwargs))

    def input_projection_views(self, parameter):
        """Return X, B and C views, leaving gate and decay rows untouched."""
        return parameter[:sum(self._xbc_sizes)].split(self._xbc_sizes)

    @torch.no_grad()
    def init_out_proj(self):
        mode = self.weight_init_cfg["out"]
        # The shared initializer already applies depth-scaled Kaiming.
        if mode == "zeros":
            self.out_proj.weight.zero_()
        elif mode not in ("default", "kaiming"):
            raise ValueError(f"Unknown output initialization: {mode}")

    @torch.no_grad()
    def init_conv1d(self):
        mode = self.weight_init_cfg["convolution"]
        if mode == "default":
            return
        if mode == "ones":
            self.conv1d.weight.fill_(1)
        elif mode == "identity":
            self.conv1d.weight.zero_()[..., -1].fill_(1)
        else:
            raise ValueError(f"Unknown convolution initialization: {mode}")
        if self.conv1d.bias is not None:
            self.conv1d.bias.zero_()


class RotaryMixer(Mixer):
    """Rotate values and input-state projections before the shared SSD recurrence."""

    def __init__(self, d_model, expand=1, **kwargs):
        from components.cores.attention import ROPE_FIELDS
        from transformers import LlamaConfig
        from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

        kwargs.setdefault("d_inner", d_model * expand)
        super().__init__(d_model=d_model, **kwargs)
        if self.headdim != self.d_state or self.headdim % 2:
            raise ValueError("Rotary SSD requires equal, even head and state dimensions")
        config = LlamaConfig(
            hidden_size=self.d_inner, num_attention_heads=self.n_v_heads, head_dim=self.headdim,
            **{k: kwargs[k] for k in ROPE_FIELDS if k in kwargs},
        )
        self.rotary_emb = LlamaRotaryEmbedding(config, device=kwargs.get("device"))

    def _rotate(self, x, B, positions, embeddings):
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

        # Alignment may supply teacher embeddings with a different head width.
        if embeddings is None or embeddings[0].size(-1) != self.rotary_emb.inv_freq.numel() * 2:
            if positions is None:
                positions = torch.arange(x.size(1), device=x.device)[None]
            embeddings = self.rotary_emb(x, positions)
        cos, sin = embeddings
        pad = x.size(1) - cos.size(1)
        if pad:
            cos = F.pad(cos, (0, 0, 0, pad), value=1)
            sin = F.pad(sin, (0, 0, 0, pad))
        width = cos.size(-1)
        q, k = apply_rotary_pos_emb(x[..., :width], B[..., :width], cos, sin, unsqueeze_dim=2)
        if width == self.headdim:
            return q, k
        return torch.cat((q, x[..., width:]), -1), torch.cat((k, B[..., width:]), -1)
