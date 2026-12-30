from contextlib import ExitStack
from functools import partial

import torch

from components.cores.discrete_mamba2 import Mixer
from components.cores.attention import teacher_options
from components.cores.discrete_mamba2_ref import materialize_mixer
from components.packing import sequence_packing
from distill.losses import matrix_distance, hidden_state_distance
from distill.targets import matrix_head_mapping, matrix_target
from components.teacher import attention_backend, teacher_forward
from kernels import orientation_backend


def _capture_input(stack, layer, targets, index):
    def capture(module, args, kwargs):
        targets[index] = args[0] if args else kwargs["hidden_states"]

    handle = layer.register_forward_pre_hook(capture, with_kwargs=True)
    stack.callback(handle.remove)


@torch.no_grad()
def teacher_states(teacher, tokens, positions, packing=None):
    """Return layer inputs and the last residual before the teacher's final norm."""
    model = getattr(teacher, "module", teacher)
    family = getattr(getattr(model, "config", None), "model_type", None)
    options = {}
    if family not in ("llama", "qwen2", "phi", "falcon_mamba"):
        outputs = teacher_forward(
            teacher, tokens, positions, packing, output_hidden_states=True, output_attentions=False, use_cache=False,
        )
        states = getattr(outputs, "hidden_states", None)
        if states is None:
            states = getattr(outputs, "all_hidden_states", None)
        return states, getattr(outputs, "position_embeddings", None)

    rope = None

    def capture_rope(module, args, output):
        nonlocal rope
        rope = output

    with ExitStack() as stack:
        if family == "falcon_mamba":
            backbone = model.backbone
            norm = backbone.norm_f
        else:
            backbone = model.model
            norm = backbone.final_layernorm if family == "phi" else backbone.norm
            stack.callback(backbone.rotary_emb.register_forward_hook(capture_rope).remove)
            options["logits_to_keep"] = 1

        states = [None] * (len(backbone.layers) + 1)
        for index, layer in enumerate(backbone.layers):
            _capture_input(stack, layer, states, index)
        _capture_input(stack, norm, states, -1)
        teacher_forward(teacher, tokens, positions, packing, use_cache=False, **options)
    if any(state is None for state in states):
        raise RuntimeError("Teacher did not produce every expected residual")
    return states, rope


def _teacher_attention(module, query, key, value, attention_mask, *, scaling, matrix_docs, **kwargs):
    from kernels.matrix_orientation import teacher_attention

    if attention_mask is not None:
        raise ValueError("Tiled orientation uses document IDs instead of dense attention masks")
    return teacher_attention(query, key, value, scaling, matrix_docs)


def _matrix_backend(student, teacher, indices, cfg, tokens):
    config = teacher.module.config
    if (not cfg.DistillConfig.get("fused_matrix", True)
            or config.model_type not in ("llama", "phi")
            or config._attn_implementation != "eager" or teacher.module.training
            or not all(w.mixed_precision or w.model_dtype == torch.bfloat16 for w in (student, teacher))):
        return None
    width = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    mixers = [getattr(student.module.backbone.layers[i], "mixer", None) for i in indices]
    if any(not isinstance(m, Mixer) or m.n_v_heads != m.n_qk_heads for m in mixers):
        return None
    return orientation_backend(tokens.device, width, [m.d_state for m in mixers])


def alignment_backward(student, teacher, tokens, cfg, positions=None, mask=None, *, match_matrices=False):
    """Consume targets during the teacher forward, keeping at most one quadratic target live."""
    options = cfg.get("DistillConfig", {})
    alignment_layers = [i for i, layer in enumerate(student.module.backbone.layers)
                        if not options.get("mixer_only") or any(p.requires_grad for p in layer.parameters())]
    if not alignment_layers:
        raise ValueError("No recurrent layers to align")
    losses = []
    if positions is None:
        positions = torch.arange(tokens.size(1), device=tokens.device)[None]
    packing = sequence_packing(positions)
    model = getattr(teacher, "module", teacher)
    kv_heads = getattr(getattr(model, "config", None), "num_key_value_heads", None)
    layers = getattr(getattr(model, "model", None), "layers", None)
    backend = _matrix_backend(student, teacher, alignment_layers, cfg, tokens) if match_matrices and layers is not None else None
    fused = backend is not None
    mapping = options.get("head_mapping", "repeat")
    if fused:
        cu = packing.offsets(*tokens.shape)
        docs = packing.seq_idx
        if docs is not None:
            docs = docs.expand_as(tokens).contiguous()
        if mask is not None:
            mask = mask.to(device=tokens.device, dtype=torch.bool).contiguous()
    residuals = {}

    def match(index, inputs, output, rope=None):
        mixer = getattr(student.module.backbone.layers[index], "mixer", None)
        factors_only = match_matrices and isinstance(mixer, Mixer)
        with torch.enable_grad():
            result = student(
                layer_idx=index, hidden_states=inputs.detach(), position_ids=positions, packing=packing, run_mlp_component=False,
                position_embeddings=rope,
                return_mixer_matrix=match_matrices and not factors_only, return_transfer_factors=factors_only,
            )
            if fused:
                factors = result["transfer_factors"]
                mode = matrix_head_mapping(model.config.num_attention_heads, factors["A_log"].size(-1),
                                           kv_heads, mapping)
                loss = backend.matrix_loss(
                    factors["A_log"], factors["B"], factors["C"], factors["D"],
                    teacher=output[1], docs=docs, mask=mask, append_mean=mode == "append_group_mean", cu_seqlens=cu,
                )
            elif match_matrices:
                matrix = (materialize_mixer(**result["transfer_factors"], seq_idx=packing.seq_idx)
                          if factors_only else result["transfer_matrix"])
                target = matrix_target(
                    output[1], matrix.size(1), kv_heads, mapping
                )
                loss = matrix_distance(matrix, target, mask)
            else:
                loss = hidden_state_distance(result["hidden_states"], output[0], mask)
            with torch.autocast(tokens.device.type, enabled=False):
                student.backward(loss / cfg.TrainConfig.get("accumulation_steps", 1))
            losses.append(loss.detach())

    def capture(index, module, args, kwargs, output):
        match(index, residuals.pop(index), output, kwargs.get("position_embeddings"))

    with ExitStack() as stack, torch.no_grad():
        if layers is None:
            # External teachers without decoder hooks expose only full outputs.
            outputs = teacher_forward(
                teacher, tokens, positions, packing, output_hidden_states=True, output_attentions=True, use_cache=False,
            )
            states = getattr(outputs, "hidden_states", None) or outputs.all_hidden_states
            matrices = getattr(outputs, "attentions", None) or outputs.all_transfer_matrices
            for i in alignment_layers:
                match(i, states[i], (None, matrices[i]))
        else:
            for i in alignment_layers:
                layer = layers[i]
                _capture_input(stack, layer, residuals, i)
                handle = layer.self_attn.register_forward_hook(partial(capture, i), with_kwargs=True)
                stack.callback(handle.remove)
            if fused:
                stack.enter_context(attention_backend(model, "mohawk_orientation", _teacher_attention))
                options = dict(position_ids=positions, matrix_docs=docs)
            else:
                options = teacher_options(teacher, positions, packing, batch_size=tokens.size(0))
            teacher(input_ids=tokens, use_cache=False, logits_to_keep=1, **options)
    if len(losses) != len(alignment_layers):
        raise RuntimeError("Teacher did not produce every expected mixer target")
    return [torch.stack(losses).mean().item()]


def layer_distances(student, teacher, tokens, positions, gap=1, mask=None, *, backward=None):
    """Run each student layer group from the corresponding teacher residual."""
    depth = len(student.module.backbone.layers)
    if gap < 1 or depth % gap:
        raise ValueError("hstates_gap must be a positive divisor of student depth")
    packing = sequence_packing(positions)
    states, rope = teacher_states(teacher, tokens, positions, packing)
    if states is None or len(states) <= depth:
        raise ValueError("Teacher must return the input and each student layer's target")

    # Each group has an independent teacher input. Complete its reduction
    # before another forward resets DDP's unused-parameter bookkeeping.
    stride = gap if backward is not None else 1
    losses = []
    for start in range(0, depth, gap):
        hidden = states[start].to(tokens.device)
        for index in range(start, start + gap, stride):
            hidden = student(
                layer_idx=index, layer_count=stride, position_ids=positions, position_embeddings=rope, packing=packing,
                hidden_states=hidden, return_mixer_matrix=False, return_hidden_states=False,
            )["hidden_states"]
        loss = hidden_state_distance(hidden, states[start + gap].to(tokens.device), mask)
        if backward is not None:
            backward(loss)
        losses.append(loss.detach())
    return losses
