from contextlib import ExitStack
from functools import partial

import torch

from components.cores.attention import sequence_packing, teacher_options


def _capture_input(stack, layer, targets, index):
    def capture(module, args, kwargs):
        targets[index] = args[0] if args else kwargs["hidden_states"]

    handle = layer.register_forward_pre_hook(capture, with_kwargs=True)
    stack.callback(handle.remove)


@torch.no_grad()
def teacher_states(teacher, tokens, positions):
    """Return layer inputs and the last residual before the teacher's final norm."""
    model = getattr(teacher, "module", teacher)
    family = getattr(getattr(model, "config", None), "model_type", None)
    options = teacher_options(teacher, positions)
    if family not in ("llama", "qwen2", "phi", "falcon_mamba"):
        outputs = teacher(input_ids=tokens, output_hidden_states=True, output_attentions=False,
                          use_cache=False, **options)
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
        teacher(input_ids=tokens, use_cache=False, **options)
    if any(state is None for state in states):
        raise RuntimeError("Teacher did not produce every expected residual")
    return states, rope


def alignment_backward(student, teacher, tokens, cfg, positions=None):
    """Consume targets during the teacher forward, keeping only one quadratic target live."""
    from . import hidden_state_alignment, matrix_orientation

    alignment_layers = [i for i, layer in enumerate(student.module.backbone.layers)
                        if any(p.requires_grad for p in layer.parameters())]
    if not alignment_layers:
        raise ValueError("No recurrent layers to align")
    losses = []
    if positions is None:
        positions = torch.arange(tokens.size(1), device=tokens.device)[None]
    packing = sequence_packing(positions)
    match_matrices = cfg.DistillConfig.type == "matrix_orientation"
    kv_heads = teacher.module.config.num_key_value_heads

    residuals = {}

    def match(index, module, args, kwargs, output):
        inputs = residuals.pop(index)
        with torch.enable_grad():
            result = student(
                index, inputs.detach(), position_ids=positions, packing=packing, run_mlp_component=False,
                position_embeddings=kwargs.get("position_embeddings"),
                return_mixer_matrix=match_matrices,
            )
            if match_matrices:
                matrix = result["transfer_matrix"]
                target = matrix_orientation.matrix_target(
                    output[1], matrix.size(1), kv_heads, cfg.DistillConfig.get("head_mapping", "repeat")
                )
                loss = matrix_orientation.distance(matrix, target)
            else:
                loss = hidden_state_alignment.distance(result["hidden_states"], output[0])
            student.backward(loss / cfg.TrainConfig.accumulation_steps)
            losses.append(loss.detach())

    with ExitStack() as stack, torch.no_grad():
        stack.callback(student.module.set_forward_fn, student.module.forward_fn)
        student.module.set_forward_fn("_layer_forward")
        for i in alignment_layers:
            layer = teacher.module.model.layers[i]
            _capture_input(stack, layer, residuals, i)
            handle = layer.self_attn.register_forward_hook(partial(match, i), with_kwargs=True)
            stack.callback(handle.remove)
        teacher(input_ids=tokens, use_cache=False, logits_to_keep=1, **teacher_options(teacher, positions, packing))
    if len(losses) != len(alignment_layers):
        raise RuntimeError("Teacher did not produce every expected mixer target")
    return [torch.stack(losses).mean().item()]
