from components.cores.attention import teacher_options
from contextlib import ExitStack
from functools import partial

import torch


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
    match_matrices = cfg.DistillConfig.type == "matrix_orientation"
    kv_heads = teacher.module.config.num_key_value_heads

    residuals = {}

    def capture_input(index, module, args, kwargs):
        residuals[index] = args[0] if args else kwargs["hidden_states"]

    def match(index, module, args, kwargs, output):
        inputs = residuals.pop(index)
        with torch.enable_grad():
            result = student(
                index, inputs.detach(), position_ids=positions, run_mlp_component=False,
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
            # Capture the raw residual stream before normalization.
            handle = layer.register_forward_pre_hook(
                partial(capture_input, i), with_kwargs=True
            )
            stack.callback(handle.remove)
            handle = layer.self_attn.register_forward_hook(partial(match, i), with_kwargs=True)
            stack.callback(handle.remove)
        teacher(input_ids=tokens, use_cache=False, logits_to_keep=1, **teacher_options(teacher, positions))
    if len(losses) != len(alignment_layers):
        raise RuntimeError("Teacher did not produce every expected mixer target")
    return [torch.stack(losses).mean().item()]
