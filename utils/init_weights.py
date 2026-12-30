import torch
from utils.logging import logger
from utils.config import Config
from utils.retrieval import transfer_heads
from utils.weights_utils import get_model_weights, load_standard_weights


@torch.no_grad()
def init_ssm_from_attention_layer(mixer, attention, head_dim):
    """Transfer V, K, Q into X, B, C. Validate the whole layer before copying."""
    if head_dim != mixer.headdim or head_dim != mixer.d_state:
        raise ValueError("Attention and recurrent head dimensions must match")
    q = attention["q_proj.weight"]
    k = attention["k_proj.weight"]
    v = attention["v_proj.weight"]
    if k.shape != v.shape or not k.size(0) or k.size(0) % head_dim or q.size(0) % k.size(0):
        raise ValueError("Incompatible grouped-query projections")

    copies = []
    loaded = []
    for kind in ("weight", "bias"):
        packed = getattr(mixer.in_proj, kind)
        if packed is not None:
            targets = mixer.input_projection_views(packed)
            for name, target in zip(("v", "k", "q"), targets, strict=True):
                source = attention.get(f"{name}_proj.{kind}")
                if source is None:
                    continue
                if name != "q" and source.size(0) != target.size(0):
                    if source.size(0) != k.size(0) or target.size(0) % k.size(0):
                        raise ValueError("Incompatible grouped-query projections")
                    heads = source.unflatten(0, (-1, head_dim))
                    source = heads.repeat_interleave(target.size(0) // k.size(0), 0).flatten(0, 1)
                copies.append((target, source))
                if f"in_proj.{kind}" not in loaded:
                    loaded.append(f"in_proj.{kind}")
        out = getattr(mixer.out_proj, kind)
        if out is not None and (kind == "weight" or "o_proj.bias" in attention):
            copies.append((out, attention[f"o_proj.{kind}"]))
            loaded.append(f"out_proj.{kind}")
    if any(target.shape != source.shape for target, source in copies):
        raise ValueError("Incompatible attention projection shapes")
    for target, source in copies:
        target.copy_(source)
    return loaded


@torch.no_grad()
def initialize_from_teacher(student, teacher, options=None):
    """Load shared weights once. Split-head projections require a head permutation."""
    layers = student.backbone.layers
    if len(layers) != len(teacher.model.layers):
        raise ValueError("Student and initialization teacher must have the same depth")
    shared = ["backbone.embedding.", "backbone.final_layernorm.", ".input_layernorm.",
              ".post_attention_layernorm.", ".mlp."]
    if isinstance(student.lm_head, torch.nn.Module):
        shared.append("lm_head.")
    for i, block in enumerate(layers):
        if hasattr(getattr(block, "mixer", None), "self_attn"):
            shared.append(f"layers.{i}.mixer.self_attn.")

    mapping = dict(rename={"model.": "backbone.", "embed_tokens.": "embedding.",
                           ".norm.": ".final_layernorm.", ".self_attn.": ".mixer.self_attn."},
                   white_list=shared, allow_unexpected_keys=False)
    mapping.update(options or {})
    item = Config(state_dict=teacher.state_dict(), **mapping)
    _, _, missing = load_weights(student, model_dtype=student.backbone.embedding.weight.dtype,
                                 load_cfgs=[item])
    if not options and any(key in name for key in shared for name in missing):
        raise ValueError("Teacher is missing required shared student weights")
    for block, original in zip(layers, teacher.model.layers, strict=True):
        if hasattr(block, "att_heads"):
            transfer_heads(block, original.self_attn, block.config.heads)


def load_weights(model, model_dtype, load_cfgs):
    """Apply checkpoint and transfer entries in the configured order."""
    loaded, missing = set(), set()
    for entry in load_cfgs:
        item = Config(**entry) if isinstance(entry, dict) else entry
        kind = item.get("type", "weights_loader")
        if kind == "init_ssm_from_attention":
            keys = initialize_ssm_from_attention(model, item.path, model_dtype)
        elif kind in ("weights_loader", None):
            if item.get("path") is None and "state_dict" not in item:
                continue
            keys, absent = load_standard_weights(model, item, model_dtype)
            missing.update(absent)
        else:
            raise ValueError(f"Unknown loader type: {kind}. Supported: 'weights_loader', 'init_ssm_from_attention'")
        loaded.update(keys)
    logger.info(f"Loaded {len(loaded)} keys in total.")
    return model, list(loaded), list(missing - loaded)


def initialize_ssm_from_attention(model, source, model_dtype):
    """Transfer compatible attention projections into recurrent layers."""
    from utils.build_model import attention_head_dim

    head_dim = attention_head_dim(source)
    teacher_weights = get_model_weights(source, model_dtype)
    if hasattr(model, 'backbone'):
        student_layers = model.backbone.layers
        layer_prefix = "backbone.layers"
    elif hasattr(model, 'model'):
        student_layers = model.model.layers
        layer_prefix = "model.layers"
    else:
        raise ValueError("Could not find layers in student model (expected 'backbone' or 'model')")

    loaded = []
    transferred = 0
    for index, layer in enumerate(student_layers):
        if not hasattr(getattr(layer, "mixer", None), "input_projection_views"):
            continue
        for root in ("model.layers", "layers", "backbone.layers"):
            prefix = f"{root}.{index}.self_attn."
            if prefix + "q_proj.weight" in teacher_weights:
                break
        else:
            raise ValueError(f"Missing attention weights for recurrent layer {index}")
        attention = {key[len(prefix):]: value for key, value in teacher_weights.items()
                     if key.startswith(prefix)}
        keys = init_ssm_from_attention_layer(layer.mixer, attention, head_dim)
        transferred += 1
        loaded.extend(f"{layer_prefix}.{index}.mixer.{name}" for name in keys)
    logger.info(f"Initialized {transferred}/{len(student_layers)} SSM layers from {source}")
    return loaded
