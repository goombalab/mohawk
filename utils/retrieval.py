import json
import torch


HEAD_RANKINGS = {
    "meta-llama/Llama-3.2-1B-Instruct": [
        (9, 25), (4, 4), (10, 26), (0, 20), (8, 20), (8, 19), (8, 16), (7, 22), (10, 20), (5, 5),
        (7, 13), (11, 8), (1, 28), (4, 26), (5, 18), (5, 31), (0, 7), (3, 29), (10, 9), (6, 31),
        (8, 21), (5, 27), (6, 15), (15, 14), (8, 30), (9, 12), (3, 8), (4, 6), (5, 4), (0, 11),
        (3, 15), (5, 1), (5, 13), (4, 11), (12, 3), (0, 3), (3, 16), (5, 17), (7, 24), (8, 5),
    ],
    "meta-llama/Llama-3.1-8B-Instruct": [
        (13, 18), (15, 11), (17, 24), (13, 17), (13, 16), (14, 21), (15, 8), (13, 0), (15, 9), (17, 27),
        (14, 30), (21, 10), (16, 16), (12, 20), (16, 22), (14, 28), (14, 16), (16, 0), (13, 13), (16, 28),
        (13, 24), (13, 10), (11, 5), (9, 10), (12, 0), (7, 17), (15, 0), (12, 3), (7, 6), (15, 6),
        (13, 28), (2, 30), (9, 18), (15, 18), (23, 14), (0, 2), (7, 23), (12, 25), (22, 13), (11, 4),
    ],
    "Qwen/Qwen2.5-1.5B-Instruct": [
        (13, 4), (18, 0), (16, 3), (16, 6), (22, 7), (18, 1), (16, 1), (17, 2), (21, 11), (15, 10),
        (18, 5), (17, 5), (26, 9), (15, 7), (14, 2), (16, 2), (14, 10), (11, 9), (8, 9), (13, 5),
        (5, 1), (12, 3), (5, 11), (19, 9), (16, 5), (20, 0), (27, 5), (17, 10), (15, 3), (10, 11),
        (10, 2), (19, 4), (13, 9), (11, 5), (13, 8), (1, 5), (11, 0), (0, 11), (8, 6), (3, 2),
    ],
}



def parse_heads(heads_arg):
    if heads_arg is None:
        return None
    heads = []
    for item in heads_arg.split(","):
        layer_idx, head_idx = item.split(":", 1)
        heads.append((int(layer_idx), int(head_idx)))
    return heads


@torch.no_grad()
def transfer_heads(block, source, heads):
    """Pack selected query heads first, preserving their GQA groups and output columns."""
    total = source.config.num_attention_heads
    width = block.head_dim
    if len(heads) != block.att_heads or len(set(heads)) != len(heads):
        raise ValueError("Selected head count does not match the hybrid layer")
    if any(h < 0 or h >= total for h in heads) or total * width != block.d_model:
        raise ValueError("Incompatible teacher attention geometry")
    order = heads + [h for h in range(total) if h not in heads]
    projection = source.o_proj.weight.unflatten(1, (total, width))
    block.out_proj.weight.copy_(projection[:, order].flatten(1))
    if not heads:
        return
    group = total // source.config.num_key_value_heads
    for name in ("q_proj", "k_proj", "v_proj"):
        src = getattr(source, name)
        dst = getattr(block.mixer2.self_attn, name)
        indices = heads if name == "q_proj" else [h // group for h in heads]
        for key in ("weight", "bias"):
            tensor = getattr(src, key)
            if tensor is not None:
                getattr(dst, key).copy_(tensor.unflatten(0, (-1, width))[indices].flatten(0, 1))


def select_heads(cfg, ranking):
    """Derive per-layer head counts from a single ranked list."""
    from copy import deepcopy

    model = cfg.ComponentsConfig.MixerModel
    count = cfg.DistillConfig.heads
    selected = [tuple(pair) for pair in ranking[:count]]
    if count < 0 or len(set(selected)) != count:
        raise ValueError("Missing or duplicate retrieval heads")
    template = model.Blocks[0]
    total = template.ssm_layer.input.n_v_heads
    if any(not (0 <= layer < model.input.n_layer and 0 <= head < total)
           for layer, head in selected):
        raise ValueError("Retrieval head index outside the teacher")
    model.Blocks = []
    for i in range(model.input.n_layer):
        block = deepcopy(template)
        block.n_layers = 1
        block.heads = [head for layer, head in selected if layer == i]
        block.attn_layer.input.num_attention_heads = len(block.heads)
        block.attn_layer.input.num_key_value_heads = len(block.heads)
        model.Blocks.append(block)


def resolve_heads(config, teacher_dir=None):
    distill = config.get("DistillConfig")
    if distill and "heads" in distill:
        model = config.ComponentsConfig.MixerModel
        if len(model.Blocks) == model.input.n_layer and all("heads" in block for block in model.Blocks):
            if sum(len(block.heads) for block in model.Blocks) != distill.heads:
                raise ValueError("Saved retrieval heads do not match configured count")
            return config
        if "d_state" in distill:
            config.ComponentsConfig.MixerModel.Blocks[0].ssm_layer.input.d_state = distill.d_state
        if "ranking" in distill:
            with open(distill.ranking) as f:
                ranking = json.load(f)
        else:
            ranking = HEAD_RANKINGS[teacher_dir or config.TeacherConfig.dir]
        select_heads(config, ranking)
    return config


def experiment_name(cfg):
    name = cfg.DistillConfig.name
    if "heads" not in cfg.DistillConfig:
        return name
    state = cfg.ComponentsConfig.MixerModel.Blocks[0].ssm_layer.input.d_state
    return f"{name}-k{cfg.DistillConfig.heads}-d{state}"
