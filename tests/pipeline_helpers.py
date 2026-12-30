"""Shared recipe budgets, reduced model construction and retrieval layout checks."""
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, LlamaConfig, PhiConfig, Qwen2Config

from components.registry import Registry
from utils.config import load_config
from utils.retrieval import resolve_heads


# Full student width, depth and phase budgets in millions of tokens.
RECIPES = {
    "Phi/1.5B/pure": (2048, 24, [80, 160, 2760]),
    "Phi/1.5B/hybrid": (2048, 24, [80, 160, 4760]),
    "Llama/1B/pure": (2048, 16, [300, 2700, 4200, 800]),
    "Llama/3B/pure": (3072, 28, [500, 4000, 4700, 800]),
    "Llama/8B/pure": (4096, 32, [500, 5000, 5700, 800]),
    "Llama/1B/hybrid": (2048, 16, [5000, 7000]),
    "Qwen2/1.5B/hybrid": (1536, 28, [5000, 7000]),
}


def assert_retrieval_layout(model, heads, slots):
    layers = model.backbone.layers
    assert sum(block.att_heads for block in layers) == heads
    for block in layers:
        assert isinstance(block, Registry("DoubleMixerBlock"))
        assert block.att_heads + block.ssm_heads == slots


def local_pipeline(recipe, root, *, streaming=False):
    """Use real HF teachers with three layers, including the 24-to-32 head case."""
    cfg = resolve_heads(load_config(f"configs/{recipe}/pipeline.yaml"))
    pipeline_cfg, components = cfg.DistillConfig, cfg.ComponentsConfig
    model = components.MixerModel
    phi = recipe.startswith("Phi")
    three = recipe == "Llama/3B/pure"
    width, queries, kv = (96, 24, 8) if three else (32, 4, 4 if phi else 2)
    config_cls = {"Phi": PhiConfig, "Qwen2": Qwen2Config, "Llama": LlamaConfig}[recipe.split("/")[0]]
    teacher = config_cls(
        hidden_size=width, num_attention_heads=queries, num_key_value_heads=kv,
        num_hidden_layers=3, vocab_size=104, intermediate_size=4 * width,
        head_dim=width // queries, tie_word_embeddings=components.input.tie_embeddings,
        max_position_embeddings=128,
    )
    cfg.TeacherConfig.dir = str(root / "base")
    AutoModelForCausalLM.from_config(teacher).save_pretrained(cfg.TeacherConfig.dir)
    for stage in cfg.Stages:
        # Two optimizer updates, with accumulation and a partial final SSD chunk.
        stage.TrainConfig.effective_batch_size = 2
        data = stage.get("TrainDataConfig", cfg.TrainDataConfig)
        if set(data) == {"TorchDataLoader"}:
            # The tiny fixture uses the base dataset and one example per microbatch.
            data.TorchDataLoader.batch_size = 1
            data = cfg.TrainDataConfig
        if "RoundRobinLoader" in data:
            for source in data.RoundRobinLoader.train_data_configs:
                source.TrainDataConfig.PackingDataLoader.max_seq_len = 13
        else:
            data.PackingDataLoader.max_seq_len = 13
        stage.TrainConfig.n_tokens = 52
        if "dir" in stage.get("TeacherConfig", {}):
            teacher.num_hidden_layers = 4
            stage.TeacherConfig.dir = str(root / "larger")
            AutoModelForCausalLM.from_config(teacher).save_pretrained(stage.TeacherConfig.dir)

    components.input.vocab_size = 104
    model.input.d_model = width
    model.input.n_layer = 3
    model.input.num_attention_heads = 32 if three else 4
    model.input.head_dim = width // model.input.num_attention_heads
    model.input.rope_scaling = None
    if "heads" in pipeline_cfg:
        pipeline_cfg.heads = 3
        pipeline_cfg.ranking = str(root / "heads.json")
        Path(pipeline_cfg.ranking).write_text("[[0,3],[1,1],[1,2]]")
        model.Blocks = model.Blocks[:1]
    else:
        model.Blocks = model.Blocks[:3]
    for block in model.Blocks:
        block.n_layers = 3 // len(model.Blocks)
        block.input.mlp_intermediate_size = 4 * width
        if "heads" in pipeline_cfg:
            block.attn_layer.input.head_dim = 8
            layer = block.ssm_layer
        else:
            layer = block.Layer
        if layer.name == "PhiAttention":
            layer.input.num_attention_heads = 4
        else:
            layer.input.n_v_heads = layer.input.n_qk_heads = model.input.num_attention_heads
            layer.input.chunk_size = layer.input.d_state = layer.input.headdim = 8

    path = root / "pipeline.yaml"
    path.write_text(yaml.safe_dump(cfg.to_dict()))
    if streaming:
        return ["--config", str(path), "--output", str(root / "out")]
    torch.save(torch.arange(52), root / "tokens.pt")
    return ["--config", str(path), "--tokens", str(root / "tokens.pt"), "--output", str(root / "out")]
