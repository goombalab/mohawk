"""Configuration composition, CLI overrides and published recipe settings."""
from pathlib import Path

import pytest
import torch

import run
from components.registry import Registry
from distill.distill import prepare_stages
from pipeline_helpers import RECIPES, assert_retrieval_layout
from utils.config import Config, load_config, resolve_config
from utils.retrieval import resolve_heads


@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize("fa2, expected", [(True, "flash_attention_2"), (False, "sdpa")])
def test_teacher_fa3_fallback(monkeypatch, fa2, expected):
    import sys
    from utils.init_model import load_teacher

    monkeypatch.setattr("utils.init_model.get_device", lambda: torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.setitem(sys.modules, "flash_attn_interface", None)
    monkeypatch.setattr("transformers.utils.is_flash_attn_2_available", lambda: fa2)
    monkeypatch.setattr("utils.init_model.lazy_init", lambda **kw: kw["details_cfg"])
    cfg = load_config("configs/Llama/1B/hybrid/pipeline.yaml", resolve=False)
    assert load_teacher(cfg).attn_implementation == expected
    assert cfg.TrainConfig.attn_implementation == "sdpa"


@pytest.mark.usefixtures("offline")
def test_config_references_and_round_trip(tmp_path):
    cfg = resolve_config(Config(width=32, nested=Config(size="${width}", name="run-${width}")))
    assert cfg.nested.size == 32 and cfg.nested.name == "run-32"
    for suffix in ("json", "yaml"):
        path = tmp_path / f"config.{suffix}"
        cfg.save(path)
        assert Config.load(path).to_dict() == cfg.to_dict()
    with pytest.raises(ValueError, match="Cyclic"):
        resolve_config(Config(a="${b}", b="${a}"))


@pytest.mark.usefixtures("offline")
def test_1b_variants_and_optimizer_overrides():
    from utils.build_model import build_local_model
    from utils.config import load_config

    for variant, heads in (("small", 16), ("rope", 32)):
        c = load_config(f"configs/Llama/1B/bases/llama_mamba2_{variant}.yaml").ComponentsConfig
        with torch.device("meta"):
            model = build_local_model(c, dtype=torch.float32, device="meta")
        assert model.backbone.embedding.weight.shape[1] == 2048 and len(model.backbone.layers) == 16
        mixer = model.backbone.layers[0].mixer
        assert mixer.n_v_heads == heads and (mixer.rotary_emb is not None) == (variant == "rope")
    shared = load_config("configs/defaults/optimizer.yaml")
    llama = load_config("configs/defaults/llama_optimizer.yaml")
    assert shared.OptimizerConfig.scheduler.warmup_steps == .05
    shared.OptimizerConfig.scheduler.warmup_steps = .1
    assert shared == llama


@pytest.mark.usefixtures("offline")
def test_config_composition_and_ordered_checkpoint_renames(tmp_path):
    from utils.checkpoints import load_checkpoint_config
    from utils.config import load_config
    from utils.weights_utils import filter_keys, write_checkpoint_files

    path = tmp_path / "overlay.yaml"
    path.write_text("LOAD: [configs/defaults/optimizer.yaml]\npeak: ${OptimizerConfig.lr}\n")
    cfg = Config.load(path)
    assert cfg == load_config(path) and cfg.peak == cfg.OptimizerConfig.lr
    cfg.rename = Config.from_dict({"q_proj": "attention.q_proj", "attention.": "self_attn."})
    write_checkpoint_files({"weight": torch.ones(1)}, tmp_path, config=cfg)
    restored = load_checkpoint_config(tmp_path)
    assert filter_keys({"q_proj.weight": 1}, rename=restored.rename) == {"self_attn.q_proj.weight": 1}


@pytest.mark.usefixtures("offline")
def test_aliased_wandb_section_keeps_key_private():
    cfg = resolve_config(Config(wandb=Config(key="dummy-key", mode="offline"), backup="${wandb}"))
    assert cfg.backup.key == "dummy-key"
    assert cfg.to_dict(redact=True)["backup"] == {"key": "[REDACTED]", "mode": "offline"}


@pytest.mark.parametrize("recipe", RECIPES)
def test_published_shapes_and_schedules(recipe):
    width, depth, budgets = RECIPES[recipe]
    cfg = resolve_heads(load_config(f"configs/{recipe}/pipeline.yaml"))
    args = run._help_parser().parse_args(["--config", f"configs/{recipe}/pipeline.yaml"])
    stages = prepare_stages(cfg, args)
    assert [s.TrainConfig.n_tokens for s in stages] == [n * 10**6 for n in budgets]
    assert [s.DistillConfig.type for s in stages] == {
        2: ["hidden_state_alignment", "knowledge_distillation"],
        3: ["matrix_orientation", "hidden_state_alignment", "knowledge_distillation"],
        4: ["matrix_orientation", "hidden_state_alignment", "knowledge_distillation", "knowledge_distillation"],
    }[len(budgets)]
    for kind in {s.DistillConfig.type for s in stages}:
        args.stage = kind
        for single in prepare_stages(cfg, args):
            assert single.DistillConfig.type == kind
            assert single.ComponentsConfig == cfg.ComponentsConfig

    c = cfg.ComponentsConfig
    with torch.device("meta"):
        model = Registry(c.name)(config=c, device="meta", dtype=torch.float32)
    assert all(p.is_meta for p in model.parameters())
    assert model.backbone.embedding.weight.shape == (c.input.vocab_size, width)
    layers = model.backbone.layers
    assert len(layers) == depth
    if recipe.startswith("Phi"):
        assert isinstance(model.backbone.final_layernorm, torch.nn.LayerNorm)
        retained = [i for i, b in enumerate(layers) if hasattr(b.mixer, "self_attn")]
        assert retained == ([4, 11, 16, 22] if recipe.endswith("hybrid") else [])
        assert all(s.TrainDataConfig.HFDataset.path == "allenai/c4" for s in stages)
    elif recipe.endswith("pure"):
        assert all((b.mixer.n_v_heads, b.mixer.d_state) == (32, 64) for b in layers)
        assert all(s.TrainDataConfig.HFDataset.min_score == 4 for s in stages[:-1])
        assert stages[-1].TeacherConfig.dir == "meta-llama/Llama-3.1-70B-Instruct"
        assert (stages[-1].TrainDataConfig.HFDataset.path, stages[-1].TrainConfig.epochs,
                stages[-1].TrainDataConfig.PackingDataLoader.max_seq_len) == ("teknium/OpenHermes-2.5", 4, 4096)
        final = stages[-1]
        pack, train = final.TrainDataConfig.PackingDataLoader, final.TrainConfig
        width = pack.max_seq_len * train.effective_batch_size
        assert train.exact_epochs and pack.epochs == 4
        assert pack.epochs * pack.epoch_tokens == train.n_tokens
        assert (train.steps - 1) * width < train.n_tokens <= train.steps * width
    else:
        assert_retrieval_layout(model, 10, c.MixerModel.input.num_attention_heads)
        assert all(b.att_heads + b.ssm_heads == width // b.head_dim for b in layers)
        assert all(s.TrainDataConfig.RoundRobinLoader.ratio == [1, 1] for s in stages)


@pytest.mark.parametrize("field,value,reason", [
    ("type", "unknown", "Unknown stage"),
    ("effective_batch_size", 3, "divisible"),
    ("n_tokens", 1, "smaller than one"),
])
def test_reject_bad_schedule_before_loading_teachers(field, value, reason, tmp_path, offline):

    cfg = resolve_heads(load_config("configs/Llama/1B/pure/pipeline.yaml"))
    cfg.Stages[0]["DistillConfig" if field == "type" else "TrainConfig"][field] = value
    with pytest.raises(ValueError, match=reason):
        prepare_stages(cfg, run._help_parser().parse_args(["--config", "unused", "--micro-batch", "2"]))


def test_hermes_epoch_budget():
    path = "configs/Llama/1B/pure/pipeline.yaml"
    cfg = load_config(path)
    args = run._help_parser().parse_args(["--config", path])
    last = cfg.Stages[-1].TrainConfig
    last.n_tokens += 1
    with pytest.raises(ValueError, match="split evenly"):
        prepare_stages(cfg, args)


def test_stage_merges_before_interpolation_and_head_selection():
    path = "configs/Llama/1B/hybrid/pipeline.yaml"
    cfg = load_config(path, resolve=False)
    stage = cfg.Stages[0]
    stage.DistillConfig.heads = 5
    stage.DistillConfig.d_state = 8
    stage.TrainDataConfig = Config(TorchDataLoader=Config(num_workers=2))
    stage.TrainConfig.tokenizer = "${TeacherConfig.dir}"
    stage.TeacherConfig = Config(dir="local-teacher")
    args = run._help_parser().parse_args(["--config", path])
    first, last = prepare_stages(cfg, args)
    assert len(cfg.ComponentsConfig.MixerModel.Blocks) == 1
    assert sum(len(b.heads) for b in first.ComponentsConfig.MixerModel.Blocks) == 5
    assert sum(len(b.heads) for b in last.ComponentsConfig.MixerModel.Blocks) == 10
    assert all(b.ssm_layer.input.d_state == 8 for b in first.ComponentsConfig.MixerModel.Blocks)
    assert first.TrainDataConfig.TorchDataLoader.num_workers == 2
    assert first.TrainDataConfig.TorchDataLoader.batch_size == 1
    assert first.TrainDataConfig.RoundRobinLoader.ratio == [1, 1]
    assert first.TrainConfig.tokenizer == "local-teacher"
    for source in first.TrainDataConfig.RoundRobinLoader.train_data_configs:
        assert source.TrainDataConfig.Tokenize.tokenizer == "local-teacher"


def test_generic_config_does_not_resolve_models(tmp_path):
    path = tmp_path / "unrelated.yaml"
    path.write_text("DistillConfig: {heads: 5, ranking: nonexistent.json}")
    assert load_config(path).DistillConfig.heads == 5


def test_partial_override_and_explicit_dataset_reset(tmp_path):
    path = "configs/Llama/1B/pure/pipeline.yaml"
    cfg = load_config(path, resolve=False)
    cfg.Stages[0].TrainDataConfig = Config(TorchDataLoader=Config(num_workers=2))
    saved = tmp_path / "sorted.yaml"
    cfg.save(saved)
    args = run._help_parser().parse_args(["--config", str(saved)])
    first, second, _, final = prepare_stages(load_config(saved, resolve=False), args)
    assert first.TrainDataConfig.HFDataset.min_score == 4
    assert first.TrainDataConfig.TorchDataLoader.num_workers == 2
    assert second.TrainDataConfig.TorchDataLoader.num_workers == 0
    assert "min_score" not in final.TrainDataConfig.HFDataset
    assert final.TrainDataConfig.loaders.count("Tokenize") == 1
    assert final.TrainDataConfig.Tokenize.tokenizer == final.TeacherConfig.dir
    assert final.TrainDataConfig.Tokenize.collate_type == "conversation"


def test_schedule_is_shared_by_single_and_multistage_configs(monkeypatch):
    from distill import schedule
    monkeypatch.setattr(schedule, "world_size", 2)
    train = Config(n_tokens=103, effective_batch_size=8)
    schedule.configure_schedule(train, 2, 4)
    assert (train.steps, train.accumulation_steps) == (3, 2)
    with pytest.raises(ValueError, match="divisible"):
        schedule.configure_schedule(train, 3, 4)
    path = "configs/Llama/1B/pure/pipeline.yaml"
    args = run._help_parser().parse_args(["--config", path, "--micro-batch", "2"])
    first = prepare_stages(load_config(path), args)[0]
    assert first.TrainConfig.accumulation_steps == first.TrainConfig.effective_batch_size // 4


def test_saved_stage_cli_retains_validation_and_effective_batch(tmp_path):
    path = "configs/Llama/1B/pure/pipeline.yaml"
    args = run._help_parser().parse_args(["--config", path, "--tokens", "missing.pt"])
    saved = prepare_stages(load_config(path), args)[2]
    reserved = saved.TrainDataConfig.TokenFile.reserved_tokens
    args.tokens = str(tmp_path / "new.pt")
    torch.save(torch.arange(reserved + 4096), args.tokens)
    args.micro_batch = 2
    resumed, = prepare_stages(saved, args)
    from dataloaders import setup_dataloader
    loader = setup_dataloader(resumed.TrainDataConfig)
    assert loader.batch_size * resumed.TrainConfig.accumulation_steps == saved.TrainConfig.effective_batch_size
    validation = next(iter(setup_dataloader(resumed.EvalConfig[-1].DataConfig)))
    assert validation["input_ids"].max().item() == reserved - 1
    assert next(iter(loader))["input_ids"].min().item() == reserved
    assert resumed.TrainDataConfig.loaders == load_config("configs/data/token_file.yaml").TrainDataConfig.loaders


def test_schedule_accepts_padding_loader():
    path = "configs/Phi/1.5B/pure/pipeline.yaml"
    cfg = load_config(path)
    data = cfg.TrainDataConfig
    data.loaders = ["HFDataset", "Tokenize", "PaddingDataLoader", "TorchDataLoader"]
    data.PaddingDataLoader = Config(max_seq_len=256)
    args = run._help_parser().parse_args(["--config", path])
    stage = prepare_stages(cfg, args)[0]
    train = stage.TrainConfig
    assert train.steps == train.n_tokens // (train.effective_batch_size * 256)


def test_standalone_microbatch_override_without_token_override():
    path = "configs/Llama/1B/pure/pipeline.yaml"
    args = run._help_parser().parse_args(["--config", path])
    saved = prepare_stages(load_config(path), args)[0]
    assert saved.TrainConfig.accumulation_steps == 64
    args.micro_batch = 2
    resumed, = prepare_stages(saved, args)
    assert resumed.TrainConfig.accumulation_steps == 32
    assert resumed.TrainConfig.steps == saved.TrainConfig.steps


@pytest.mark.parametrize("world_size,options,expected", [
    pytest.param(4, [], [(32, 1), (16, 2)], id="defaults"),
    pytest.param(1, ["--micro-batch", "16"], [(16, 8), (16, 8)], id="microbatch-override"),
])
def test_rad_llama_stage_settings(monkeypatch, world_size, options, expected):
    monkeypatch.setattr("distill.schedule.world_size", world_size)
    path = "configs/Llama/1B/hybrid/pipeline.yaml"
    args = run._help_parser().parse_args(["--config", path, *options])
    stages = prepare_stages(load_config(path, resolve=False), args)
    alignment, distillation = stages
    for stage in stages:
        assert stage.TeacherConfig.attn_implementation == "flash_attention_3"
        assert stage.TeacherConfig.fuse_decoder is True
        assert stage.OptimizerConfig.optimizer == "Muon"
        assert stage.OptimizerConfig.muon.lr == pytest.approx(10 * stage.OptimizerConfig.lr)
        assert stage.TrainDataConfig.TorchDataLoader.num_workers == 1
        assert stage.TrainConfig.activation_checkpointing is False
    assert distillation.DistillConfig.logit_chunk_size == 8192
    assert alignment.TeacherConfig.wrapper_type == "ddp"
    assert distillation.TeacherConfig.get("wrapper_type", "fsdp") == "fsdp"
    assert alignment.TrainConfig.sharding_strategy == "SHARD_GRAD_OP"
    assert distillation.TrainConfig.sharding_strategy == "FULL_SHARD"
    assert alignment.TrainConfig.replicate_frozen_embedding
    assert not distillation.TrainConfig.get("replicate_frozen_embedding", False)
    assert [(s.TrainDataConfig.TorchDataLoader.batch_size, s.TrainConfig.accumulation_steps)
            for s in stages] == expected
    assert all(s.TrainConfig.effective_batch_size == 128 for s in stages)


def test_retrieval_paths_follow_resolved_geometry(tmp_path):
    path = "configs/Llama/1B/hybrid/arch_10_dstate_8.yaml"
    args = run._help_parser().parse_args(["--config", path, "--output", str(tmp_path)])
    stages = prepare_stages(load_config(path, resolve=False), args)
    assert all(Path(c.ManagementConfig.paths.save_dir).parent == tmp_path / "retrieval-llama-k10-d8"
               for c in stages)
    assert stages[1].LoadConfig.model[0].path == stages[0].ManagementConfig.paths.save_dir


@pytest.mark.usefixtures("offline")
def test_standalone_loader_and_evaluation_contracts(monkeypatch, chat_tokenizer):
    import datasets
    from dataloaders import setup_dataloader
    from dataloaders.synthetic import KVRetrieval
    from utils.config import load_config

    rows = datasets.Dataset.from_dict({"text": ["one two three"] * 10})
    monkeypatch.setattr(datasets, "load_dataset", lambda **kw: dict(train=rows.to_iterable_dataset(), validation=rows))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: chat_tokenizer)
    for family in ("Llama/3B", "Falcon/7B"):
        data = load_config(f"configs/{family}/pure/knowledge_distillation.yaml").TrainDataConfig
        assert len(data.loaders) == len(set(data.loaders))
        loader = setup_dataloader(data)
        assert loader.checkpointable
        loader.close()
    for path in Path("configs/Phi/1.5B").glob("*/*.yaml"):
        if path.parent.name == "base" or path.name in ("pipeline.yaml", "components.yaml"):
            continue
        cfg = load_config(path)
        assert cfg.TrainConfig.model_dtype == "float32" and cfg.TrainConfig.mixed_precision
        for spec in cfg.get("EvalConfig") or []:
            if spec.Evaluation == "eval_ppl":
                assert spec.n_batches > 0
    assert next(iter(setup_dataloader(Config(loaders=["HFDataset"], HFDataset=Config(path="test")),
                                      split="val")))["text"] == "one two three"
    stream = KVRetrieval(num_pairs=3)
    next(iter(stream))
    state = stream.state_dict()
    restored = KVRetrieval(num_pairs=3)
    restored.load_state_dict(state)
    assert next(iter(stream)) == next(iter(restored))
