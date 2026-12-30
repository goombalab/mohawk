"""Checkpoint publication, release formats, weight transfer and state restoration."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pipeline_helpers import local_pipeline
from utils.build_model import build_local_model, build_n_load_model
from utils.config import Config, load_config, resolve_config
from utils.init_weights import initialize_from_teacher


@pytest.mark.usefixtures("offline")
def test_checkpoint_failure_preserves_published_files(tmp_path):
    from evals.evaluator import Evaluator
    from utils.checkpoints import load_checkpoint_config

    def fail(directory):
        (Path(directory) / "config.json").write_text("{}")
        raise OSError("disk full")

    cfg = Config(EvalConfig=[], ManagementConfig=Config(paths=Config(save_dir=str(tmp_path))))
    cfg.save(tmp_path / "config.json")
    student = SimpleNamespace(config=cfg, write_checkpoint_files=fail, broadcast=lambda path: path)
    with pytest.raises(OSError, match="disk full"):
        Evaluator(cfg, None, student).save()
    assert load_checkpoint_config(tmp_path).to_dict() == cfg.to_dict()
    assert list(tmp_path.iterdir()) == [tmp_path / "config.json"]
    (tmp_path / ".incomplete").touch()
    with pytest.raises(RuntimeError, match="Incomplete"):
        load_checkpoint_config(tmp_path)


@pytest.mark.usefixtures("offline")
def test_checkpoint_publication_rejects_partial_resume_and_drops_stale_state(tmp_path, monkeypatch):
    from utils.weights_utils import load_scheduler
    from utils import weights_utils as weights

    target, stage = tmp_path / "saved", tmp_path / "staged"
    target.mkdir()
    stage.mkdir()
    torch.save({"last_epoch": 4}, target / "scheduler.pth")
    (target / "pytorch_model.bin").touch()
    (stage / "model.safetensors").touch()
    (stage / "config.json").write_text("{}")
    move = weights.shutil.move
    with monkeypatch.context() as patch:
        def fail(source, destination):
            move(source, destination)
            raise OSError("write failed")

        patch.setattr(weights.shutil, "move", fail)
        with pytest.raises(OSError, match="write failed"):
            weights.publish_checkpoint(stage, target)
    assert load_scheduler(Config(path=target))["last_epoch"] == 4
    assert {p.name for p in target.iterdir()} == {"scheduler.pth", "pytorch_model.bin"}
    (target / ".incomplete").touch()
    with pytest.raises(RuntimeError, match="Incomplete"):
        load_scheduler(Config(path=target))
    (stage / "config.json").unlink(missing_ok=True)
    (stage / "model.safetensors").touch()
    weights.publish_checkpoint(stage, target)
    assert list(target.iterdir()) == [target / "model.safetensors"]


@pytest.mark.usefixtures("offline")
def test_export_clears_all_training_progress_and_publishes_once(tmp_path, monkeypatch):
    from evals.evaluator import Evaluator
    from training_wrapper import CentralizedTrainingWrapper
    from utils import weights_utils as weights

    paths = Config(save_dir=str(tmp_path), tmp_dir=str(tmp_path / "tmp"))
    cfg = Config(EvalConfig=[], ManagementConfig=Config(paths=paths))
    student = CentralizedTrainingWrapper(model=torch.nn.Linear(1, 1), mode="inference", config=cfg)
    publications = []
    move = weights.shutil.move

    def observe(source, target):
        if source.name == "model.safetensors":
            publications.append(target)
        return move(source, target)

    monkeypatch.setattr(weights.shutil, "move", observe)
    Evaluator(cfg, SimpleNamespace(state_dict=lambda: {}), student).save()
    assert publications == [tmp_path / "model.safetensors"]
    assert len(list(tmp_path.glob("*.pth"))) == 3
    student.save_weights()
    assert not list(tmp_path.glob("*.pth"))
    assert publications == [tmp_path / "model.safetensors"] * 2


@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize("mode", ["offline", "disabled"])
def test_credentials_stay_out_of_training_artifacts(tmp_path, monkeypatch, mode):
    from contextlib import nullcontext
    from unittest.mock import Mock
    from utils import logging
    from utils.weights_utils import write_checkpoint_files

    cfg = Config(ManagementConfig=Config(
        wandb=Config(key="private-wandb", project="project", entity="entity"),
        env_vars=Config(HF_TOKEN="private-hf", WANDB_API_KEY="private-api", WANDB_MODE=mode)),
        DistillConfig=Config(name="test"), eos_token="end")
    login = Mock()
    start = Mock(return_value=nullcontext(Mock(dir=str(tmp_path))))
    monkeypatch.setattr(logging.wandb, "login", login)
    monkeypatch.setattr(logging.wandb, "init", start)
    monkeypatch.setenv("WANDB_MODE", mode)
    if mode == "disabled":
        cfg = resolve_config(Config(
            **cfg, alias="${ManagementConfig.env_vars.HF_TOKEN}",
            headers=Config(Authorization="Bearer ${alias}", custom="key=${ManagementConfig.wandb.key}"),
            values=["${alias}", "public-${DistillConfig.name}"],
        ))
    with logging.init_logging(cfg):
        cfg.save(tmp_path / "config.yaml")
        write_checkpoint_files({"x": torch.zeros(1)}, tmp_path, config=cfg)

    exported = start.call_args.kwargs["config"]
    assert cfg.ManagementConfig.env_vars.HF_TOKEN == "private-hf"
    assert exported["ManagementConfig"]["env_vars"]["WANDB_MODE"] == mode
    assert exported["eos_token"] == "end"
    assert "private-" not in str(exported)
    for name in ("config.json", "config.yaml", "main.log"):
        assert "private-" not in (tmp_path / name).read_text()
    if mode == "offline":
        login.assert_called_once_with(key="private-wandb")
    else:
        login.assert_not_called()
        assert "private-" not in repr(cfg) + repr(cfg.headers)
        assert exported["values"][1] == "public-test"
        assert cfg.headers.Authorization == "Bearer private-hf"
        assert cfg.headers.custom == "key=private-wandb"
        assert cfg.to_dict()["values"][0] == "private-hf"


@pytest.mark.usefixtures("offline")
def test_incomplete_checkpoint_rejected_by_config_and_tokenizer_readers(tmp_path, native_checkpoint):
    from utils.build_model import build_local_model
    from utils.tokenizer import get_tokenizer
    from utils.checkpoints import load_checkpoint_config
    from utils.init_model import init_student

    _, cfg = native_checkpoint
    cfg.LoadConfig = Config(initialize_from_teacher=True, model=[Config(path=str(tmp_path))])
    (tmp_path / ".incomplete").touch()
    for reader, value in ((Config.load, tmp_path / "config.json"), (build_local_model, str(tmp_path / "config.json")),
                          (load_checkpoint_config, tmp_path), (get_tokenizer, str(tmp_path)), (init_student, cfg)):
        with pytest.raises(RuntimeError, match="Incomplete checkpoint"):
            reader(value)


@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize("master", [True, False])
def test_incomplete_pretrained_teacher_rejected_before_hf_load(tmp_path, monkeypatch, master):
    from utils.init_model import load_teacher
    from utils import init_model

    (tmp_path / ".incomplete").touch()
    monkeypatch.setattr(init_model, "is_master", master)
    teacher = Config(pretrained=True, dir=str(tmp_path), model_dtype="float32", attn_implementation="eager")
    with pytest.raises(RuntimeError, match="Incomplete checkpoint"):
        load_teacher(Config(TeacherConfig=teacher))


@pytest.mark.usefixtures("offline")
def test_strict_weights_check_aliases_and_unexpected_entries():
    from utils.weights_utils import load_standard_weights

    model = torch.nn.Linear(3, 2)
    model.alias = model.weight
    weights = {"weight": torch.ones_like(model.weight)}
    item = dict(state_dict=weights, strict=True, allow_missing_keys=True, allow_unexpected_keys=True)
    with pytest.raises(ValueError, match="Missing keys.*bias"):
        load_standard_weights(model, item, torch.float32)
    weights["bias"] = torch.zeros_like(model.bias)
    _, missing = load_standard_weights(model, item, torch.float32)
    assert not missing
    weights["extra"] = weights["bias"]
    with pytest.raises(ValueError, match="Unexpected keys.*extra"):
        load_standard_weights(model, item, torch.float32)
    item["strict"] = False
    load_standard_weights(model, item, torch.float32)


@pytest.mark.usefixtures("offline")
def test_local_teacher_shards_and_visualizations(tmp_path, monkeypatch, chat_tokenizer):
    import runpy
    import sys
    from transformers import LlamaConfig, LlamaForCausalLM
    from utils.init_model import load_teacher

    model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, num_attention_heads=4,
                                         num_key_value_heads=2, intermediate_size=64, num_hidden_layers=2))
    model.save_pretrained(tmp_path, max_shard_size="4KB")
    chat_tokenizer.save_pretrained(tmp_path)
    cfg = Config(TeacherConfig=Config(dir=str(tmp_path), model_dtype="float32", attn_implementation="eager"))
    torch.testing.assert_close(load_teacher(cfg).module.state_dict(), model.state_dict())
    for mode in ("attention", "hidden_similarity"):
        target = tmp_path / mode
        monkeypatch.setattr(sys, "argv", ["visualize_attention", "--device", "cpu", "--mode", mode,
                                        "--local_files_only", "--output_dir", str(target),
                                        "--model_name", str(tmp_path)])
        runpy.run_module("tools.visualize_attention", run_name="__main__")
        assert list(target.rglob("*.png"))


@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize("route", ["teacher", "pretrained", "inference"])
@pytest.mark.parametrize("safe", [True, False])
def test_incomplete_hf_projection(tmp_path, route, safe):
    from transformers import LlamaConfig, LlamaForCausalLM
    from utils.build_model import build_n_load_model
    from utils.init_model import load_teacher

    model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                                         num_attention_heads=4, num_hidden_layers=1))
    state = model.state_dict()
    del state["model.layers.0.mlp.up_proj.weight"]
    model.save_pretrained(tmp_path, state_dict=state, max_shard_size="4KB", safe_serialization=safe)
    with pytest.raises(ValueError, match="up_proj"):
        if route == "inference":
            build_n_load_model(str(tmp_path), device="cpu")
        else:
            load_teacher(Config(TeacherConfig=Config(dir=str(tmp_path), model_dtype="float32",
                                                     attn_implementation="eager", pretrained=route == "pretrained")))


@pytest.mark.usefixtures("offline")
def test_bare_native_projection(tmp_path, native_checkpoint):
    from safetensors.torch import load_file, save_file
    from utils.build_model import build_n_load_model

    _, cfg = native_checkpoint
    cfg.ComponentsConfig.save(tmp_path / "config.json")
    path = tmp_path / "model.safetensors"
    weights = load_file(path)
    del weights["backbone.layers.0.mixer.in_proj.weight"]
    save_file(weights, path)
    with pytest.raises(ValueError, match="in_proj"):
        build_n_load_model(str(tmp_path), device="cpu")


@pytest.fixture(params=["Phi-Mamba", "Hybrid-Phi-Mamba"])
def phi_release(tmp_path, request):
    hybrid = request.param == "Hybrid-Phi-Mamba"
    recipe = "hybrid/components.yaml" if hybrid else "base/phi_mamba2.yaml"
    cfg = load_config(f"configs/Phi/1.5B/{recipe}").to_dict()
    components = cfg["ComponentsConfig"]
    components["input"]["vocab_size"] = 64
    mixer = components["MixerModel"]
    mixer["input"]["d_model"] = 32
    blocks = mixer["Blocks"]
    if hybrid:
        # The release moves the paper's second attention layer from 12 to 11.
        blocks[2]["n_layers"] = blocks[4]["n_layers"] = 5
    for block in blocks:
        layer = block["Layer"]
        if layer["name"] == "DiscreteMamba2":
            layer["input"].update(d_state=8, chunk_size=8, n_qk_heads=4, n_v_heads=4)
        else:
            layer["input"]["num_attention_heads"] = 4
    cfg["TrainConfig"] = dict(model_dtype="float32", tokenizer="microsoft/phi-1_5")
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return tmp_path, f"goombalab/{request.param}"


def test_released_phi_layout(phi_release):
    from utils.build_model import build_model

    directory, release = phi_release

    def attention_layers():
        model = build_model(dir=str(directory), device="meta", model_dtype="float32", attn_implementation="eager")
        assert len(model.backbone.layers) == 24
        return [i + 1 for i, b in enumerate(model.backbone.layers) if hasattr(b.mixer, "self_attn")]

    if release == "goombalab/Phi-Mamba":
        assert attention_layers() == []
        return

    assert attention_layers() == [5, 11, 17, 23]
    path = directory / "config.json"
    cfg = json.loads(path.read_text())
    blocks = cfg["ComponentsConfig"]["MixerModel"]["Blocks"]
    blocks[0]["n_layers"], blocks[2]["n_layers"] = 3, 6
    path.write_text(json.dumps(cfg))
    assert attention_layers() == [4, 11, 17, 23]


def test_released_phi_weights(phi_release, monkeypatch, offline):
    from safetensors.torch import save_file
    from utils.build_model import build_model
    from utils.tokenizer import get_tokenizer

    directory, release = phi_release

    def snapshot(repo_id, **kwargs):
        assert repo_id == release and kwargs["local_files_only"]
        return str(directory)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot)
    source = build_model(dir=str(directory), device="cpu", model_dtype="float32", attn_implementation="eager")
    weights = source.state_dict()
    assert "backbone.layers.6.mixer.z_bias" in weights and "lm_head.bias" in weights
    path = directory / "model.safetensors"
    save_file(weights, path)
    ids = torch.arange(6)[None]
    with torch.no_grad():
        expected = source.eval()(input_ids=ids).logits
        for name in (str(directory), release):
            model = build_n_load_model(name, local_files_only=True).model.eval()
            torch.testing.assert_close(model.state_dict(), weights, rtol=0, atol=0)
            torch.testing.assert_close(model(input_ids=ids).logits, expected)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda name, **kwargs: name)
    assert get_tokenizer(release) == "microsoft/phi-1_5"
    del weights["lm_head.bias"]
    path.unlink()  # The loaded model can still map the original file.
    save_file(weights, path)
    with pytest.raises(ValueError, match=r"Missing keys: .*lm_head.bias"):
        build_n_load_model(str(directory))


@pytest.mark.parametrize("release,tied", [("1B", True), ("3B", True), ("8B", True), ("8B-untied", False)])
def test_cartesia_llamba_release(release, tied, tmp_path, monkeypatch, offline):
    from safetensors.torch import save_file
    from utils.tokenizer import get_tokenizer

    repo = f"cartesia-ai/Llamba-{release}"
    cfg = dict(model_type="llamba", vocab_size=64, tie_embeddings=tied, pad_vocab_size_multiple=8,
               lm_head_bias=False, d_model=32, n_layer=2, resid_dropout=0.0, norm_epsilon=1e-5,
               mlp_cfg=dict(intermediate_size=64, bias=False, act_fn="silu"),
               ssm_cfg=dict(d_state=8, n_v_heads=4, n_qk_heads=4, expand=1, chunk_size=8,
                            activation="identity", bias=False))
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    # Use the native recipe as an independent reference for the flat release config.
    native = load_config("configs/Llama/1B/bases/llama_mamba2.yaml").ComponentsConfig
    native.input.vocab_size, native.input.tie_embeddings = 64, tied
    mixer = native.MixerModel
    mixer.input.d_model = 32
    block = mixer.Blocks[0]
    mixer.input.n_layer = block.n_layers = 2
    block.input.mlp_intermediate_size = 64
    for key, value in cfg["ssm_cfg"].items():
        block.Layer.input[key] = value
    source = build_local_model(native, device="cpu", dtype=torch.float32).eval()
    if tied:
        save_file(source.state_dict(), tmp_path / "model.safetensors")
    else:
        torch.save(source.state_dict(), tmp_path / "pytorch_model.bin")

    def snapshot(repo_id, **kwargs):
        assert repo_id == repo and kwargs["local_files_only"]
        return str(tmp_path)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda name, **kwargs: name)
    tokenizer = "Llama-3.1-8B" if release.startswith("8B") else f"Llama-3.2-{release}"
    assert get_tokenizer(repo) == f"meta-llama/{tokenizer}"
    ids = torch.arange(6)[None]
    with torch.no_grad():
        for path in (repo, str(tmp_path)):
            model = build_n_load_model(path, local_files_only=True).model.eval()
            assert ("lm_head.weight" in model.state_dict()) == (not tied)
            torch.testing.assert_close(model.state_dict(), source.state_dict(), atol=0, rtol=0)
            torch.testing.assert_close(model(input_ids=ids).logits, source(input_ids=ids).logits)


def test_teacher_uses_configurable_weight_filters(tmp_path, offline):
    args = local_pipeline("Llama/1B/pure", tmp_path)
    cfg = load_config(args[1])
    student = build_local_model(cfg.ComponentsConfig, dtype=torch.float32, device="cpu")
    teacher = AutoModelForCausalLM.from_pretrained(tmp_path / "base")
    before = student.backbone.embedding.weight.detach().clone()
    with torch.no_grad():
        teacher.model.norm.weight.fill_(3)
    initialize_from_teacher(student, teacher, Config(black_list=["embedding"]))
    torch.testing.assert_close(student.backbone.embedding.weight, before)
    torch.testing.assert_close(student.backbone.final_layernorm.weight, teacher.model.norm.weight)


def test_rng_and_amp_checkpoint_reproduces_next_draws(tmp_path, offline):
    import random
    import numpy as np
    from dataloaders.checkpointing import Batches
    from utils.weights_utils import save_training_state, restore_training_state

    wrapper = Config(scaler=torch.amp.GradScaler("cpu", init_scale=128))
    loader = Batches([torch.arange(3)])
    save_training_state(tmp_path, wrapper)

    def draw():
        return (random.random(), np.random.rand(), torch.nn.functional.dropout(torch.ones(128)))

    expected = draw()
    wrapper.scaler = torch.amp.GradScaler("cpu", init_scale=2)
    from evals.evaluator import Evaluator

    cfg = Config(LoadConfig=Config(scheduler=Config(path=str(tmp_path))), EvalConfig=[])
    Evaluator(cfg, loader, wrapper)
    assert wrapper.scaler.get_scale() == 2
    restore_training_state(tmp_path, wrapper)
    next(iter(loader))
    assert wrapper.scaler.get_scale() == 128
    torch.testing.assert_close(draw(), expected, rtol=0, atol=0)
