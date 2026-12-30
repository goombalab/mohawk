"""Model construction, initialization and teacher inheritance."""
from pathlib import Path

import pytest
torch = pytest.importorskip("torch")

from transformers import AutoModelForCausalLM, LlamaConfig

from distill.optimizers import setup_gradients
from utils.build_model import build_local_model
from utils.config import Config, load_config


@pytest.fixture
def torch_runtime():
    from components._factory import apply_module_factory_kwargs

    return torch, apply_module_factory_kwargs


def test_apply_module_factory_kwargs_ignores_none_values(torch_runtime):
    torch, apply_module_factory_kwargs = torch_runtime
    module = torch.nn.Linear(2, 2)

    result = apply_module_factory_kwargs(module, {"device": None, "dtype": None})

    assert result is module
    assert module.weight.dtype == torch.float32


def test_apply_module_factory_kwargs_moves_parameters_and_buffers(torch_runtime):
    torch, apply_module_factory_kwargs = torch_runtime

    class ModuleWithBuffer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2))
            self.register_buffer("scale", torch.ones(2))

    module = ModuleWithBuffer()

    result = apply_module_factory_kwargs(
        module, {"device": torch.device("cpu"), "dtype": torch.float64}
    )

    assert result is module
    assert module.weight.device.type == "cpu"
    assert module.scale.device.type == "cpu"
    assert module.weight.dtype == torch.float64
    assert module.scale.dtype == torch.float64


def test_apply_module_factory_kwargs_does_not_materialize_meta_tensors(
    torch_runtime,
):
    torch, apply_module_factory_kwargs = torch_runtime
    module = torch.nn.Linear(2, 2, device="meta")

    result = apply_module_factory_kwargs(
        module, {"device": torch.device("cpu"), "dtype": torch.float64}
    )

    assert result is module
    assert module.weight.device.type == "meta"
    assert module.weight.dtype == torch.float64


@pytest.mark.usefixtures("offline")
def test_standalone_training_configs_build_with_original_attention_layouts():
    import run
    from components.registry import Registry
    from distill.distill import prepare_stages
    from utils.config import load_config

    layouts = {}
    for path in sorted(Path("configs").rglob("*.yaml")):
        cfg = load_config(path, resolve=False)
        if "Stages" in cfg or not {"ComponentsConfig", "TeacherConfig", "DistillConfig"} <= cfg.keys():
            continue
        args = run._help_parser().parse_args(["--config", str(path)])
        stage, = prepare_stages(cfg, args)
        c = stage.ComponentsConfig
        with torch.device("meta"):
            model = Registry(c.name)(config=c, device="meta", dtype=torch.float32)
        assert all(p.is_meta for p in model.parameters()), path
        if path.stem.startswith("mohawk_"):
            layouts[path.stem] = [i for i, layer in enumerate(model.backbone.layers)
                                  if hasattr(layer.mixer, "self_attn")]
    assert layouts == {f"mohawk_{i}": list(range(i if i < 5 else i - 5, 16, 5 if i < 5 else 4))
                       for i in range(9)}


@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize("tied", [True, False])
def test_lazy_config_loader_preserves_teacher_aliases_and_values(tmp_path, tied):
    from transformers import LlamaConfig, LlamaForCausalLM
    from utils.init_model import lazy_init

    teacher = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=tied,
        attn_implementation="eager",
    )).eval()
    teacher.save_pretrained(tmp_path)
    details = Config(dir=str(tmp_path), model_dtype="float32", attn_implementation="eager")
    load = Config(model=[Config(path=str(tmp_path), allow_missing_keys=False)])
    restored = lazy_init(Config(), details, load, "inference").module
    assert (restored.model.embed_tokens.weight is restored.lm_head.weight) is tied
    assert sum(p.numel() for p in restored.parameters()) == sum(p.numel() for p in teacher.parameters())
    ids = torch.arange(5)[None]
    torch.testing.assert_close(restored(ids).logits, teacher(ids).logits, rtol=0, atol=0)


@pytest.mark.usefixtures("offline")
def test_rotary_ssd_inherits_teacher_and_reuses_embeddings(native_checkpoint):
    from components.generation import InferenceParams
    from utils.build_model import build_local_model
    from utils.init_model import inherit_rope

    pure, cfg = native_checkpoint
    assert pure.backbone.rotary_emb is None
    spec = cfg.ComponentsConfig.MixerModel
    spec.Blocks[0].Layer.name = "DiscreteMamba2Rotary"
    spec.input.n_layer = spec.Blocks[0].n_layers = 2
    inherit_rope(spec, dict(rope_theta=12345., max_position_embeddings=512, rope_scaling=None))
    model = build_local_model(cfg.ComponentsConfig, device="cpu", dtype=torch.float32).eval()
    rotations = [layer.mixer.rotary_emb for layer in model.backbone.layers]
    assert all(r.config.rope_theta == 12345 and r.config.max_position_embeddings == 512 for r in rotations)
    calls = []
    for rotation in rotations:
        rotation.register_forward_hook(lambda *args: calls.append(1))
    ids = torch.arange(7)[None]
    with torch.no_grad():
        expected = model(ids).logits
        assert len(calls) == 1
        cache = InferenceParams(7, 1)
        model(ids[:, :-1], inference_params=cache)
        cache.seqlen_offset = 6
        torch.testing.assert_close(model(ids[:, -1:], inference_params=cache).logits, expected[:, -1:])


@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize("size,heads", [("3B", 24), ("8B", 32)])
def test_llama_control_uses_configured_attention_rope(size, heads):
    from utils.build_model import build_local_model

    cfg = Config.load(f"configs/Llama/{size}/llama/knowledge_distillation.yaml")
    c = cfg.ComponentsConfig
    backbone = c.MixerModel
    block = backbone.Blocks[0]
    c.input.vocab_size = 32
    backbone.input.n_layer = block.n_layers = 1
    backbone.input.d_model = heads * 8
    block.input.mlp_intermediate_size = 32
    model = build_local_model(c, device="cpu", dtype=torch.float32, attn_implementation="eager").eval()
    rotation = model.backbone.rotary_emb
    assert rotation.inv_freq.numel() == 4
    assert rotation.config.rope_theta == 500000
    assert rotation.config.rope_scaling == block.Layer.input.rope_scaling.to_dict()
    ids = torch.arange(7)[None]
    with torch.no_grad():
        actual = model(ids).logits
        model.backbone.rotary_emb = None
        torch.testing.assert_close(model(ids).logits, actual, atol=0, rtol=0)


@pytest.mark.usefixtures("offline")
def test_phi_presets_use_registered_native_components():
    from components.registry import Registry
    from utils.build_model import build_local_model

    for path in Path("configs/Phi").rglob("*.yaml"):
        cfg = Config.load(path, resolve=False)
        if "ComponentsConfig" in cfg:
            with torch.device("meta"):
                model = build_local_model(cfg.ComponentsConfig, device="meta", dtype=torch.float32)
            assert isinstance(model, Registry("CausalLM"))


@pytest.mark.usefixtures("offline")
def test_rectangular_mixer_initializers_and_depth():
    from components.cores.discrete_mamba2 import Mixer

    def build(depth, z="default", out="default", conv_bias=True):
        torch.manual_seed(7)
        return Mixer(8, d_inner=4, n_qk_heads=2, n_v_heads=2, d_state=2,
                     n_layer=depth, norm_cls="none", use_ref_impl=True, conv_bias=conv_bias,
                     initializer=dict(convolution="identity", out=out, z=z))

    shallow, deep = build(1), build(4, out="kaiming")
    torch.testing.assert_close(shallow.out_proj.weight, 2 * deep.out_proj.weight)
    x = torch.randn(1, 8, 8, requires_grad=True)
    for model in (build(2, z="zeros"), build(2, out="zeros"), build(2, conv_bias=False)):
        output = model(x)["hidden_states"]
        assert output.shape == x.shape and torch.isfinite(output).all()
        assert torch.isfinite(torch.autograd.grad(output.sum(), x)[0]).all()
        if not model.conv_bias:
            assert model.conv1d.bias is None
        else:
            assert not output.count_nonzero()


def test_meta_teacher_materialization_preserves_tied_embeddings():
    from utils.init_model import move_meta_to_cpu

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(LlamaConfig(
            hidden_size=16, num_attention_heads=2, num_key_value_heads=1,
            intermediate_size=32, num_hidden_layers=1, vocab_size=32, tie_word_embeddings=True,
        ))
    move_meta_to_cpu(model)
    assert model.model.embed_tokens.weight is model.lm_head.weight
    assert all(p.device.type == "cpu" for p in model.parameters())


def test_standalone_training_presets_build_with_trainable_parameters(offline):
    from dataloaders import sequence_length

    for path in sorted(Path("configs").glob("*/*/*/*.yaml")):
        if path.parent.name in ("base", "bases") or path.name == "pipeline.yaml":
            continue
        cfg = load_config(path)
        if not cfg.get("DistillConfig", {}).get("type") or "ComponentsConfig" not in cfg:
            continue
        assert sequence_length(cfg.TrainDataConfig) > 0, path
        if "optimizer" in cfg.LoadConfig:
            assert cfg.LoadConfig.optimizer.path, path
        with torch.device("meta"):
            model = build_local_model(cfg.ComponentsConfig, device="meta", dtype=torch.float32,
                                      attn_implementation=cfg.TrainConfig.get("attn_implementation", "eager"))
        setup_gradients(model, cfg.OptimizerConfig)
        assert any(p.requires_grad for p in model.parameters()), path
        if cfg.DistillConfig.type == "matrix_orientation":
            assert cfg.TeacherConfig.attn_implementation == "eager", path
            assert all(hasattr(block.mixer, "self_attn") or hasattr(block.mixer, "n_qk_heads")
                       for block in model.backbone.layers), path
