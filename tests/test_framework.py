"""Cross-cutting regressions for shared training, checkpoint and inference utilities."""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from components.generation import GenerationMixin, InferenceParams, sample
from utils.config import Config, resolve_config

pytestmark = pytest.mark.usefixtures("offline")


def test_config_references_and_round_trip(tmp_path):
    cfg = resolve_config(Config(width=32, nested=Config(size="${width}", name="run-${width}")))
    assert cfg.nested.size == 32 and cfg.nested.name == "run-32"
    for suffix in ("json", "yaml"):
        path = tmp_path / f"config.{suffix}"
        cfg.save(path)
        assert Config.load(path).to_dict() == cfg.to_dict()
    with pytest.raises(ValueError, match="Cyclic"):
        resolve_config(Config(a="${b}", b="${a}"))


def test_padded_decode_stops_rows_independently():
    class Model(GenerationMixin):
        def __call__(self, ids, inference_params, **kwargs):
            assert not ids.eq(0).any()
            memory = inference_params.key_value_memory_dict
            memory["total"] = memory.get("total", 0) + ids.sum(-1)
            logits = torch.nn.functional.one_hot(memory["total"] % 8, 8).float()
            return SimpleNamespace(logits=logits[:, None])

    model = Model()
    ids = torch.tensor([[0, 0, 2], [1, 2, 0]])
    histories = []

    def record(history, scores):
        histories.append(history.size(1))
        return False

    result = model.generate(ids, attention_mask=ids.ne(0), max_new_tokens=5, eos_token_id=[2, 6],
                            pad_token_id=7, top_k=0, do_sample=False, stopping_criteria=[record])
    assert result[:, 3:].tolist() == [[2, 7], [3, 6]]
    assert histories == [4, 5]
    assert sample(torch.tensor([[10., 0.], [0., 1.]]), top_k=0, min_p=0.99).tolist() == [0, 1]


def test_rotary_recurrent_cache_matches_full_forward():
    from components.cores.discrete_mamba2 import RotaryMixer

    mixer = RotaryMixer(d_model=16, d_state=8, n_v_heads=2, n_qk_heads=2, layer_idx=0,
                        chunk_size=8, norm_cls="none", use_ref_impl=True,
                        initializer=Config(z="default", out="default", convolution="identity"))
    x = torch.randn(2, 8, 16, requires_grad=True)
    expected = mixer(x)["hidden_states"]
    expected.square().mean().backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    with torch.no_grad():
        cache = InferenceParams(8, 2)
        parts = []
        for tokens in x.split([5, 1, 1, 1], dim=1):
            parts.append(mixer(tokens, inference_params=cache)["hidden_states"])
            cache.seqlen_offset += tokens.size(1)
        torch.testing.assert_close(torch.cat(parts, dim=1), expected)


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


def test_retry_reexecutes_request_and_propagates_exhaustion():
    from requests.exceptions import HTTPError
    from unittest.mock import Mock
    from utils.utils import retry_http

    request = Mock(side_effect=[HTTPError(), 42, HTTPError(), HTTPError()])
    assert retry_http(request, retries=2, delay=0) == 42
    with pytest.raises(HTTPError):
        retry_http(request, retries=2, delay=0)
    assert request.call_count == 4


def test_alignment_eval_uses_training_distance_and_restores_mode(monkeypatch):
    from evals import eval_hstates
    from distill.distill_steps import alignment

    class Student:
        model = torch.nn.Linear(1, 1)
        module = SimpleNamespace(backbone=SimpleNamespace(layers=[1]), forward_fn="original")

        def __call__(self, hidden_states, **kwargs):
            assert not self.model.training and kwargs["layer_idx"] == 0
            assert self.module.forward_fn == "original"
            return {"hidden_states": hidden_states}

    student = Student()
    data = [{"input_ids": torch.tensor([[1, 2]])}]
    monkeypatch.setattr(eval_hstates, "setup_dataloader", lambda **kwargs: data)
    states = [torch.zeros(1, 2, 2), torch.tensor([[[3, 4], [0, 0]]])]
    monkeypatch.setattr(alignment, "teacher_states", lambda *args: (states, None))
    evaluate = eval_hstates.evaluator(Config(), Config(), 1)
    assert evaluate(student, None)["eval_score"] == 2.5
    assert student.model.training and student.module.forward_fn == "original"
    states[-1] = torch.ones(1, 2, 1)
    with pytest.raises(ValueError):
        evaluate(student, None)
    assert student.model.training and student.module.forward_fn == "original"


def test_scheduler_preserves_independent_floors():
    from distill.schedule import setup_scheduler

    for name, start, end in (("wsd", .1, .1), ("wsd", .1, .2), ("cosine", .1, .2)):
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=1.)
        schedule = Config(name=name, warmup_start_lr=start, min_lr=end, warmup_steps=2, decay_steps=2)
        scheduler = setup_scheduler(optimizer, Config(lr=1., scheduler=schedule), 8)
        values = [scheduler.get_last_lr()[0]]
        for _ in range(8):
            optimizer.step()
            scheduler.step()
            values.append(scheduler.get_last_lr()[0])
        assert [values[0], values[2], values[-1]] == pytest.approx([start, 1., end])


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


def test_phi_alignment_uses_unnormalized_final_residual():
    from transformers import PhiConfig, PhiForCausalLM
    from distill.distill_steps.alignment import teacher_states

    teacher = PhiForCausalLM(PhiConfig(hidden_size=32, intermediate_size=64, vocab_size=64,
                                       num_attention_heads=4, num_hidden_layers=2)).eval()
    observed = []
    ids = torch.arange(5)[None]
    with teacher.model.final_layernorm.register_forward_pre_hook(
        lambda module, args: observed.append(args[0])
    ):
        states, _ = teacher_states(teacher, ids, None)
    torch.testing.assert_close(states[-1], observed[0], rtol=0, atol=0)
    torch.testing.assert_close(teacher.lm_head(teacher.model.final_layernorm(states[-1])),
                               teacher(ids).logits)


def test_last_token_eval_with_and_without_eos():
    from evals.eval_ppl import evaluator, HfEvalWrapper

    class Model(torch.nn.Module):
        def forward(self, input_ids, **kwargs):
            logits = torch.zeros(*input_ids.shape, 10)
            logits[0, 2, 4] = logits[1, 1, 3] = logits[2, 0, 2] = 10
            return SimpleNamespace(logits=logits)

    evaluate = evaluator.__new__(evaluator)
    evaluate.eval_type = "last_token"
    evaluate.n_batches, evaluate.eos_token_id, evaluate.pad_token_id = 1, 9, 0
    ids = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 9], [1, 2, 0, 0]])
    evaluate.dataloader = [dict(input_ids=ids, attention_mask=ids.ne(0))]
    assert evaluate(HfEvalWrapper(Model()))["accuracy"] == 1.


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


def test_hf_benchmark_runs_fixed_number_of_cached_steps():
    from tools.benchmark_throughput import _generate
    from transformers import LlamaConfig, LlamaForCausalLM

    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, eos_token_id=2,
    )).eval()

    def force_eos(ids, logits):
        logits.fill_(-torch.inf)
        logits[:, 2] = 0
        return logits

    ids = torch.tensor([[1, 3]])
    assert _generate(model, ids, 3, [force_eos]).tolist() == [[1, 3, 2, 2, 2, 2]]


def _distributed_generation(checkpoint):
    from accelerate import Accelerator
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from transformers import AutoTokenizer
    from utils.distributed import init_distributed, global_rank
    from utils.init_model import load_inference_wrapper
    from utils.build_model import build_n_load_model
    from evals.benchmark import DistributedHFLM

    original = [getattr(FSDP, name, None) for name in ("generate", "_sample")]
    with init_distributed(backend="gloo"):
        wrapper = load_inference_wrapper(checkpoint, "cpu")
        assert isinstance(wrapper.model, FSDP)
        assert [getattr(FSDP, name, None) for name in ("generate", "_sample")] == original
        wrapped = DistributedHFLM(wrapper, tokenizer=AutoTokenizer.from_pretrained(checkpoint),
                                  backend="causal", batch_size=2, max_length=32)
        assert isinstance(wrapped.accelerator, Accelerator)
        assert wrapped.model is wrapper
        assert wrapped.accelerator.gather(torch.tensor([global_rank])).tolist() == [0, 1]
        reference = build_n_load_model(checkpoint, device="cpu").model.eval()
        ids = torch.tensor([[1, 2, 3], [0 if global_rank == 0 else 1, 3, 4]])
        budget = 2 + global_rank
        options = dict(attention_mask=ids.ne(0), max_new_tokens=budget, do_sample=False)
        actual = wrapper.generate(ids, synced_gpus=True, **options)
        torch.testing.assert_close(actual, reference.generate(ids, **options), rtol=0, atol=0)
        if global_rank == 0:
            options["attention_mask"][0].zero_()
        with pytest.raises(ValueError, match="Every prompt"):
            wrapper.generate(ids, synced_gpus=True, **options)


@pytest.fixture
def native_checkpoint(tmp_path, chat_tokenizer):
    from utils.config import load_config
    from utils.build_model import build_local_model
    from utils.weights_utils import save_weights

    cfg = load_config("configs/Llama/1B/bases/llama_mamba2.yaml")
    c = cfg.ComponentsConfig
    c.input.vocab_size = 32
    m = c.MixerModel
    m.input.d_model = 32
    m.input.n_layer = m.Blocks[0].n_layers = 1
    m.Blocks[0].input.mlp_intermediate_size = 64
    ssm = m.Blocks[0].Layer.input
    ssm.n_qk_heads = ssm.n_v_heads = 4
    ssm.d_state = ssm.chunk_size = 8
    cfg.TrainConfig = Config(model_dtype="float32", mixed_precision=False, attn_implementation="eager")
    model = build_local_model(c, device="cpu", dtype=torch.float32).eval()
    save_weights(model.state_dict(), tmp_path, tmp_path, config=cfg)
    chat_tokenizer.save_pretrained(tmp_path)
    return model, cfg


def test_native_inference_precision_and_shared_generation(tmp_path, native_checkpoint):
    from tools.benchmark_throughput import _generate
    from utils.init_model import load_inference_wrapper

    model, cfg = native_checkpoint
    wrapper = load_inference_wrapper(tmp_path, "cpu")
    ids = torch.tensor([[1, 2, 3]])
    expected = model(ids).logits
    actual = wrapper(input_ids=ids).logits
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    positions = []

    def observe(tokens, scores):
        positions.append(tokens.size(1))
        return scores

    torch.testing.assert_close(_generate(model, ids, 2, [observe]), model.generate(ids, max_new_tokens=3))
    assert positions == [3, 4, 5]
    cfg.TrainConfig.mixed_precision = True
    cfg.save(tmp_path / "config.json")
    assert load_inference_wrapper(tmp_path, "cpu")(input_ids=ids).logits.dtype == torch.bfloat16


@pytest.mark.skipif(os.getenv("MOHAWK_TEST_FSDP") != "1", reason="opt in to two local workers")
def test_two_rank_generation_and_evaluation(tmp_path, native_checkpoint):
    import subprocess
    import sys

    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                    "--nproc-per-node=2", __file__, str(tmp_path)], check=True, timeout=180,
                   env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                        "PYTHONPATH": str(Path(__file__).resolve().parents[1])})


if __name__ == "__main__":
    import sys
    _distributed_generation(sys.argv[1])


def test_processed_generation_scores_follow_suppression(native_checkpoint):
    from transformers import SuppressTokensLogitsProcessor

    model, _ = native_checkpoint
    ids = torch.tensor([[0, 1, 2], [1, 2, 3]])
    original = model.generate(ids, attention_mask=ids.ne(0), max_new_tokens=1)
    banned = original[:, -1].unique().tolist()
    out = model.generate(ids, attention_mask=ids.ne(0), max_new_tokens=2, return_dict_in_generate=True,
                         output_scores=True, logits_processor=[SuppressTokensLogitsProcessor(banned)])
    scores = torch.stack(out.scores, dim=1)
    assert torch.isneginf(scores[..., banned]).all()
    torch.testing.assert_close(scores.argmax(-1), out.sequences[:, -2:])


def test_attention_preallocated_cache():
    from components.cores.LlamaAttention import Mixer

    layer = Mixer(0, 16, torch.device("cpu"), torch.float32, num_attention_heads=2,
                  num_key_value_heads=1, attn_implementation="eager").eval()
    x = torch.randn(2, 7, 16)
    cache = InferenceParams(7, 2, key_value_memory_dict={0: layer.allocate_inference_cache(2, 7)})
    with torch.no_grad():
        expected = layer(x)["hidden_states"]
        layer(x[:, :-1], inference_params=cache)
        cache.seqlen_offset = 6
        actual = layer(x[:, -1:], inference_params=cache)["hidden_states"]
    torch.testing.assert_close(actual, expected[:, -1:])


def test_rotary_ssd_inherits_teacher_and_reuses_embeddings(native_checkpoint):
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


def test_evaluation_backend_uses_native_and_hf_configs(tmp_path, native_checkpoint):
    from utils.checkpoints import model_backend

    _, cfg = native_checkpoint
    assert model_backend(tmp_path) == "mohawk"
    cfg.ComponentsConfig.save(tmp_path / "config.json")
    assert model_backend(tmp_path) == "mohawk"
    Config(model_type="llama").save(tmp_path / "config.json")
    assert model_backend(tmp_path) == "hf"
    with pytest.raises(ValueError, match="requires the hf"):
        model_backend(tmp_path, "mohawk")


@pytest.mark.parametrize("name,source", [("codestral", "mistralai/Mamba-Codestral-7B-v0.1"),
                                        ("falcon", "tiiuae/falcon-mamba-7b-instruct")])
def test_throughput_loads_published_weights(name, source, monkeypatch):
    from tools import benchmark_throughput as bench

    model = torch.nn.Linear(2, 2)
    model.config = SimpleNamespace()
    calls = []

    def load(path, **kwargs):
        calls.append((path, kwargs["local_files_only"]))
        return SimpleNamespace(model=model)

    monkeypatch.setattr(bench, "device", "cpu")
    monkeypatch.setattr(bench, "build_n_load_model", load)
    monkeypatch.setattr(bench, "get_tokenizer", lambda path, local_files_only: path)
    loaded, tokenizer = bench.load_model(name, local_files_only=True)
    assert calls == [(source, True)] and loaded is model and tokenizer == source


@pytest.mark.parametrize("family", ["falcon_mamba", "mamba2"])
def test_recurrent_transformers_benchmark_matches_full_forward(family):
    from transformers import AutoConfig, AutoModelForCausalLM
    from tools.benchmark_throughput import _generate

    config = AutoConfig.for_model(family, hidden_size=32, head_dim=8, num_heads=8, state_size=8,
                                  n_groups=1, expand=2, chunk_size=8, num_hidden_layers=1,
                                  vocab_size=32, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    model = AutoModelForCausalLM.from_config(config).eval()
    with torch.no_grad():
        tokens = _generate(model, torch.tensor([[1, 4, 5]]), 3, [])
        assert tokens.shape == (1, 7)
        for index in range(3, 7):
            logits = model(tokens[:, :index], use_cache=False).logits
            torch.testing.assert_close(tokens[:, index], logits[:, -1].argmax(-1))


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


def test_ddp_initial_sync_is_owned_by_pytorch(monkeypatch):
    from training_wrapper import DDPTrainingWrapper

    calls = []
    monkeypatch.setattr(DDPTrainingWrapper, "_broadcast_weights_from_rank0", lambda self: calls.append("manual"))
    monkeypatch.setattr(DDPTrainingWrapper, "_setup_optimizer", lambda self: None)
    monkeypatch.setattr(DDPTrainingWrapper, "_setup_ddp", lambda self: calls.append("ddp") or self.model)
    cfg = Config(TrainConfig=Config(), OptimizerConfig=Config(optimize_weights=Config(black_list=None, white_list=None)))
    for mode in ("train", "inference"):
        DDPTrainingWrapper(config=cfg, mode=mode, model=torch.nn.Linear(2, 2), weights_from_rank0=True)
    assert calls == ["ddp", "manual"]


def test_phi_presets_use_registered_native_components():
    from components.registry import Registry
    from utils.build_model import build_local_model

    for path in Path("configs/Phi").rglob("*.yaml"):
        cfg = Config.load(path, resolve=False)
        if "ComponentsConfig" in cfg:
            with torch.device("meta"):
                model = build_local_model(cfg.ComponentsConfig, device="meta", dtype=torch.float32)
            assert isinstance(model, Registry("CausalLM"))


@pytest.mark.parametrize("master", [True, False])
def test_incomplete_pretrained_teacher_rejected_before_hf_load(tmp_path, monkeypatch, master):
    from utils.init_model import load_teacher
    from utils import init_model

    (tmp_path / ".incomplete").touch()
    monkeypatch.setattr(init_model, "is_master", master)
    teacher = Config(pretrained=True, dir=str(tmp_path), model_dtype="float32", attn_implementation="eager")
    with pytest.raises(RuntimeError, match="Incomplete checkpoint"):
        load_teacher(Config(TeacherConfig=teacher))


def test_aliased_wandb_section_keeps_key_private():
    cfg = resolve_config(Config(wandb=Config(key="dummy-key", mode="offline"), backup="${wandb}"))
    assert cfg.backup.key == "dummy-key"
    assert cfg.to_dict(redact=True)["backup"] == {"key": "[REDACTED]", "mode": "offline"}


def test_fsdp_restore_separates_shared_adam_steps(tmp_path, monkeypatch):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from training_wrapper import FSDPTrainingWrapper

    model = torch.nn.Linear(4, 3)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 4)).sum().backward()
    optimizer.step()
    state = optimizer.state_dict()
    # Older FSDP exports gave every parameter in a flat block the same tensor.
    state["state"][1]["step"] = state["state"][0]["step"]
    path = tmp_path / "optimizer.pth"
    torch.save(state, path)
    monkeypatch.setattr(FSDP, "scatter_full_optim_state_dict", lambda state, model: state)
    wrapper = FSDPTrainingWrapper(model=model, optimizer=optimizer)
    wrapper._restore_optimizer(path)
    optimizer.step()
    assert [s["step"].item() for s in optimizer.state.values()] == [2, 2]


def test_selective_checkpoint_preserves_outputs_and_gradients():
    from copy import deepcopy
    from training_wrapper.BaseTrainingWrapper import BaseTrainingWrapper

    ref = torch.nn.Sequential(torch.nn.Sequential(
        torch.nn.Linear(32, 64, bias=False), torch.nn.SiLU(), torch.nn.Linear(64, 32, bias=False),
    ))
    model = deepcopy(ref)
    wrapper = BaseTrainingWrapper(model=model)
    wrapper.config = Config(TrainConfig=Config(activation_checkpointing="selective"))
    wrapper._checkpoint_layers(list(model))
    assert list(model.state_dict()) == list(ref.state_dict())
    x = torch.randn(2, 7, 32, requires_grad=True)
    actual, expected = model(x), ref(x)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    got = torch.autograd.grad(actual, (x, *model.parameters()), grad)
    want = torch.autograd.grad(expected, (x, *ref.parameters()), grad)
    torch.testing.assert_close(got, want)


def test_alignment_excludes_only_frozen_embedding_from_fsdp(monkeypatch):
    from importlib import import_module

    fsdp = import_module("training_wrapper.FSDPTrainingWrapper")
    monkeypatch.setattr(fsdp.torch_dist, "is_initialized", lambda: True)
    captured = {}

    def wrap(module, **options):
        captured.update(options)
        return module

    monkeypatch.setattr(fsdp, "_GenerationFSDP", wrap)
    model = torch.nn.Module()
    model.backbone = torch.nn.Module()
    model.backbone.embedding = torch.nn.Embedding(8, 4)
    model.backbone.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
    wrapper = fsdp.FSDPTrainingWrapper(config=Config(TrainConfig=Config(replicate_frozen_embedding=True)))
    wrapper._model = model
    wrapper.cpu_offload = False
    wrapper.use_orig_params = True
    with pytest.raises(ValueError, match="frozen embedding"):
        wrapper._setup_fsdp("SHARD_GRAD_OP", False)
    model.backbone.embedding.requires_grad_(False)
    wrapper._setup_fsdp("SHARD_GRAD_OP", False)
    assert captured["ignored_modules"] == [model.backbone.embedding]
    assert captured["sharding_strategy"].name == "SHARD_GRAD_OP"


def test_partial_checkpointing_keeps_prefix_and_replays_suffix():
    from training_wrapper.BaseTrainingWrapper import BaseTrainingWrapper
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper

    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    wrapper = BaseTrainingWrapper(model=model)
    wrapper.config = Config(TrainConfig=Config(activation_checkpointing="selective", uncheckpointed_layers=1))
    first = model[0]
    wrapper._checkpoint_layers(list(model))
    assert model[0] is first and isinstance(model[1], CheckpointWrapper)
    model(torch.randn(2, 4)).sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    wrapper.config.TrainConfig.uncheckpointed_layers = -1
    with pytest.raises(ValueError, match="uncheckpointed_layers"):
        wrapper._checkpoint_layers(list(model))


def test_teacher_fusion_preserves_attention_hooks_and_hidden_states():
    from transformers import LlamaConfig, LlamaForCausalLM
    from components.teacher import fuse_teacher_layers

    cfg = LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=64)
    model = LlamaForCausalLM(cfg).eval()
    tokens = torch.arange(16).reshape(2, 8)
    calls = []
    model.model.layers[0].self_attn.register_forward_hook(lambda *args: calls.append(1))
    with torch.no_grad():
        expected = model(tokens, use_cache=False).logits
        fuse_teacher_layers(model)
        actual = model(tokens, use_cache=False).logits
    torch.testing.assert_close(actual, expected)
    assert len(calls) == 2


def test_matrix_alignment_failure_does_not_change_full_forward(native_checkpoint):
    from distill.distill_steps import matrix_orientation

    model, cfg = native_checkpoint
    ids = torch.tensor([[1, 2, 3]])
    expected = model(input_ids=ids).logits

    class Student:
        module = model

        def __call__(self, **kwargs):
            return model(**kwargs)

    def teacher(**kwargs):
        hidden = model.backbone.embedding(ids)
        return SimpleNamespace(hidden_states=(hidden, hidden), attentions=(torch.empty(0),))

    def fail(module, args):
        raise RuntimeError("failed layer")

    with model.backbone.layers[0].register_forward_pre_hook(fail):
        with pytest.raises(RuntimeError, match="failed layer"):
            matrix_orientation.distill_step({"input_ids": ids}, Student(), teacher, cfg)
    torch.testing.assert_close(model(input_ids=ids).logits, expected, rtol=0, atol=0)


def test_validation_uses_configured_hidden_state_gap(monkeypatch):
    from evals import eval_hstates
    from distill.distill_steps import alignment

    class Student:
        model = torch.nn.Identity()
        module = SimpleNamespace(backbone=SimpleNamespace(layers=[1, 2]))

        def __call__(self, hidden_states, **kwargs):
            return {"hidden_states": hidden_states + 1}

    batch = {"input_ids": torch.tensor([[1]])}
    monkeypatch.setattr(eval_hstates, "setup_dataloader", lambda **kwargs: [batch])
    states = [torch.full((1, 1, 1), value) for value in (0., 5., 2.)]
    monkeypatch.setattr(alignment, "teacher_states", lambda *args: (states, None))
    cfg = Config(DistillConfig=Config(hstates_gap=2))
    assert eval_hstates.evaluator(cfg, Config(), 1)(Student(), None)["eval_score"] == 0


def test_plateau_validation_uses_training_temperature(monkeypatch):
    from evals import distillation

    class Student:
        model = torch.nn.Identity()

        def __call__(self, **kwargs):
            return SimpleNamespace(logits=torch.tensor([[[0., 4.]]]))

    def teacher(**kwargs):
        return SimpleNamespace(logits=torch.tensor([[[2., 0.]]]))

    batch = {"input_ids": torch.tensor([[0]])}
    class Loader:
        def __iter__(self):
            yield batch

        def close(self):
            pass

    monkeypatch.setattr(distillation, "setup_dataloader", lambda cfg: Loader())
    cfg = Config(ComponentsConfig=Config(input=Config(vocab_size=2)),
                 TrainConfig=Config(steps=3, teacher_switch=Config(min_delta=0., patience=1)),
                 DistillConfig=Config(temperature=2.))
    evaluate = distillation.evaluator(cfg, Config(), frequency=1)
    score = evaluate(Student(), teacher, step=1)["eval_score"]
    expected = torch.nn.functional.cross_entropy(torch.tensor([[0., 2.]]), torch.tensor([[2., 0.]]).softmax(-1))
    assert score == pytest.approx(expected.item())


def test_retrieval_cli_head_format():
    from utils.retrieval import parse_heads

    assert parse_heads(None) is None
    assert parse_heads("1:2,3:0") == [(1, 2), (3, 0)]
    with pytest.raises(ValueError):
        parse_heads("1,2")


def test_qwen_attention_transfer_preserves_groups_and_gate_rows(monkeypatch):
    from components.cores.discrete_mamba2 import Mixer
    from utils.init_weights import load_weights

    mixer = Mixer(8, n_qk_heads=4, n_v_heads=4, d_state=2, bias=True,
                  use_ref_impl=True, initializer=dict(convolution="default", out="default", z="default"))
    model = SimpleNamespace(backbone=SimpleNamespace(layers=[SimpleNamespace(mixer=mixer)]))
    prefix = "model.layers.0.self_attn."
    weights = {prefix + name + "_proj." + kind: torch.randn(shape)
               for name, rows in zip("qkvo", (8, 4, 4, 8), strict=True)
               for kind, shape in (("weight", (rows, 8)), ("bias", (rows,)))}
    monkeypatch.setattr("utils.build_model.attention_head_dim", lambda path: 2)
    monkeypatch.setattr("utils.init_weights.get_model_weights", lambda *args: weights)
    cfg = [dict(type="init_ssm_from_attention", path="tiny")]
    before = {name: param.clone() for name, param in mixer.named_parameters()}
    output = weights.pop(prefix + "o_proj.weight")
    with pytest.raises(ValueError, match="projection shapes"):
        weights[prefix + "o_proj.weight"] = output[:4]
        load_weights(model, torch.float32, cfg)
    for name, param in mixer.named_parameters():
        assert torch.equal(param, before[name])
    weights[prefix + "o_proj.weight"] = output
    _, loaded, missing = load_weights(model, torch.float32, cfg)
    assert len(loaded) == 4 and not missing
    for kind in ("weight", "bias"):
        x, b, c, rest = getattr(mixer.in_proj, kind).split((8, 8, 8, 12))
        for target, name in ((x, "v"), (b, "k")):
            assert torch.equal(target, weights[prefix + name + "_proj." + kind][[0, 1, 0, 1, 2, 3, 2, 3]])
        assert torch.equal(c, weights[prefix + "q_proj." + kind])
        assert torch.equal(rest, before["in_proj." + kind][24:])
        assert torch.equal(getattr(mixer.out_proj, kind), weights[prefix + "o_proj." + kind])


def test_device_resolution_honors_rank_and_explicit_cpu(monkeypatch):
    from utils import distributed

    monkeypatch.setattr(distributed, "local_rank", 3)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert distributed.get_device() == torch.device("cuda:1")
    assert distributed.get_device("cuda:0") == torch.device("cuda:0")
    assert distributed.get_device("cpu") == torch.device("cpu")


def test_synthetic_generation_keeps_process_random_state(monkeypatch):
    import random
    import numpy as np
    from dataloaders import synthetic

    tokenizer = SimpleNamespace(pad_token_id=0)
    monkeypatch.setattr(synthetic, "get_tokenizer", lambda *a, **kw: tokenizer)
    monkeypatch.setattr(synthetic.NeedleInHaystackDataset, "load_resources", lambda self: None)
    python, numpy = random.getstate(), np.random.get_state()
    a, b = (synthetic.NeedleInHaystackDataset("local", random_seed=123) for _ in range(2))
    assert [a.generate_random_uuid() for _ in range(3)] == [b.generate_random_uuid() for _ in range(3)]
    assert random.getstate() == python
    np.testing.assert_equal(np.random.get_state(), numpy)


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


@torch.no_grad()
def test_recurrent_cache_keeps_storage_and_head_mask_during_decode():
    from components.cores.discrete_mamba2 import Mixer

    mixer = Mixer(d_model=16, d_state=8, n_v_heads=2, n_qk_heads=2, layer_idx=0,
                  chunk_size=8, norm_cls="none", use_ref_impl=True,
                  initializer=Config(z="default", out="default", convolution="identity")).eval()
    mixer.ignore_heads = [0]
    x = torch.randn(2, 8, 16)
    state = mixer.allocate_inference_cache(2, 8, dtype=torch.float64)
    original = state.copy()
    cache = InferenceParams(8, 2, key_value_memory_dict={0: state})
    mixer(x[:, :-1], inference_params=cache)
    cache.seqlen_offset = 7
    result = mixer(x[:, -1:], inference_params=cache)["hidden_states"]
    torch.testing.assert_close(result, mixer(x)["hidden_states"][:, -1:])
    assert all(state[k] is tensor and tensor.dtype == torch.float64 for k, tensor in original.items())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        implicit = mixer._get_states_from_cache(InferenceParams(8, 2), 2)
        assert all(t.dtype == torch.bfloat16 for t in implicit.values())


def test_training_metrics_reduce_before_exponentiating(monkeypatch):
    from utils import logging

    monkeypatch.setattr(logging.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(logging.dist, "get_world_size", lambda: 2)

    def reduce(value, op=None):
        if op == logging.dist.ReduceOp.MAX:
            value.fill_(7)
        else:
            value.add_(3)

    monkeypatch.setattr(logging.dist, "all_reduce", reduce)
    progress = logging.TrainingMetrics("kd", torch.device("cpu"), torch.exp)
    progress.start_step()
    score = progress.finish_step([torch.tensor(0.25), torch.tensor(0.75)], 1, 10)
    assert score == pytest.approx(torch.tensor(2.).exp().item())
    assert progress.times == [7]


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


def test_benchmark_names_and_rng_are_isolated(monkeypatch):
    import random
    import numpy as np
    import pandas as pd
    from evals import benchmark
    from evals.evaluator import Evaluator

    def evaluate(self, wrapper, **kwargs):
        random.seed(5)
        np.random.seed(5)
        torch.manual_seed(5)
        score = self.num_fewshot or 1
        return dict(eval_score=score, task_results=pd.DataFrame({"Result": {"task": score}}))

    monkeypatch.setattr(benchmark.evaluator, "_evaluate", evaluate)
    evaluations = [Config(Evaluation="benchmark", frequency=1, save_latest=True,
                          tokenizer="local", tasks=["task"], num_fewshot=n) for n in (None, 5)]
    cfg = Config(EvalConfig=evaluations, ManagementConfig=Config(paths=Config(save_dir="out")))
    wrapper = SimpleNamespace(config=cfg, model=torch.nn.Identity())
    evaluator = Evaluator(cfg, None, wrapper)
    paths = []
    monkeypatch.setattr(evaluator, "save", lambda path, report: paths.append(path.name))
    evaluator.set_step(1)
    before = random.getstate(), np.random.get_state(), torch.get_rng_state()
    metrics = evaluator.eval()
    assert random.getstate() == before[0]
    np.testing.assert_equal(np.random.get_state(), before[1])
    assert torch.equal(torch.get_rng_state(), before[2])
    assert paths == ["latest_eval_lm", "latest_eval_lm_5shot"]
    for name, score in (("eval_lm", 1), ("eval_lm_5shot", 5)):
        assert metrics[f"{name}/eval_score"] == metrics[f"{name}/Benchmark/task"] == score


def _shard_overflow(rank, rendezvous):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from training_wrapper import FSDPTrainingWrapper

    torch.distributed.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        model = FSDP(torch.nn.Linear(4, 4, bias=False), use_orig_params=True, device_id=torch.device("cpu"))
        opt = torch.optim.AdamW(model.parameters())
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
        wrapper = FSDPTrainingWrapper(model=model, optimizer=opt, scheduler=scheduler, device="cpu")
        shard = next(model.parameters())
        initial = shard.detach().clone()
        for clip, value in ((True, float("inf")), (False, float("nan"))):
            wrapper(torch.ones(2, 4)).sum().backward()
            if rank == 1:
                shard.grad[0] = value
            if clip:
                wrapper.clip_grad_norm(1.)
            wrapper.step()
            assert torch.equal(initial, shard) and shard.grad is None
            assert not opt.state and scheduler.last_epoch == 0
        wrapper(torch.ones(2, 4)).sum().backward()
        wrapper.step()
        assert scheduler.empty_updates == 2 and scheduler.last_epoch == 1
        assert not torch.equal(initial, shard) and shard.isfinite().all()
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(os.getenv("MOHAWK_TEST_FSDP") != "1", reason="opt in to two local workers")
def test_nonfinite_shard_skips_entire_update(tmp_path):
    torch.multiprocessing.spawn(_shard_overflow, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)


@torch.no_grad()
def test_cached_prefill_bounds_scan_and_preserves_tail(native_checkpoint, monkeypatch):
    from components.cores import discrete_mamba2_ref as ref

    model, _ = native_checkpoint
    ids = torch.randint(0, 32, (2, 68))
    expected = model(ids).logits
    sizes = []
    original = ref.segsum

    def observe(x):
        sizes.append(x.size(-1))
        return original(x)

    monkeypatch.setattr(ref, "segsum", observe)
    cache = InferenceParams(68, 2)
    prefix = model(ids[:, :-1], inference_params=cache).logits
    cache.seqlen_offset = 67
    last = model(ids[:, -1:], inference_params=cache).logits
    assert max(sizes) <= 8
    torch.testing.assert_close(torch.cat((prefix, last), 1), expected)


def test_backbone_shares_packing_across_layers(native_checkpoint, monkeypatch):
    from components.cores import discrete_mamba2
    from components.packing import sequence_packing

    model, _ = native_checkpoint
    model.backbone.layers.append(model.backbone.layers[0])
    positions = torch.tensor([[0, 1, 0, 1]])
    ids = torch.tensor([[1, 2, 3, 4]])
    expected = model(ids, position_ids=positions, packing=sequence_packing(positions)).logits
    monkeypatch.setattr(discrete_mamba2, "sequence_packing", lambda *_: pytest.fail("layer recomputed packing"))
    torch.testing.assert_close(model(ids, position_ids=positions).logits, expected)


def test_dense_orientation_skips_recurrent_output(native_checkpoint, monkeypatch):
    from distill.distill_steps import matrix_orientation
    from distill.losses import matrix_distance

    model, cfg = native_checkpoint
    ids = torch.tensor([[1, 2, 3, 4]])
    positions = torch.tensor([[0, 1, 0, 1]])
    hidden = model.backbone.embedding(ids).detach()
    target = torch.randn(1, 4, 4, 4)
    matrix = model(layer_idx=0, hidden_states=hidden, position_ids=positions,
                   return_mixer_matrix=True, run_mlp_component=False)["transfer_matrix"]
    expected = matrix_distance(matrix, target, None)
    mixer = model.backbone.layers[0].mixer
    grad = torch.autograd.grad(expected, mixer.in_proj.weight)[0]
    monkeypatch.setattr(mixer, "_output", lambda *args: pytest.fail("unneeded output"))

    class Student:
        module = model
        backward = staticmethod(torch.autograd.backward)

        def __call__(self, **kwargs):
            return model(**kwargs)

    def teacher(**kwargs):
        return SimpleNamespace(hidden_states=(hidden, hidden), attentions=(target,))

    score = matrix_orientation.distill_step(dict(input_ids=ids, position_ids=positions), Student(), teacher, cfg)
    assert score[0] == pytest.approx(expected.item())
    torch.testing.assert_close(mixer.in_proj.weight.grad, grad)


def test_evaluator_resume_by_identity(monkeypatch):
    from evals import evaluator

    items = [Config(Evaluation="benchmark", tokenizer="local", tasks=["task"], name=name,
                    num_fewshot=n) for name, n in (("zero", 0), ("five", 5))]
    cfg = Config(EvalConfig=items)
    first = evaluator.Evaluator(cfg, None, None)
    assert not hasattr(first, "teacher_wrapper")
    scores = dict(zip(first.score_keys, (0.6, 0.8)))
    cfg.LoadConfig = Config(scheduler=Config(path="local"))
    items.reverse()
    monkeypatch.setattr(evaluator, "load_evaluation_scores", lambda _: scores)
    assert evaluator.Evaluator(cfg, None, None).bests == [{"eval_score": 0.8}, {"eval_score": 0.6}]
    items[0].tasks = ["different"]
    assert evaluator.Evaluator(cfg, None, None).bests[0] is None


def _uneven_validation(rank, rendezvous):
    import torch.distributed as dist
    from evals.eval_api import evaluation_batches

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        batch = {"input_ids": torch.ones(1, 3, dtype=torch.long)}
        seen = []
        for data, active in evaluation_batches([batch] * (2 * rank), 3, "cpu"):
            dist.barrier()
            seen.append((active, data["input_ids"].size(1)))
        assert seen == [(bool(rank), 3 if rank else 2)] * 2
    finally:
        dist.destroy_process_group()


def test_uneven_validation_aligns_forwards(tmp_path):
    torch.multiprocessing.spawn(_uneven_validation, args=((tmp_path / "eval").as_uri(),), nprocs=2)


def test_falcon_cache_and_document_boundaries():
    from components.generation import supports_cuda_graphs
    from utils.build_model import build_local_model
    from utils.config import load_config

    cfg = load_config("configs/Falcon/7B/bases/falcon.yaml").ComponentsConfig
    cfg.input.vocab_size = 32
    body = cfg.MixerModel
    body.input.d_model = 32
    body.input.n_layer = body.Blocks[0].n_layers = 2
    model = build_local_model(cfg, dtype=torch.float32, device="cpu").eval()
    tokens = torch.arange(1, 13).reshape(2, 6)
    with torch.no_grad():
        full = model(tokens).logits
        cache = InferenceParams(8, 2)
        model(tokens[:, :4], inference_params=cache)
        for i in (4, 5):
            cache.seqlen_offset = i
            actual = model(tokens[:, i:i+1], inference_params=cache).logits
            torch.testing.assert_close(actual, full[:, i:i+1])
        assert not supports_cuda_graphs(model)
    packed = model(tokens, position_ids=torch.tensor([[0, 1, 2, 0, 1, 2]])).logits
    separate = model(tokens[:, 3:]).logits
    torch.testing.assert_close(packed[:, 3:], separate)
    packed[:, 3:].sum().backward()
    assert not model.backbone.embedding.weight.grad[tokens[:, :3]].any()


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


def test_fixed_perplexity_window_and_short_updates(tmp_path):
    from distill.distill_steps.registry import Registry
    from evals.eval_ppl import HfEvalWrapper, evaluator
    from transformers import LlamaConfig, LlamaForCausalLM

    path = tmp_path / "ids.pt"
    torch.save(torch.arange(20), path)
    data = Config(loaders=["TokenFile", "TorchDataLoader"], TokenFile=Config(path=str(path), max_seq_len=4),
                  TorchDataLoader=Config(batch_size=1, num_workers=0))
    model = HfEvalWrapper(LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, num_attention_heads=2,
                                                       intermediate_size=32, num_hidden_layers=1)))
    evaluate = evaluator(Config(), data, 1)
    first = evaluate(model)
    assert first == evaluate(model)
    state = evaluate.dataloader.state_dict()
    for objective in ("matrix_orientation", "knowledge_distillation", "dpo"):
        step = Registry(Config(type=objective))
        with pytest.raises(ValueError, match="exhausted"):
            list(step.microbatches(iter([{}]), Config(accumulation_steps=2), None))
    torch.save(torch.arange(20).flip(0), path)
    with pytest.raises(ValueError, match="layout"):
        evaluator(Config(), data, 1).dataloader.load_state_dict(state)


def test_benchmark_primary_metric_and_direction(monkeypatch):
    from evals import benchmark

    def results(metric, values):
        return benchmark.aggregate_results({"results": {metric: values}}, [metric])

    frame = results("other", {"f1,none": 0.7, "f1_stderr,none": 0.05})
    assert frame.loc["AVG", "Result"] == 0.7
    frame = results("wiki", {"word_perplexity,none": 50.})
    monkeypatch.setattr(benchmark, "_benchmark", lambda *a, **kw: frame)
    monkeypatch.setattr(benchmark, "HFLM", lambda *a, **kw: None)
    evaluate = benchmark.evaluator(tasks=["wiki"], tokenizer="local")
    assert not evaluate.is_better({"eval_score": 10.}, evaluate._evaluate(None))
    with pytest.raises(ValueError, match="direction"):
        benchmark.aggregate_results({"results": {"a": {"acc,none": 0.5}, "b": {"word_perplexity,none": 5}}},
                                    ["a", "b"])


def test_falcon_teacher_packed_residuals_and_logits():
    from transformers import FalconMambaConfig, FalconMambaForCausalLM
    from components.teacher import teacher_forward
    from distill.distill_steps.alignment import teacher_states

    teacher = FalconMambaForCausalLM(FalconMambaConfig(hidden_size=32, num_hidden_layers=2, vocab_size=32)).eval()
    tokens = torch.arange(1, 13).reshape(2, 6)
    positions = torch.tensor([[0, 1, 0, 1, 2, 3], [0, 1, 2, 0, 1, 2]])
    states, _ = teacher_states(teacher, tokens, positions)
    logits = teacher_forward(teacher, tokens, positions, use_cache=False).logits
    for row, start in enumerate((2, 3)):
        doc = tokens[row:row+1, start:]
        reference, _ = teacher_states(teacher, doc, None)
        for packed, single in zip(states, reference, strict=True):
            torch.testing.assert_close(packed[row:row+1, start:], single)
        torch.testing.assert_close(logits[row:row+1, start:], teacher(doc, use_cache=False).logits)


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


def test_small_vocab_prompt(tmp_path, native_checkpoint, monkeypatch):
    import runpy
    import sys

    monkeypatch.setattr(sys, "argv", ["generate", "--model", str(tmp_path), "--local_files_only",
                                     "--promptlen", "10", "--genlen", "2", "--repeats", "1"])
    runpy.run_module("tools.generate", run_name="__main__")


def test_cuda_inference_policy(tmp_path, native_checkpoint, monkeypatch):
    from utils.build_model import build_n_load_model
    from utils.init_model import load_inference_wrapper

    # Inspect the loaded CPU weights before the CUDA transfer.
    monkeypatch.setattr(torch.nn.Module, "to", lambda self, *args, **kwargs: self)
    monkeypatch.setattr("utils.init_model.get_device", torch.device)
    monkeypatch.setattr("utils.init_model.lazy_init", lambda **kwargs: kwargs["details_cfg"])
    details = load_inference_wrapper(tmp_path, "cuda:0")
    model = build_n_load_model(str(tmp_path), device="cuda:0").model
    assert (details.model_dtype, next(model.parameters()).dtype) == ("bfloat16", torch.bfloat16)
    explicit = build_n_load_model(str(tmp_path), device="cuda", model_dtype=torch.float32)
    assert next(explicit.model.parameters()).dtype == torch.float32
