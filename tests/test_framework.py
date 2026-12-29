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
    from utils.build_model import load_checkpoint_config

    def fail(directory):
        (Path(directory) / "config.json").write_text("{}")
        raise OSError("disk full")

    cfg = Config(EvalConfig=[], ManagementConfig=Config(paths=Config(save_dir=str(tmp_path))))
    cfg.save(tmp_path / "config.json")
    student = SimpleNamespace(config=cfg, write_checkpoint_files=fail, broadcast=lambda path: path)
    with pytest.raises(OSError, match="disk full"):
        Evaluator(cfg, None, student, None).save()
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
    from distill.distill_steps import hidden_state_alignment as alignment

    class Student:
        model = torch.nn.Linear(1, 1)
        module = SimpleNamespace(backbone=SimpleNamespace(layers=[1]), forward_fn="original")

        def __call__(self, hidden_states, **kwargs):
            assert not self.model.training and self.module.forward_fn == "_layer_forward"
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
    from distill.utils import setup_scheduler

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
    from distill.utils import load_scheduler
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
    Evaluator(cfg, SimpleNamespace(state_dict=lambda: {}), student, None).save()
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
    from utils.build_model import model_backend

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
    from utils.build_model import load_checkpoint_config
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
    from utils.build_model import build_local_model, get_tokenizer, load_checkpoint_config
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
            assert isinstance(model, Registry("LayeredMambaLM"))


@pytest.mark.parametrize("master", [True, False])
def test_incomplete_pretrained_teacher_rejected_before_hf_load(tmp_path, monkeypatch, master):
    from distill.main import load_teacher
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
    from components.blocks.DoubleMixerBlock import fuse_teacher_layers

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
