"""Generation, cached decoding and inference precision."""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from components.generation import GenerationMixin, InferenceParams, sample
from utils.config import Config

pytestmark = pytest.mark.usefixtures("offline")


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


def test_small_vocab_prompt(tmp_path, native_checkpoint, monkeypatch):
    import runpy
    import sys

    monkeypatch.setattr(sys, "argv", ["generate", "--model", str(tmp_path), "--local_files_only",
                                     "--promptlen", "10", "--genlen", "2", "--repeats", "1"])
    runpy.run_module("tools.generate", run_name="__main__")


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


@pytest.mark.skipif(os.getenv("MOHAWK_TEST_FSDP") != "1", reason="opt in to two local workers")
def test_two_rank_generation_and_evaluation(tmp_path, native_checkpoint):
    import subprocess
    import sys

    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                    "--nproc-per-node=2", __file__, str(tmp_path)], check=True, timeout=180,
                   env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                        "PYTHONPATH": str(Path(__file__).resolve().parents[1])})


@pytest.mark.parametrize("wrapper_name", ["CentralizedTrainingWrapper", "DDPTrainingWrapper"])
def test_teacher_forward_and_generate_use_shared_inference_context(wrapper_name, offline):
    import training_wrapper
    from training_wrapper.BaseTrainingWrapper import BaseTrainingWrapper

    class Model(torch.nn.Module):
        def forward(self, x):
            return x * 2

        def generate(self, x):
            return self(x) + 1

    cls = getattr(training_wrapper, wrapper_name)
    assert cls.__call__ is BaseTrainingWrapper.__call__
    wrapper = cls(model=Model(), mode="inference", config=Config(), mixed_precision=False)
    x = torch.ones(2, requires_grad=True)
    assert not wrapper(x).requires_grad
    assert not wrapper.generate(x).requires_grad
    torch.testing.assert_close(wrapper.generate(x), torch.full_like(x, 3))


if __name__ == "__main__":
    import sys
    _distributed_generation(sys.argv[1])
