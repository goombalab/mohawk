import os
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import AutoModelForCausalLM, LlamaConfig, Qwen2Config

import run
from components.blocks.DoubleMixerBlock import DoubleMixerBlock
from evals.retrieval import GROUPS, benchmark_coverage, cache_bytes, rank_heads
from distill.distill import prepare_stages
from pipeline_helpers import assert_retrieval_layout, local_pipeline
from utils.build_model import build_local_model, build_n_load_model
from utils.config import Config, load_config
from utils.retrieval import HEAD_RANKINGS, resolve_heads, select_heads, transfer_heads


@pytest.mark.parametrize("family", ["Llama/1B", "Qwen2/1.5B"])
def test_head_budgets_preserve_the_ranked_prefix(family):
    cfg = resolve_heads(load_config(f"configs/{family}/hybrid/pipeline.yaml"))
    ranking = HEAD_RANKINGS[cfg.TeacherConfig.dir]
    previous = set()
    for count in (0, 5, 10, 20, 30, 40):
        cfg.DistillConfig.heads = count
        select_heads(cfg, ranking)
        blocks = cfg.ComponentsConfig.MixerModel.Blocks
        selected = {(i, head) for i, block in enumerate(blocks) for head in block.heads}
        assert previous <= selected == set(ranking[:count])
        assert len(selected) == count
        assert all(len(b.heads) == b.attn_layer.input.num_attention_heads for b in blocks)
        previous = selected
    if family == "Llama/1B":
        assert set(ranking[:10]) == {(9, 25), (4, 4), (10, 26), (0, 20), (8, 20),
                                    (8, 19), (8, 16), (7, 22), (10, 20), (5, 5)}


@pytest.mark.parametrize("ranking", [[[0, 1]], [[0, 1], [0, 1]], [[0, 2], [16, 0]], [[0, -1], [0, 0]]])
def test_invalid_ranking(ranking):
    cfg = resolve_heads(load_config("configs/Llama/1B/hybrid/pipeline.yaml"))
    cfg.DistillConfig.heads = 2
    with pytest.raises(ValueError):
        select_heads(cfg, ranking)


@pytest.mark.parametrize("family,config_cls", [("Llama/1B", LlamaConfig), ("Qwen2/1.5B", Qwen2Config)])
def test_gqa_transfer_and_single_shared_projection(family, config_cls):
    cfg = resolve_heads(load_config(f"configs/{family}/hybrid/pipeline.yaml"))
    block = cfg.ComponentsConfig.MixerModel.Blocks[0]
    block.input.mlp_intermediate_size = 64
    ssm = block.ssm_layer.input
    ssm.n_v_heads = ssm.n_qk_heads = 4
    ssm.d_state = ssm.headdim = ssm.chunk_size = 8
    attention = block.attn_layer.input
    attention.num_attention_heads = attention.num_key_value_heads = 2
    attention.head_dim = 8
    model = DoubleMixerBlock(32, block, {"device": "cpu", "dtype": torch.float32}, 0,
                               attn_implementation="eager")
    config = config_cls(hidden_size=32, head_dim=8, num_attention_heads=4, num_key_value_heads=2,
                        intermediate_size=64, num_hidden_layers=1, vocab_size=32)
    teacher = AutoModelForCausalLM.from_config(config).model.layers[0].self_attn
    # Both queries share KV group 1. Reversing their order catches sorted slicing.
    transfer_heads(model, teacher, [3, 2])
    target = model.mixer2.self_attn
    for key in ("q_proj", "k_proj", "v_proj"):
        src, dst = getattr(teacher, key), getattr(target, key)
        order = [3, 2] if key == "q_proj" else [1, 1]
        torch.testing.assert_close(dst.weight, src.weight.reshape(-1, 8, 32)[order].reshape(16, 32))
        if src.bias is not None:
            torch.testing.assert_close(dst.bias, src.bias.reshape(-1, 8)[order].flatten())
    assert isinstance(target.o_proj, nn.Identity)
    assert isinstance(model.mixer1.out_proj, nn.Identity)
    assert model.mixer1.n_v_heads == 2
    x = torch.randn(2, 7, 32)
    normed = model.input_layernorm(x)
    a = model.mixer2(normed)["hidden_states"]
    r = model.mixer1(normed)["hidden_states"]
    aligned = (a - a.mean(-1, True)) / (a.std(-1, keepdim=True) + 1e-5)
    aligned = aligned * (r.std(-1, keepdim=True) + 1e-5) + r.mean(-1, True)
    first, second = aligned.chunk(2, -1)
    expected = teacher.o_proj(torch.cat([r, second, first], -1))
    torch.testing.assert_close(model(x, run_mlp_component=False)["hidden_states"], expected)
    result = model(x, return_mixer_matrix=True)
    matrices = result["transfer_matrix"]
    assert matrices.shape == (2, 4, 7, 7)
    torch.testing.assert_close(matrices[:, :2], model.mixer2(normed, return_mixer_matrix=True)["transfer_matrix"])
    torch.testing.assert_close(matrices[:, 2:], model.mixer1(normed, return_mixer_matrix=True)["transfer_matrix"])
    torch.testing.assert_close(result["hidden_states"], model(x)["hidden_states"], atol=0, rtol=0)


def test_cache_accounting_and_group_means():
    cfg = resolve_heads(load_config("configs/Llama/1B/hybrid/arch_10_dstate_8.yaml"))
    state = 502 * 64 * 8 * 2
    kv = 10 * 64 * 4 * 4096
    assert cache_bytes(cfg, 4096) == {"state_bytes": state, "kv_bytes": kv, "total_bytes": state + kv}
    teacher = {task: 0.5 for tasks in GROUPS.values() for task in tasks}
    teacher["kv"] = 1.0
    student = dict(teacher, kv=0.4, piqa=0.8)
    assert benchmark_coverage(student, teacher) == pytest.approx({"knowledge": 110, "retrieval": 80})


def test_ablation_ranks_every_head_and_removes_hooks():
    config = LlamaConfig(hidden_size=16, num_attention_heads=2, num_key_value_heads=1,
                         intermediate_size=32, num_hidden_layers=2, vocab_size=32)
    teacher = AutoModelForCausalLM.from_config(config).eval()
    ids = torch.arange(8)
    before = teacher(ids[None]).logits.detach()
    scores = rank_heads(teacher, [(ids, 7)])
    assert {(layer, head) for _, layer, head in scores} == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert scores == sorted(scores, key=lambda item: -item[0])
    torch.testing.assert_close(teacher(ids[None]).logits, before)


def test_retrieval_cli_scores_and_ranking(tmp_path, monkeypatch, capsys):
    import json
    import sys
    from types import SimpleNamespace

    from evals import retrieval

    teacher = AutoModelForCausalLM.from_config(LlamaConfig(
        hidden_size=16, num_attention_heads=2, num_key_value_heads=1,
        intermediate_size=32, num_hidden_layers=1, vocab_size=32,
    )).eval()
    tokenizer = SimpleNamespace(encode=lambda text: [1, 2] if text.endswith(" ") else [1, 2, 3])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(retrieval, "get_tokenizer", lambda *args: tokenizer)
    monkeypatch.setattr(retrieval, "build_n_load_model", lambda *a, **kw: SimpleNamespace(model=teacher))
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps({key: 0.5 for tasks in GROUPS.values() for key in tasks}))
    rank = tmp_path / "ranking.json"
    argv = ["retrieval", "--config", "configs/Llama/1B/hybrid/pipeline.yaml"]
    monkeypatch.setattr(sys, "argv", argv + [
        "--rank", str(rank), "--samples", "2", "--checkpoint", "student",
        "--student-scores", str(scores), "--teacher-scores", str(scores),
    ])
    retrieval.main()
    result = json.loads(capsys.readouterr().out)
    assert result["coverage"] == {"knowledge": 100, "retrieval": 100}
    assert sorted(json.loads(rank.read_text())) == [[0, 0], [0, 1]]
    assert len(json.loads(rank.with_suffix(".drops.json").read_text())) == 2
    monkeypatch.setattr(sys, "argv", argv + ["--length", "4096"])
    retrieval.main()
    assert json.loads(capsys.readouterr().out)["kv_bytes"] == 4096 * 10 * 64 * 4


def test_retrieval_examples_use_registered_yaml_source(monkeypatch):
    from types import SimpleNamespace
    from dataloaders import DATASETS
    from evals.retrieval import examples

    observed = []

    def source(iterable, num_pairs, seed):
        observed.append((num_pairs, seed))
        return ["key 123"]

    tokenizer = SimpleNamespace(encode=lambda text: [1, 2] if text.endswith(" ") else [1, 2, 3, 4])
    monkeypatch.setitem(DATASETS, "KVRetrieval", source)
    ids, start = next(examples(tokenizer, 1, 17))
    assert observed == [(50, 17)]
    assert ids.tolist() == [1, 2, 3, 4]
    assert start == 2


def test_registered_retrieval_restores_best_score_and_train_mode(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from evals import retrieval
    from evals.evaluator import Evaluator
    from utils.config import Config

    monkeypatch.setattr(retrieval, "get_tokenizer", lambda source: None)
    monkeypatch.setattr(retrieval, "examples", lambda *args: [])
    scores = iter([0.75, 0.5])
    monkeypatch.setattr(retrieval, "kv_retrieval_accuracy", lambda model, data: next(scores))
    cfg = Config(TeacherConfig=Config(dir="local"), EvalConfig=[Config(Evaluation="retrieval", frequency=1)],
                 ManagementConfig=Config(paths=Config(save_dir=str(tmp_path))))
    student = SimpleNamespace(config=cfg, model=nn.Linear(1, 1), write_checkpoint_files=lambda directory: None, broadcast=lambda path: path)
    loader = SimpleNamespace(state_dict=lambda: {})
    first = Evaluator(cfg, loader, student)
    first.set_step(1)
    assert first.eval()["kv_accuracy"] == 0.75
    assert student.model.training
    first.save()
    cfg.LoadConfig = Config(scheduler=Config(path=str(tmp_path)))
    resumed = Evaluator(cfg, loader, student)
    resumed.set_step(2)
    assert resumed.eval()["kv_accuracy"] == 0.5
    assert resumed.bests[0]["eval_score"] == 0.75


@pytest.mark.usefixtures("offline")
def test_retrieval_cli_head_format():
    from utils.retrieval import parse_heads

    assert parse_heads(None) is None
    assert parse_heads("1:2,3:0") == [(1, 2), (3, 0)]
    with pytest.raises(ValueError):
        parse_heads("1,2")


@pytest.mark.usefixtures("offline")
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


@pytest.mark.parametrize("recipe,heads", [("Llama/1B", 20), ("Qwen2/1.5B", 40)])
def test_retrieval_head_layout(recipe, heads):
    cfg = load_config(f"configs/{recipe}/hybrid/pipeline.yaml")
    cfg.DistillConfig.heads = heads
    resolve_heads(cfg)
    with torch.device("meta"):
        model = build_local_model(cfg.ComponentsConfig, device="meta", dtype=torch.float32,
                                  attn_implementation="eager")
    assert_retrieval_layout(model, heads, cfg.ComponentsConfig.MixerModel.input.num_attention_heads)


def test_transfer_cli_reuses_student_initialization(tmp_path, monkeypatch, offline):
    from tools import hybrid_weights_transfer
    args = local_pipeline("Llama/1B/hybrid", tmp_path)
    output = tmp_path / "transfer"
    monkeypatch.setattr(sys, "argv", ["transfer", "--config", args[1], "--output", str(output)])
    hybrid_weights_transfer.main()
    model = build_n_load_model(str(output), device="cpu").model
    teacher = AutoModelForCausalLM.from_pretrained(tmp_path / "base")
    assert torch.equal(model.backbone.embedding.weight, teacher.model.embed_tokens.weight)
    assert_retrieval_layout(model, 3, 4)


def test_saved_hybrid_does_not_need_original_ranking(tmp_path):
    path = "configs/Llama/1B/hybrid/pipeline.yaml"
    args = run._help_parser().parse_args(["--config", path])
    stage = prepare_stages(load_config(path), args)[0]
    stage.DistillConfig.ranking = str(tmp_path / "unavailable.json")
    resumed, = prepare_stages(stage, args)
    assert resumed.ComponentsConfig == stage.ComponentsConfig


def test_transfer_preserves_environment_token(monkeypatch):
    from tools.hybrid_weights_transfer import apply_config_env_vars

    monkeypatch.setenv("HF_TOKEN", "test-token")
    apply_config_env_vars(Config(ManagementConfig=Config(env_vars=Config(HF_TOKEN=""))))
    assert os.environ["HF_TOKEN"] == "test-token"


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA BF16"))])
def test_packed_hybrid_document_isolation(device, tmp_path, offline_env):
    from dataloaders import PackingDataLoader

    class Documents:
        tokenizer = SimpleNamespace(bos_token_id=101, pad_token_id=0, eos_token_id=0)

        def __iter__(self):
            for length, token in ((65, 2), (90, 3), (38, 4), (110, 5)):
                yield torch.full((length,), token)

    packs = list(PackingDataLoader(Documents(), max_seq_len=136, append_eos=True, strip_padding=False))
    ids, positions = [torch.stack([b[key] for b in packs]).to(device)
                      for key in ("input_ids", "position_ids")]
    assert torch.equal(ids == 101, positions == 0)
    assert ids[:, 1].tolist() == [2, 4]
    later = torch.arange(136, device=device)[None] >= torch.tensor([[67], [40]], device=device)
    assert (positions[later] == 0).sum() == 2
    cfg = resolve_heads(load_config(local_pipeline("Llama/1B/hybrid", tmp_path)[1]))
    model = build_local_model(cfg.ComponentsConfig, device=device, dtype=torch.float32,
                              attn_implementation="sdpa")
    changed = ids.masked_fill(~later & (positions != 0), 7)
    for training in (True, False):
        model.train(training)
        x = model.backbone.embedding(ids).detach().requires_grad_()
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(inputs_embeds=x, position_ids=positions).logits
            with torch.no_grad():
                other = model(input_ids=changed, position_ids=positions).logits
        assert torch.isfinite(logits).all()
        assert not torch.equal(logits[~later], other[~later])
        assert torch.equal(logits[later], other[later])
        grad, = torch.autograd.grad(logits[later].float().square().mean(), x)
        assert torch.isfinite(grad).all() and grad[later].count_nonzero()
        assert not grad[~later].count_nonzero()


@pytest.mark.parametrize("recipe", ["Llama/1B/hybrid", "Qwen2/1.5B/hybrid"])
def test_retrieval_mixer_outputs_match_projected_branches(recipe, tmp_path, offline):
    from contextlib import ExitStack

    args = local_pipeline(recipe, tmp_path)
    cfg = resolve_heads(load_config(args[1]))
    model = build_local_model(cfg.ComponentsConfig, device="cpu", dtype=torch.float32,
                              attn_implementation="eager").eval()
    projected = []
    with ExitStack() as stack, torch.no_grad():
        for layer in model.backbone.layers:
            stack.enter_context(layer.out_proj.register_forward_hook(
                lambda module, args, out: projected.append(out)))
        outputs = model(input_ids=torch.arange(6)[None], return_mixer_hidden_states=True)
    assert len(outputs.all_mixer_outputs) == len(projected) == 3
    for actual, expected in zip(outputs.all_mixer_outputs, projected, strict=True):
        torch.testing.assert_close(actual, expected)
