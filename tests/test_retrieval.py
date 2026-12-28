import pytest
import torch
from torch import nn
from transformers import AutoModelForCausalLM, LlamaConfig, Qwen2Config

from components.blocks.DoubleMixerBlock import DoubleMixerBlock
from evals.retrieval import GROUPS, benchmark_coverage, cache_bytes, rank_heads
from utils.config import load_config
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
    first = Evaluator(cfg, loader, student, None)
    first.set_step(1)
    assert first.eval()["kv_accuracy"] == 0.75
    assert student.model.training
    first.save()
    cfg.LoadConfig = Config(scheduler=Config(path=str(tmp_path)))
    resumed = Evaluator(cfg, loader, student, None)
    resumed.set_step(2)
    assert resumed.eval()["kv_accuracy"] == 0.5
    assert resumed.bests[0]["eval_score"] == 0.75
