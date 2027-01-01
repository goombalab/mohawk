"""Validation, benchmark execution and metric aggregation."""
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoTokenizer

from dataloaders import setup_dataloader
from utils.config import Config


@pytest.mark.usefixtures("offline")
def test_retry_reexecutes_request_and_propagates_exhaustion():
    from requests.exceptions import HTTPError
    from unittest.mock import Mock
    from utils.utils import retry_http

    request = Mock(side_effect=[HTTPError(), 42, HTTPError(), HTTPError()])
    assert retry_http(request, retries=2, delay=0) == 42
    with pytest.raises(HTTPError):
        retry_http(request, retries=2, delay=0)
    assert request.call_count == 4


@pytest.mark.usefixtures("offline")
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


@pytest.mark.usefixtures("offline")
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


@pytest.mark.usefixtures("offline")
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


@pytest.mark.usefixtures("offline")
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


@pytest.mark.usefixtures("offline")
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


@pytest.mark.usefixtures("offline")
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


@pytest.mark.usefixtures("offline")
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


@pytest.mark.usefixtures("offline")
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


@pytest.mark.usefixtures("offline")
def test_benchmark_preserves_bos_after_left_truncation(chat_tokenizer):
    from transformers import LlamaConfig, LlamaForCausalLM
    from evals.benchmark import HFLM

    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(chat_tokenizer), hidden_size=16,
                                          num_hidden_layers=1, num_attention_heads=2, intermediate_size=32))
    lm = HFLM(model, tokenizer=chat_tokenizer, backend="causal", device="cpu",
              max_length=4, add_bos_token=True)
    ids, mask = lm.tok_batch_encode(["bos one", "one two three one two"], left_truncate_len=4)
    assert [row[m.bool()].tolist() for row, m in zip(ids, mask, strict=True)] == [[1, 9], [1, 11, 9, 10]]
    ids, mask = lm.tok_batch_encode(["one two"], left_truncate_len=1)
    assert ids.tolist() == [[1]] and mask.all()

    seen = []
    def capture(module, args, kwargs):
        seen.extend((args[0] if args else kwargs["input_ids"]).tolist())

    with model.register_forward_pre_hook(capture, with_kwargs=True):
        lm._loglikelihood_tokens([(None, [1, 9, 10, 11, 9], [10, 11])], disable_tqdm=True)
    assert seen == [[1, 11, 9, 10]]


@pytest.mark.usefixtures("offline")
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


def test_final_empty_update_only_runs_pending_end_evaluations():
    from evals.evaluator import Evaluator

    evaluator = Evaluator(Config(EvalConfig=[]), None, None)
    evaluator.set_step(3)
    pending = Config(eval_at_start=False, eval_at_end=True, frequency=5)
    periodic = Config(eval_at_start=False, eval_at_end=True, frequency=3)
    assert evaluator.is_my_turn(pending, last=True, end_only=True)
    assert not evaluator.is_my_turn(periodic, last=True, end_only=True)


def test_ppl_uses_shared_checkpoint_tokenizer(tmp_path, monkeypatch):
    from evals.eval_ppl import _build_json_text_data_config

    (tmp_path / "config.json").write_text('{"TrainConfig": {"tokenizer": "test-source"}}')
    text = tmp_path / "data"
    text.mkdir()
    (text / "one.json").write_text('[{"text":"one"}]')
    seen = []

    def tokenizer(path, **kwargs):
        seen.append(str(path))
        if str(path) != "test-source":
            raise OSError("Checkpoint contains no local tokenizer")
        return Config(pad_token_id=0, eos_token_id=2, special_tokens_map={"pad_token": "pad"})

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tokenizer)
    cfg = _build_json_text_data_config(str(text), str(tmp_path), 8, 1, True)
    loader = setup_dataloader(cfg)
    assert loader.tokenizer.eos_token_id == 2
    assert seen == [str(tmp_path), "test-source"]
