"""KV head ablation and the two retrieval-aware benchmark group means."""
import argparse
import json
from itertools import islice
from pathlib import Path


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--rank", type=Path, help="Write teacher head ranking to JSON")
    parser.add_argument("--checkpoint")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--length", type=int, help="Report analytical memory only")
    parser.add_argument("--student-scores", type=Path)
    parser.add_argument("--teacher-scores", type=Path)
    return parser


if __name__ == "__main__":
    if not __package__:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils.cli import prepare_cli

    prepare_cli(build_arg_parser)


import torch

from dataloaders import setup_dataloader
from utils.build_model import build_n_load_model
from utils.tokenizer import get_tokenizer
from utils.retrieval import resolve_heads
from utils.config import load_config
from utils.distributed import get_device
from evals.eval_api import EvalAPI


GROUPS = {
    "knowledge": ("arc_challenge", "arc_easy", "piqa", "winogrande", "hellaswag", "openbookqa"),
    "retrieval": ("lambada_openai", "mmlu", "gsm8k", "swde", "kv"),
}


def benchmark_coverage(student, teacher):
    return {name: 100 * sum(student[t] for t in tasks) / sum(teacher[t] for t in tasks)
            for name, tasks in GROUPS.items()}


def examples(tokenizer, samples, seed):
    data = load_config("configs/data/kv_retrieval.yaml", resolve=False).TrainDataConfig
    data.Tokenize.tokenizer = tokenizer
    data.KVRetrieval.seed = seed
    data.Tokenize.collate_type = "kv_retrieval"
    loader = setup_dataloader(data)
    try:
        yield from islice(loader, samples)
    finally:
        loader.close()


@torch.inference_mode()
def kv_retrieval_accuracy(model, data):
    module = model if isinstance(model, torch.nn.Module) else model.model
    device = next(module.parameters()).device
    correct = 0
    for ids, start in data:
        ids = ids.to(device)
        logits = model(input_ids=ids[None, :-1], use_cache=False).logits
        correct += int(torch.equal(logits[0, start-1:].argmax(-1), ids[start:]))
    totals = torch.tensor([correct, len(data)], device=device)
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(totals)
    hits, count = totals.tolist()
    return hits / count


class evaluator(EvalAPI):
    """Evaluate the same KV prompts during training and standalone scoring."""

    def __init__(self, cfg, samples=1000, seed=42, name="retrieval", **kwargs):
        super().__init__(name=name, **kwargs)
        if samples < 1:
            raise ValueError("Retrieval evaluation requires at least one sample")
        tokenizer = get_tokenizer(cfg.TeacherConfig.dir)
        self.data = list(examples(tokenizer, samples, seed))

    def is_better(self, current_best, new):
        return new["eval_score"] > current_best["eval_score"]

    def _evaluate(self, wrapper_model, **kwargs):
        # Training wrappers own autocast and distributed forward calls.
        forward = wrapper_model if callable(wrapper_model) else wrapper_model.model
        score = kv_retrieval_accuracy(forward, self.data)
        return {"eval_score": score, "kv_accuracy": score}


def rank_heads(teacher, data):
    baseline = kv_retrieval_accuracy(teacher, data)
    scores = []
    for i, layer in enumerate(teacher.model.layers):
        attn = layer.self_attn
        for h in range(teacher.config.num_attention_heads):
            def mask(module, args):
                x = args[0].clone()
                x[..., h * attn.head_dim:(h + 1) * attn.head_dim] = 0
                return (x,)

            handle = attn.o_proj.register_forward_pre_hook(mask)
            try:
                scores.append((baseline - kv_retrieval_accuracy(teacher, data), i, h))
            finally:
                handle.remove()
    return sorted(scores, key=lambda row: -row[0])


def cache_bytes(cfg, length):
    """BF16 state and KV only, as in Appendix A.4. Excludes convolution buffers."""
    state = kv = 0
    for layer in cfg.ComponentsConfig.MixerModel.Blocks:
        ssm = layer.ssm_layer.input
        heads = layer.attn_layer.input.num_attention_heads
        state += (ssm.n_v_heads - heads) * ssm.headdim * ssm.d_state * 2
        kv += layer.attn_layer.input.num_key_value_heads * ssm.headdim * 4 * length
    return {"state_bytes": state, "kv_bytes": kv, "total_bytes": state + kv}


def main():
    args = build_arg_parser().parse_args()
    cfg = resolve_heads(load_config(args.config))
    if args.length is not None:
        print(json.dumps(cache_bytes(cfg, args.length)))
        return
    source = cfg.TeacherConfig.dir
    evaluation = evaluator(cfg, samples=args.samples, seed=args.seed)
    device = get_device()
    teacher = build_n_load_model(source, device=device)
    if args.rank:
        scores = rank_heads(teacher.model.eval(), evaluation.data)
        args.rank.write_text(json.dumps([[i, h] for _, i, h in scores]))
        args.rank.with_suffix(".drops.json").write_text(json.dumps(scores))
    results = {"teacher": evaluation(teacher)["kv_accuracy"]}
    del teacher
    if args.checkpoint:
        student = build_n_load_model(args.checkpoint, device=device)
        results["student"] = evaluation(student)["kv_accuracy"]
        if args.teacher_scores and args.student_scores:
            scores = json.loads(args.student_scores.read_text())
            reference = json.loads(args.teacher_scores.read_text())
            results["coverage"] = benchmark_coverage(
                dict(scores, kv=results["student"]), dict(reference, kv=results["teacher"])
            )
    print(json.dumps(results))


if __name__ == "__main__":
    main()
