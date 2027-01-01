import warnings
warnings.simplefilter("ignore", FutureWarning)

import argparse
from contextlib import contextmanager, ExitStack
from functools import partial
import os
from pathlib import Path


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Run lm-eval-harness benchmarks for a saved Mohawk or Hugging Face causal LM."
    )
    parser.add_argument("--dir", type=str, required=True, help="Directory of the saved model or Hugging Face model ID")
    parser.add_argument("--tasks", type=str, required=True, help="Comma-separated lm-eval task list")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--num_fewshot", type=int, default=None, help="Number of few-shot examples")
    parser.add_argument("--limit", type=float, default=None, help="Optional lm-eval sample limit for smoke runs")
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        help="Only use locally cached Hugging Face model/tokenizer files and request offline lm-eval task data",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "hf", "mohawk"],
        default="auto",
        help="Benchmark backend. auto uses the Hugging Face backend when --dir is a loadable HF model.",
    )
    parser.add_argument("--device", type=str, default=None, help="Evaluation device. Defaults to cuda when available, else cpu.")
    parser.add_argument(
        "--model-registration-module",
        action="append",
        default=[],
        metavar="MODULE",
        help="Import MODULE before model loading so it can register a custom Transformers model type. Repeat as needed.",
    )
    parser.add_argument("--scores", type=Path, help="Save task scores as JSON")
    return parser


if __name__ == "__main__":
    if not __package__:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils.cli import prepare_cli

    prepare_cli(build_arg_parser)


import pandas as pd
import torch
from lm_eval.models.huggingface import HFLM as HarnessLM

# distributed
import torch.distributed as torch_dist
import utils.distributed as distributed_utils
from utils.distributed import global_rank, world_size


# Hugging Face
from evals.eval_api import EvalAPI

# lm_eval
from lm_eval import simple_evaluate

# Other
from utils.logging import logger, wandb
from utils.config import Config
from utils.build_model import build_n_load_model, import_model_registration_modules
from utils.tokenizer import get_tokenizer
from utils.checkpoints import model_backend, resolve_mohawk_checkpoint
from utils.init_model import load_inference_wrapper
from utils.utils import retry_http


def aggregate_results(evaluation: dict, tasks: list):
    """
    Aggregates results from multiple runs.

    We follow:
    - https://huggingface.co/docs/leaderboards/open_llm_leaderboard/about#task-evaluations-and-parameters
    """
    if "results" not in evaluation:
        return {}
    agg_results = {}
    priority = ["acc_norm,none", "acc,none", "contains,none", "exact_match,flexible-extract", 
                "exact_match,strict-match", "inst_level_strict_acc,none", "word_perplexity,none"]
    directions = set()
    for task, metrics in evaluation["results"].items():
        if task not in tasks:
            continue
        names = ["acc,none"] if task == "arc_easy" else priority
        primary = next((name for name in names if name in metrics), None)
        if primary is None:
            candidates = [name for name in metrics if name != "alias" and "_stderr" not in name]
            if len(candidates) != 1:
                raise ValueError(f"Ambiguous benchmark metrics for {task}: {candidates}")
            primary = candidates[0]
        metric = primary.split(",")[0]
        metadata = evaluation.get("higher_is_better", {}).get(task, {})
        higher = metadata.get(metric, metadata.get(primary))
        if higher is None:
            higher = not metric.endswith(("perplexity", "loss", "bits_per_byte"))
        directions.add(higher)
        agg_results[task] = metrics[primary]

    if len(directions) != 1:
        raise ValueError("Select benchmark tasks with a common score direction")
    results = pd.DataFrame({"Result": agg_results}).sort_index()
    results.loc["AVG"] = results.mean(numeric_only=True)
    results.attrs["higher_is_better"] = directions.pop()
    return results

def samples_to_file(evaluation: dict):
    if "samples" not in evaluation:
        return
    
    for task, samples in evaluation["samples"].items():
        with open(f"{wandb.run.dir}/{task}.txt", "w") as f:
            for sample in samples:
                f.write(f"{sample}\n\n")
    
    logger.info(f"Samples saved to {wandb.run.dir}")


def _tasks_from_arg(tasks: str) -> list:
    parsed_tasks = [task.strip() for task in tasks.split(",") if task.strip()]
    if not parsed_tasks:
        raise ValueError("At least one lm-eval task must be provided.")
    return parsed_tasks


@contextmanager
def _local_hf_cache_mode(enabled):
    if not enabled:
        yield
        return

    import datasets
    import huggingface_hub.constants as hub
    import huggingface_hub.utils._http as http
    import transformers.utils.hub as transformers_hub
    from utils.config import apply_env_overrides, restore_env_overrides

    with ExitStack() as stack:
        keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
        stack.callback(http.reset_sessions)
        stack.callback(restore_env_overrides, apply_env_overrides(dict.fromkeys(keys, "1")))
        for module, key in ((hub, "HF_HUB_OFFLINE"), (datasets.config, "HF_DATASETS_OFFLINE"),
                            (datasets.config, "HF_HUB_OFFLINE"), (transformers_hub, "_is_offline_mode"),
                            (datasets.config, "HF_DATASETS_CACHE")):
            if hasattr(module, key):
                original = getattr(module, key)
                stack.callback(setattr, module, key, original)
                setattr(module, key, os.environ.get(key, original) if key.endswith("CACHE") else True)
        http.reset_sessions()
        yield


class HFLM(HarnessLM):
    """Keep BOS when the harness left-truncates prompts to the context window."""

    def _loglikelihood_tokens(self, requests, **kwargs):
        bos = self.tokenizer.bos_token_id
        if self.add_bos_token and bos is not None:
            # The last answer token is a target only. Reserve one input slot
            # for BOS without changing any of the scored answer tokens.
            prompts = []
            for key, context, answer in requests:
                room = self.max_length - len(answer)
                if len(context) > room + 1 or context[:1] != [bos]:
                    context = [bos, *(context[-room:] if room > 0 else [])]
                prompts.append((key, context, answer))
            requests = prompts
        return super()._loglikelihood_tokens(requests, **kwargs)

    def tok_batch_encode(self, strings, padding_side="left", left_truncate_len=None, truncation=False):
        ids, mask = super().tok_batch_encode(strings, padding_side, left_truncate_len, truncation)
        bos = self.tokenizer.bos_token_id
        if self.add_bos_token and bos is not None:
            rows = [row[valid.bool()] for row, valid in zip(ids, mask, strict=True)]
            if any(not len(row) or row[0] != bos for row in rows):
                rows = [row if len(row) and row[0] == bos else torch.nn.functional.pad(row, (1, 0), value=bos)
                        for row in rows]
                if left_truncate_len:
                    rows = [torch.cat((row[:1], row[1:][-(left_truncate_len - 1):])) if left_truncate_len > 1
                            else row[:1] for row in rows]
                pad = partial(torch.nn.utils.rnn.pad_sequence, batch_first=True, padding_side=padding_side)
                ids = pad(rows, padding_value=self.tokenizer.pad_token_id)
                mask = pad([torch.ones_like(row) for row in rows])
        return ids, mask


class DistributedHFLM(HFLM):
    """lm-eval pads requests across ranks. Keep the number of FSDP calls equal."""

    def __init__(self, wrapper, **kwargs):
        super().__init__(pretrained=wrapper, logits_cache=False, **kwargs)
        self._rank, self._world_size = global_rank, world_size
        from accelerate import Accelerator

        # lm-eval uses Accelerate for request counts and synchronization only.
        # Mohawk owns model placement, sharding and precision.
        self.accelerator = Accelerator(cpu=wrapper.device.type == "cpu")

    @property
    def model(self):
        return self._model

    def generate_until(self, requests, **kwargs):
        # Grouping by generation options can otherwise make batch counts differ.
        size = self.batch_size_per_gpu
        self.batch_size_per_gpu = 1
        try:
            return super().generate_until(requests, **kwargs)
        finally:
            self.batch_size_per_gpu = size

    def _model_generate(self, context, max_length, stop, **kwargs):
        return super()._model_generate(context, max_length, stop, synced_gpus=True, **kwargs)


class evaluator(EvalAPI):
    def __init__(
        self,
        tasks : list,
        cfg : Config = None,
        tokenizer : object = None,
        enable_tqdm : bool = False,
        distributed : bool = True,
        batch_size : int = 64,
        max_length : int = 2048,
        num_fewshot : int = None,
        log_samples : bool = False,
        limit : int = None,
        device : str = None,
        local_files_only : bool = False,
        *args : list,
        **kwargs : dict,
    ):
        name = "eval_lm" if num_fewshot is None else f"eval_lm_{num_fewshot}shot"
        super().__init__(*args, **kwargs, name=kwargs.pop("name", name))
        self.cfg = cfg
        self.tasks = tasks
        self.higher_is_better = set(tasks) != {"wikitext"}  # Refined by lm-eval metadata.
        self.enable_tqdm = enable_tqdm
        self.distributed = distributed
        self.batch_size = batch_size
        self.max_length = max_length
        self.num_fewshot = num_fewshot
        self.log_samples = log_samples
        self.limit = limit
        self.device = str(distributed_utils.get_device(device))
        self.local_files_only = local_files_only
        self.tokenizer = tokenizer if tokenizer is not None else get_tokenizer(
            cfg.TeacherConfig.dir, local_files_only=local_files_only
        )

    def is_better(self, current_best, new):
        previous, candidate = current_best["eval_score"], new["eval_score"]
        return candidate > previous if self.higher_is_better else candidate < previous

    def _evaluate(self, wrapper_model, *args, **kwargs):
        adapter = DistributedHFLM if self.distributed and world_size > 1 else HFLM
        wrapped = adapter(wrapper_model, tokenizer=self.tokenizer, backend="causal",
                          max_length=self.max_length, batch_size=self.batch_size, add_bos_token=True)
        results = _benchmark(wrapped, self.tasks, self.log_samples, self.limit,
                             self.num_fewshot, self.device, self.local_files_only)
        self.higher_is_better = results.attrs["higher_is_better"]
        return {"eval_score": results.loc["AVG"].mean(), "task_results": results}


def _benchmark(
    wrapped_model,
    tasks,
    log_samples,
    limit,
    num_fewshot=None,
    device=None,
    local_files_only=False,
    verbosity="ERROR",
    **kwargs,
):
    device = str(distributed_utils.get_device(device))

    with _local_hf_cache_mode(local_files_only):
        evaluate = partial(simple_evaluate,
            model=wrapped_model,
            model_args=None,
            tasks=tasks,
            batch_size=wrapped_model.batch_size,
            log_samples=log_samples,
            device=device,
            limit=limit,
            gen_kwargs="",
            verbosity=verbosity,
            num_fewshot=num_fewshot,
            cache_requests=False,
            delete_requests_cache=False,
        )
        evaluation = evaluate() if local_files_only else retry_http(evaluate, delay=20)
    if wrapped_model.world_size > 1:
        try:
            results = aggregate_results(evaluation, tasks) if global_rank == 0 else None
        except ValueError as error:
            results = error
        tmp = [results if global_rank == 0 else None]
        torch_dist.broadcast_object_list(tmp, src=0)
        results = tmp[0]
        if isinstance(results, ValueError):
            raise results
    else:
        results = aggregate_results(evaluation, tasks)

    if global_rank == 0 and evaluation is not None:
        samples_to_file(evaluation)

    if wrapped_model.world_size > 1:
        torch_dist.barrier()
    return results

def run_benchmark(args, backend):
    device = str(distributed_utils.get_device(args.device))
    tokenizer = get_tokenizer(args.dir, local_files_only=args.local_files_only)
    options = dict(tokenizer=tokenizer, backend="causal", batch_size=args.batch_size, add_bos_token=True)
    if backend == "hf":
        model = build_n_load_model(args.dir, device=device, local_files_only=args.local_files_only,
                                   attn_implementation=None).model.eval()
        wrapped = HFLM(model, device=device, **options)
    else:
        wrapper = load_inference_wrapper(args.dir, device)
        adapter = DistributedHFLM if world_size > 1 else HFLM
        wrapped = adapter(wrapper, max_length=2048, **options)

    results = _benchmark(wrapped, _tasks_from_arg(args.tasks), False, args.limit,
                         args.num_fewshot, device, args.local_files_only)
    if global_rank == 0:
        if args.scores:
            results["Result"].to_json(args.scores)
        print(results)
    return results


def main(args):
    distributed_backend = "nccl"
    if getattr(args, "device", None) == "cpu" and not torch.cuda.is_available():
        os.environ.setdefault("MOHAWK_ALLOW_CPU_TRAINING", "1")
    with distributed_utils.init_distributed(backend=distributed_backend):
        run_benchmark(args, "mohawk")
    

if __name__ == "__main__":
    """
    Example:
    python benchmark.py --dir /path/to/model/checkpoint
    OR
    PYTHONPATH=/path/to/mohawk python ./evals/benchmark.py --dir /path/to/model/checkpoint
    """
    # Parse arguments
    args = build_arg_parser().parse_args()
    import_model_registration_modules(args.model_registration_module)

    args.dir = resolve_mohawk_checkpoint(args.dir, local_files_only=args.local_files_only)
    try:
        _tasks_from_arg(args.tasks)
        backend = model_backend(args.dir, args.backend)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if backend == "hf":
        run_benchmark(args, "hf")
        raise SystemExit(0)

    main(args)
