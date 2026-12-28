import gc
import argparse
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Run a tiny perplexity smoke through the real eval_ppl evaluator."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="sshleifer/tiny-gpt2",
        help="Hugging Face causal LM model ID or local Mohawk checkpoint directory.",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "hf", "mohawk"],
        default="auto",
        help="Model backend. auto uses Mohawk for local checkpoints with ComponentsConfig, otherwise Hugging Face.",
    )
    parser.add_argument(
        "--text",
        type=str,
        default="hello world from mohawk",
        help="Text used to build a temporary JSON dataset.",
    )
    parser.add_argument("--n_batches", type=int, default=1, help="Number of batches to evaluate.")
    parser.add_argument("--max_seq_len", type=int, default=16, help="Padded/truncated sequence length.")
    parser.add_argument("--batch_size", type=int, default=1, help="TorchDataLoader batch size.")
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        help="Only use locally cached Hugging Face model/tokenizer files.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run on. Defaults to cuda when available, otherwise cpu.",
    )
    parser.add_argument(
        "--model-registration-module",
        action="append",
        default=[],
        metavar="MODULE",
        help="Import MODULE before model loading so it can register a custom Transformers model type. Repeat as needed.",
    )
    return parser


if any(arg in {"-h", "--help"} for arg in sys.argv[1:]):
    build_arg_parser().print_help()
    raise SystemExit(0)


import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM

from dataloaders import setup_dataloader
from distill.distill_steps.knowledge_distillation import assistant_targets, append_boundary_target
from components.cores.attention import teacher_options
from evals.eval_api import EvalAPI
from utils.distributed import barrier, get_device, world_size
from utils.logging import logger
from utils.config import Config
from utils.build_model import import_model_registration_modules, load_checkpoint_config, resolve_mohawk_checkpoint

class evaluator(EvalAPI):
    def __init__(self, cfg, DataConfig, n_batches, eval_type = "all_tokens", *args, **kwargs):
        super().__init__(*args, **kwargs, name="Perplexity")

        self.cfg = cfg
        self.n_batches = n_batches
        self.eval_type = eval_type
        self.dataloader = setup_dataloader(data_cfg=DataConfig, split="val")
        self.eos_token_id = self.dataloader.tokenizer.eos_token_id
        self.pad_token_id = self.dataloader.tokenizer.pad_token_id

    def is_better(self, current_best, new):
        return new["eval_score"] < current_best["eval_score"]

    @torch.no_grad()
    def __call__(self, wrapper_model, *args, **kwargs):
        # Clear cache
        torch.cuda.empty_cache()
        gc.collect()

        # Prepare model
        train_state = wrapper_model.model.training
        wrapper_model.model.eval()

        total_correct = 0
        total_loss = 0
        num_tokens_seen = 0
        device = get_device()

        logger.info(f"[EVAL] Evaluating perplexity for {self.n_batches} batches")
        logger.info(f"[EVAL] Using:\n {self.dataloader}")
        for idx, batch in enumerate(self.dataloader):
            if idx >= self.n_batches:
                break
            batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            input_ids = batch["input_ids"]
            position_ids = batch["position_ids"] if "position_ids" in batch else None

            # Forward pass with model
            model_outputs = wrapper_model(input_ids=input_ids, position_ids=position_ids)

            labels = input_ids[:, 1:]
            if "assistant_masks" in batch:
                valid = assistant_targets(batch)
                if "next_assistant_token" in batch:
                    labels = append_boundary_target(labels, batch["next_assistant_token"], batch)
            elif "attention_mask" in batch:
                valid = batch["attention_mask"][:, 1:].bool()
            else:
                valid = labels.ne(self.pad_token_id)
            if position_ids is not None and "assistant_masks" not in batch:
                valid = valid & (position_ids[:, 1:] != 0)
            if self.eval_type == "last_token":
                indices = torch.arange(labels.size(1), device=device)
                if "assistant_masks" in batch:
                    last = torch.where(valid, indices, -1).amax(dim=1)
                else:
                    last = (labels == self.eos_token_id).int().argmax(dim=1) - 1
                valid = valid & (indices == last[:, None])
            elif self.eval_type != "all_tokens":
                raise ValueError(f"Unknown eval_type: {self.eval_type}")

            logits = model_outputs.logits[:, :labels.size(1)][valid]
            labels = labels[valid]
            total_loss += torch.nn.functional.cross_entropy(logits.float(), labels, reduction="sum").item()
            total_correct += (logits.argmax(-1) == labels).sum().item()
            num_tokens_seen += labels.numel()
            del model_outputs, logits

        barrier()
        # Convert to tensors
        total_loss = torch.tensor(total_loss).to(device)
        total_correct = torch.tensor(total_correct).to(device)
        num_tokens_seen = torch.tensor(num_tokens_seen).to(device)

        # Reduce
        if world_size > 1:
            dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_correct, op=dist.ReduceOp.SUM)
            dist.all_reduce(num_tokens_seen, op=dist.ReduceOp.SUM)

        wrapper_model.model.train(train_state)
        if not num_tokens_seen.item():
            raise ValueError("No eligible next-token targets in evaluation data")

        # Average
        total_loss = total_loss / num_tokens_seen
        total_correct = total_correct / num_tokens_seen
        avg_accuracy = total_correct.item()
        avg_perplexity = torch.exp(total_loss).item()


        # Clear cache
        torch.cuda.empty_cache()
        gc.collect()

        # Return
        return {
            "eval_score": avg_perplexity,
            "perplexity": avg_perplexity,
            "accuracy": avg_accuracy,
        }


class HfEvalWrapper:
    def __init__(self, model):
        self.model = model

    def __call__(self, input_ids, position_ids=None, **kwargs):
        return self.model(input_ids=input_ids, use_cache=False, **teacher_options(self.model, position_ids))


def _first_parameter_dtype(model):
    try:
        return str(next(model.parameters()).dtype)
    except StopIteration:
        return "unknown"


def _build_json_text_data_config(data_dir, tokenizer, max_seq_len, batch_size, local_files_only):
    return Config.from_dict(
        {
            "loaders": ["JSONIterableDataset", "Tokenize", "PaddingDataLoader", "TorchDataLoader"],
            "JSONIterableDataset": {"data_dir": data_dir},
            "Tokenize": {
                "tokenizer": tokenizer,
                "collate_type": "text",
                "local_files_only": local_files_only,
            },
            "PaddingDataLoader": {"max_seq_len": max_seq_len},
            "TorchDataLoader": {"batch_size": batch_size, "num_workers": 0},
        }
    )


def _is_mohawk_checkpoint(model_dir):
    config_path = Path(model_dir) / "config.json"
    if not config_path.exists():
        return False
    try:
        cfg = load_checkpoint_config(model_dir)
    except Exception:
        return False
    return hasattr(cfg, "ComponentsConfig")


def _select_backend(args):
    if args.backend == "mohawk":
        return "mohawk"
    if args.backend == "hf":
        return "hf"
    return "mohawk" if _is_mohawk_checkpoint(args.model) else "hf"


def run_hf_ppl_smoke(args):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=args.local_files_only,
        torch_dtype=torch.float32,
    ).to(device)
    wrapper = HfEvalWrapper(model)

    with tempfile.TemporaryDirectory() as tmp:
        data_path = f"{tmp}/data.json"
        with open(data_path, "w", encoding="utf-8") as handle:
            json.dump([{"text": args.text}], handle)
        data_cfg = _build_json_text_data_config(
            data_dir=tmp,
            tokenizer=args.model,
            max_seq_len=args.max_seq_len,
            batch_size=args.batch_size,
            local_files_only=args.local_files_only,
        )
        ppl_evaluator = evaluator(
            cfg=SimpleNamespace(),
            DataConfig=data_cfg,
            n_batches=args.n_batches,
        )
        result = ppl_evaluator(wrapper)

    result["model_dtype"] = _first_parameter_dtype(model)
    print(json.dumps(result, sort_keys=True))
    return result


def run_mohawk_ppl_smoke(args):
    from utils.init_model import lazy_init

    checkpoint_dir = Path(args.model)
    cfg = load_checkpoint_config(checkpoint_dir)
    wrapper = lazy_init(
        cfg=cfg,
        details_cfg=cfg.TrainConfig,
        load_cfg=Config.from_dict({"model": [{"path": str(checkpoint_dir)}]}),
        mode="inference",
        components_cfg=cfg.ComponentsConfig,
    )

    with tempfile.TemporaryDirectory() as tmp:
        data_path = f"{tmp}/data.json"
        with open(data_path, "w", encoding="utf-8") as handle:
            json.dump([{"text": args.text}], handle)
        data_cfg = _build_json_text_data_config(
            data_dir=tmp,
            tokenizer=args.model,
            max_seq_len=args.max_seq_len,
            batch_size=args.batch_size,
            local_files_only=args.local_files_only,
        )
        ppl_evaluator = evaluator(
            cfg=cfg,
            DataConfig=data_cfg,
            n_batches=args.n_batches,
        )
        result = ppl_evaluator(wrapper)

    result["model_dtype"] = _first_parameter_dtype(wrapper.model)
    print(json.dumps(result, sort_keys=True))
    return result


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    import_model_registration_modules(args.model_registration_module)
    args.model = resolve_mohawk_checkpoint(args.model, local_files_only=args.local_files_only)
    if _select_backend(args) == "mohawk":
        run_mohawk_ppl_smoke(args)
    else:
        run_hf_ppl_smoke(args)
