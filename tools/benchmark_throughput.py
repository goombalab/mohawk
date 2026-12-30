import argparse
from pathlib import Path


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Research CUDA-graph throughput benchmark for selected Llama/Mamba-family models."
    )
    parser.add_argument("--model", default="llamba", choices=["llama", "codestral", "falcon", "llamba", "hf"])
    parser.add_argument(
        "--hf-model-name",
        default="hf-internal-testing/tiny-random-LlamaForCausalLM",
        help="Public Hugging Face causal LM to load when --model hf is selected.",
    )
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        help="Load all Hugging Face config, model, and tokenizer files from the local cache only.",
    )
    parser.add_argument(
        "--llamba-config-only",
        action="store_true",
        help=(
            "Construct the Llamba-8B architecture from its config with random "
            "weights, without downloading checkpoint weights or a tokenizer."
        ),
    )
    parser.add_argument("--prompt-len", type=int, default=1)
    parser.add_argument("--max-gen-len", type=int, default=4096)
    parser.add_argument(
        "--batch-sizes",
        default="1,2,4,8,16,32,64,128,256,512,1024,2048,4096",
        help="Comma-separated batch sizes to try.",
    )
    return parser


if __name__ == "__main__":
    if not __package__:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils.cli import prepare_cli

    prepare_cli(build_arg_parser)


import torch

from components.generation import GenerationMixin, random_prompt, supports_cuda_graphs
from utils.build_model import build_n_load_model, build_local_model
from utils.tokenizer import get_tokenizer
from utils.checkpoints import load_checkpoint_config

from utils.distributed import get_device

device = get_device()


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "tools/benchmark_throughput.py requires CUDA because it benchmarks "
            "CUDA graph generation throughput."
        )


def load_model(
    name='llamba',
    hf_model_name=None,
    local_files_only=False,
    llamba_config_only=False,
):
    sources = {
        "llama": "meta-llama/Llama-3.1-8B-Instruct",
        "llamba": "cartesia-ai/Llamba-8B",
        "codestral": "mistralai/Mamba-Codestral-7B-v0.1",
        "falcon": "tiiuae/falcon-mamba-7b-instruct",
        "hf": hf_model_name,
    }
    source = sources[name]
    if not source:
        raise ValueError("--hf-model-name is required when --model hf is selected")
    if llamba_config_only:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(source, "config.json", local_files_only=local_files_only)
        config = load_checkpoint_config(Path(path).parent)
        model = build_local_model(config.ComponentsConfig, dtype=torch.bfloat16, device=device)
        tokenizer = None
    else:
        model = build_n_load_model(
            source, model_dtype=torch.bfloat16, device=device, local_files_only=local_files_only,
            attn_implementation="flash_attention_2" if name == "llama" else None,
        ).model
        tokenizer = get_tokenizer(source, local_files_only=local_files_only)
    model.requires_grad_(False).eval()

    # print parameters count
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters count: {num_params / 1e9:.2f}B")
    # print model size in GB:
    model_size = sum(p.element_size() * p.numel() for p in model.parameters()) / 1e9
    print(f"Model size: {model_size:.2f}GB")

    return model, tokenizer


def _generate(model, ids, steps, processors):
    """One prefill followed by exactly steps cached forwards, without EOS stopping."""
    options = dict(max_length=ids.size(1) + steps + 1, do_sample=False, logits_processor=processors)
    if isinstance(model, GenerationMixin):
        return model.generate(ids, cg=ids.is_cuda and supports_cuda_graphs(model), **options)
    # Recurrent Transformers own their state caches and cannot use attention KV caches.
    if not model._is_stateful:
        options["cache_implementation"] = "static"
    return model.generate(ids, use_cache=True, eos_token_id=None,
                          pad_token_id=0, attention_mask=torch.ones_like(ids), **options)


@torch.inference_mode()
def benchmark_generation_throughput(model, tokenizer, batch_size, max_gen_len, prompt_len=None):
    if batch_size < 1 or max_gen_len < 1 or (prompt_len is not None and prompt_len < 1):
        raise ValueError("Batch size and sequence lengths must be positive")
    if prompt_len is None:
        if tokenizer is None:
            raise ValueError("A tokenizer is required when prompt_len is not set")
        ids = tokenizer.encode("Hello, my dog is", return_tensors="pt").to(device).expand(batch_size, -1)
    else:
        ids = random_prompt(model, batch_size, prompt_len, device)

    # Warm up the same generation path and cache capacity as the timed run.
    _generate(model, ids, max_gen_len, [])
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    events = {}

    def mark(input_ids, scores):
        step = input_ids.size(1) - ids.size(1)
        if step == max_gen_len or step & (step - 1) == 0:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            events[step] = (event, torch.cuda.memory_allocated() / 1e9)
        return scores

    start.record()
    _generate(model, ids, max_gen_len, [mark])
    torch.cuda.synchronize()
    prefill, memory = events.pop(0)
    seconds = start.elapsed_time(prefill) / 1000
    print("Prefill batch; Prompt tokens; Time (s); Throughput (tokens/s); Allocated memory (GB)")
    print(f"{batch_size}; {ids.size(1)}; {seconds:.6f}; {ids.numel()/seconds:.2f}; {memory:.2f}")
    print("Batch size; Generated tokens; Throughput (tokens/s); Allocated memory (GB)")
    for step, (end, memory) in events.items():
        throughput = batch_size * step * 1000 / prefill.elapsed_time(end)
        print(f"{batch_size}; {step}; {throughput:.2f}; {memory:.2f}")
    return throughput


if __name__ == "__main__":

    parser = build_arg_parser()
    args = parser.parse_args()
    if args.llamba_config_only and args.model != "llamba":
        parser.error("--llamba-config-only requires --model llamba")
    require_cuda()
    model, tokenizer = load_model(
        args.model,
        hf_model_name=args.hf_model_name,
        local_files_only=args.local_files_only,
        llamba_config_only=args.llamba_config_only,
    )

    # Example parameters – adjust these as needed:
    prompt_len = args.prompt_len
    max_gen_len = args.max_gen_len

    print(f"Model: {args.hf_model_name if args.model == 'hf' else args.model}, Prompt length: {prompt_len}, Max Generation length: {max_gen_len}")
    for batch_size in [int(item) for item in args.batch_sizes.split(",") if item.strip()]:
        try:
            benchmark_generation_throughput(model, tokenizer, batch_size, max_gen_len, prompt_len)
        except torch.cuda.OutOfMemoryError:
            print(f"Batch size: {batch_size} | CUDA out of memory")
            break
