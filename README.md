# Knowledge Distillation for Hybrid Transformer-SSM Models

A PyTorch framework for knowledge distillation from large language models (LLMs) to hybrid architectures that combine Transformer attention mechanisms with State-Space Models (SSM), such as Mamba.

## What This Repository Contains

- Model building blocks for Llama, Qwen2, Falcon, and Phi-style hybrids.
- A composable YAML config system (`LOAD`-based inheritance).
- Distillation objectives: `matrix_orientation`, `hidden_state_alignment`, `knowledge_distillation`, `instruction_tuning`, and `dpo`.
- Distributed training wrappers (DDP/FSDP/centralized).
- Evaluation utilities for perplexity and lm-eval-harness tasks.

This is not a packaged library. You run scripts directly from the repo.

## Setup

### Requirements

- Python 3.10+
- PyTorch 2.1+
- NVIDIA GPUs with CUDA for full-scale training. Small offline runs support CPU.

### Install

```bash
git clone https://github.com/goombalab/mohawk.git
cd mohawk
python -m pip install -r requirements.txt
```

For optimized SSM kernels, install the optional CUDA dependencies after the core packages.
Use a CUDA-enabled PyTorch build and a compatible CUDA toolkit. Disabling build isolation
lets the kernel builds use the installed PyTorch version.

```bash
python -m pip install --no-build-isolation -r requirements-cuda.txt
```

CUDA training uses FLA's `chunk_simple_gla` for discrete Mamba-2 layers with one
query/key head per value head and even state and head widths. The CUDA requirements
include `fla-core`. Packed documents use the same boundaries as attention. Other
layouts, evaluation and installations without FLA retain the Mamba-SSM scan when available. CPU runs
and `use_ref_impl: true` use the reference implementation. No Mamba-SSM patch is required.

FlashAttention is optional. Install FA2 separately with

```bash
python -m pip install flash-attn --no-build-isolation
```

For the BF16 Llama RAD teacher on Hopper, install the upstream FA3 package
from a checkout of [FlashAttention](https://github.com/Dao-AILab/flash-attention).
Run this from the checkout root with a compatible CUDA toolkit and PyTorch build.

```bash
python -m pip install --no-build-isolation ./hopper
```

The recipe requests Transformers' `flash_attention_3`. If the Hopper extension
is unavailable, Mohawk tries FA2 and then SDPA. The student uses SDPA.

### Environment Variables

Set credentials in the environment before training or resuming a run. Saved configs, logs, and W&B metadata omit credential fields such as `HF_TOKEN` and `wandb.key`.

- `HF_TOKEN` for private/gated Hugging Face models
- `WANDB_API_KEY` for experiment tracking
- `CUDA_VISIBLE_DEVICES` to pin GPUs

Global runtime defaults live in `configs/management.yaml`.

## Distillation pipelines

Run from the repository root. Each pipeline initializes the student from the base teacher, trains each objective and writes a full student checkpoint at every phase boundary. The next objective reloads the previous weights strictly. The initial teacher supplies the embedding tying and rotary settings. Subsequent phases preserve those choices. Llamba and retrieval recipes use a learning-rate floor of `1e-8`. Stage 3 keeps its optimizer and scheduler across the Llamba teacher change. Each stage saves `config.json`, `model.safetensors`, `optimizer.pth`, `scheduler.pth` and `dataloader_state_dict.pth`. Keep separate output roots for separate experiments. Repeating a run replaces its checkpoints.

| Recipe under `configs/` | Matrix orientation tokens | Hidden-state alignment tokens | Knowledge distillation tokens |
|---|---:|---:|---:|
| `Phi/1.5B/pure/pipeline.yaml` | 80M | 160M | 2.76B |
| `Phi/1.5B/hybrid/pipeline.yaml` (paper) | 80M | 160M | 4.76B |
| `Llama/1B/pure/pipeline.yaml` | 300M | 2.7B | 5B |
| `Llama/3B/pure/pipeline.yaml` | 500M | 4B | 5.5B |
| `Llama/8B/pure/pipeline.yaml` | 500M | 5B | 6.5B |
| `Llama/1B/hybrid/pipeline.yaml` | skipped | 5B | 7B |
| `Qwen2/1.5B/hybrid/pipeline.yaml` | skipped | 5B | 7B |

```bash
torchrun --standalone --nproc-per-node=8 run.py \
  --config configs/Llama/1B/pure/pipeline.yaml --output runs/experiment-1
```

Use a Slurm allocation sized for the student, teacher, data and checkpoints. Multi-process runs default to FSDP. Set `wrapper_type: ddp` in `TrainConfig` or `TeacherConfig` for replication. CUDA enables BF16 autocast. Set `MOHAWK_ALLOW_CPU_TRAINING=1` for small CPU runs. The default microbatch is one sequence per rank. The global batch must be divisible by the microbatch times the number of ranks. Training rounds each budget down to whole optimizer steps. For an offline token stream, pass `--tokens /path/to/tokens.pt` with a contiguous int64 token tensor saved by PyTorch. The tensor is cycled and shared across stages in this mode. Teachers must be available locally or through Hugging Face, including access to the 70B teacher for Llamba.

All recipes use the same trainer. Each entry under `Stages` overrides the shared config sections for one phase. Use `--stage matrix_orientation`, `--stage hidden_state_alignment` or `--stage knowledge_distillation` with the same recipe and output root to run one objective. A later objective requires the preceding checkpoint. Comma-separated configs run in order.

### Muon

The Llama 1B retrieval recipe defaults to microbatches of 32 for alignment and 16 for distillation, with activation checkpointing off in both stages. Four GPUs use one and two accumulation steps respectively, for a global batch of 128. Pass `--micro-batch` to override both stages, for example `--micro-batch 16` on eight GPUs.

Alignment replicates the frozen teacher across GPUs while the student remains sharded. Distillation shards both models and projects 8,192 token positions at a time over the full vocabulary. Each student logit chunk is reused for its gradient, and projection weight gradients accumulate in FP32. The chunked path targets dense CUDA batches with tied student embeddings, a fused Llama teacher and unit temperature. Masked batches use the standard loss. Set `DistillConfig.logit_chunk_size` to zero to disable chunking.

The Llama 1B retrieval pipeline uses Muon for hidden matrices. Peak matrix learning rates are 0.001 for hidden-state alignment and 0.0001 for distillation. The AdamW groups use one tenth of those rates. These settings were evaluated in short training runs. Other recipes default to AdamW. To enable Muon in another pipeline or an individual stage, only the optimizer name is required.

```yaml
OptimizerConfig:
  optimizer: Muon
  muon:
    momentum: 0.95
    nesterov: true
    ns_steps: 5
    adjust_lr_fn: match_rms_adamw
```

Muon updates trainable 2D hidden weights. AdamW updates embeddings, the language modeling head, biases, normalization vectors and other non-matrix weights. Tied embeddings are updated once. Both groups inherit the stage learning rate and weight decay. Set `muon.lr` or `muon.weight_decay` to override either for hidden matrices. The scheduler applies the same multiplier to both rates.

Use a PyTorch build with `torch.optim.Muon`. With FSDP, momentum stays on the original shards. Each matrix is routed to one rank for orthogonalization. Mohawk batches matching shapes in pairs and overlaps communication with computation. This path uses PyTorch's internal Muon helpers and was tested with PyTorch 2.11. FSDP CPU offload with NCCL is unsupported. When switching optimizers, load model weights only. To resume an existing Muon run, restore optimizer and scheduler state as usual.

### Reproducing the RAD Llama 1B throughput benchmark

Use four GPUs, the CUDA dependencies, FlashAttention and access to the Llama teacher and datasets. From the repository root, create a short run with 20 retained heads. The shipped recipe uses 10. Both phases run for 100 optimizer updates with Muon, FP32 student master weights, BF16 mixed precision and a frozen BF16 teacher.

```bash
mkdir -p runs
export RAD_RUN=$(mktemp -d "$PWD/runs/rad-bench.XXXXXXXX")
python - <<'PY'
import os
from pathlib import Path
from utils.config import load_config

cfg = load_config("configs/Llama/1B/hybrid/pipeline.yaml", resolve=False)
cfg.DistillConfig.heads = 20
for stage in cfg.Stages:
    stage.TrainConfig.n_tokens = 100 * 128 * 2048
cfg.save(Path(os.environ["RAD_RUN"]) / "pipeline.yaml")
PY
torchrun --standalone --nproc-per-node=4 run.py \
  --config "$RAD_RUN/pipeline.yaml" --output "$RAD_RUN/checkpoints"
```

The recipe uses microbatches of 32 for alignment and 16 for distillation. Each update processes 262,144 tokens. To repeat only distillation, reuse the output directory and append `--stage knowledge_distillation` to the command. This reloads the alignment checkpoint and replaces the distillation checkpoint.

For comparable measurements, synchronize CUDA on every rank at each optimizer step boundary in `Evaluator.set_step`. Reset peak memory statistics after initialization at step 0. Measure elapsed wall time from the end of step 10 through step 100, including data loading, accumulation and the optimizer. Divide `90 * 128 * 2048` by the slowest rank's elapsed seconds and by four for tokens/s/GPU. Report the largest `torch.cuda.max_memory_allocated()` across ranks over all 100 steps in decimal GB. Exclude checkpoint I/O and profiler runs. Estimate the 7B-token distillation time by multiplying the mean step duration by 26,702.

Record the revision, GPU model, library versions, attention backend, dataset shards and alignment checkpoint alongside results. The data streams from FineWeb-Edu and FineMath. The local runs used four H100 80 GB GPUs, PyTorch 2.11.0+cu126, Triton 3.8.0, Transformers 4.55.4, FLA Core 0.6.2 and causal-conv1d 1.6.2.post1. Those earlier measurements used a separate FA3 override and cached Parquet shards. Hardware-specific GEMM tuning was a separate experiment. Expect differences in throughput and training trajectories.

### Data loading

`setup_dataloader(TrainDataConfig)` builds the YAML chain. Hugging Face Datasets reads Hub and local JSON sources and handles filtering, shuffling and sharding. Tokenization, packing and padding run lazily. Put `TorchDataLoader` last and set `num_workers` there. With multiple workers, TorchData tracks prefetched batches. Use `TorchDataLoader.prefetch_factor` to control prefetching. Legacy `AggregationDataLoader` entries still load buffered checkpoints and otherwise pass samples through.

`Tokenize.batch_size` controls tokenizer throughput. Set the training microbatch size on `TorchDataLoader`. When `PackingDataLoader` follows tokenization with `append_eos: true`, the loader passes whole documents to the packer and defers plain-text special tokens to it by default. The streaming presets share `configs/data/_packed.yaml`. `PackingDataLoader.append_eos` adds missing EOS tokens (always enabled when PAD equals EOS). `strip_padding` controls removal of distinct PAD IDs only when no attention mask is supplied. The packer prepends BOS when missing and resets positions for every document or conversation. At the block limit it keeps the prefix that fits and discards the tail, including any assistant targets in that tail. Only emitted tokens count toward the budget. Validation excludes the entire last document in each reserved block from training. Unpacked batches use the configured padding or tokenizer length. Masks distinguish padding from real EOS tokens even if they share an ID.

Conversation and instruction datasets (including OpenHermes) automatically train on assistant replies only. To train on the full conversation or resume an older full-sequence chat checkpoint, set `TrainDataConfig.Tokenize.assistant_only_loss: false`. Separate prompt/response pairs and preference datasets keep their own supervision. Plain text and raw `--tokens` files have no chat roles and retain full-sequence loss.

For masked chat batches, the `knowledge_distillation` objective averages loss over assistant targets across all accumulated batches and ranks. System and user messages still provide context. The mask follows the template's Jinja generation blocks when present. A fast tokenizer maps the generated spans to tokens. For templates without generation blocks, it maps assistant message content instead. If a token contains both reply text and non-whitespace prompt text, it is excluded from loss.

Packed training and validation share boundaries across teacher and student attention, RoPE, convolution and recurrent state. Shifted labels never cross a reset. Raw `--tokens` tensors have no document metadata and must contain one BOS-prefixed document per fixed-width row. Multi-epoch streaming stages spread the final partial update across the configured steps with right padding. When an exact token budget is requested for unpacked chat, the loader uses isolated packing in place of fixed padding so only real tokens count toward the budget. Empty updates consume data without advancing the learning rate or evaluation schedule or adding another epoch. Training stops with an error after 1,000 consecutive empty updates by default, configurable through `TrainConfig.max_empty_updates`.

Python callers should import `setup_dataloader` from `dataloaders`. The YAML names are stable, including `Tokenize` and `TokenizedDataLoader`. The former `DataGenerators` and `DataWrappers` module paths have been retired. For local MosaicML C4 shards, `C4DataLoader` still requires the optional `streaming` package. The standard C4 recipe uses Hugging Face.

For mixtures, put one unbatched chain per source in `train_data_configs`. Round-robin ratios count outputs of those chains. Packing each branch to the same length before mixing gives exact token ratios. Sequential mixing drains each branch or rotates after `max_samples`.

When stages share a shuffled validation source, keeping the same worker count avoids extra work. If counts differ, the packer identifies the validation prefix before worker sharding and excludes matching tokenized document prefixes in each worker, including duplicates.

For older checkpoints, update `DistillConfig.type` in a copy of the saved config before resuming. Replace `matrices` with `matrix_orientation`, `hstates` or `sequential_hstates` with `hidden_state_alignment`, `supervised` with `knowledge_distillation`, and `supervised_instruct` with `instruction_tuning`. Keep the paths to the existing checkpoint files.

To resume one phase, use the checkpoint's `config.json` as a standalone config. To resume the Llamba teacher switch and continue into the next phase, use the original pipeline with `--stage knowledge_distillation`. The scheduler checkpoint supplies the plateau history and switch step. Set `LoadConfig.model` to a list containing `{path: /path/to/checkpoint}`. Set each of `LoadConfig.optimizer`, `LoadConfig.scheduler` and `LoadConfig.dataloader` to `{path: /path/to/checkpoint}`. Keep the source, packing length, data order, worker count, batch size and world size unchanged. Token-file cursors require matching file paths, token counts and sharding settings. For older token-file checkpoints without layout metadata, omit `LoadConfig.dataloader` to restart the stream. Each rank saves its own data cursor, queued documents and position in mixed sources. For checkpoints predating BOS-delimited packing, omit `LoadConfig.dataloader` to restart the stream. New checkpoints also save per-rank Python, NumPy, PyTorch and CUDA RNG states and the AMP scaler. Older checkpoints without these files cannot restore stochastic operations exactly. Unfiltered, unshuffled streams use native Hugging Face checkpoints. For filtered or shuffled streams, each worker replays consumed documents from the current pass before tokenization to avoid skipped rows and recover the shuffle buffer. This can slow down resumes late in a long pass. Checkpoints made with the previous window shuffle cannot restore the same data order. Omit `LoadConfig.dataloader` to restart the data stream when using those weights. Multi-worker loaders use TorchData snapshots to account for prefetch. New chat checkpoints save buffered rows and validate tokenization and packing settings. You can change the tokenizer batch size on resume if `Tokenize.drop_last` is off. To change the chat template, packing mode or length, start a new stream.

### Method and interpretation

- [MOHAWK §§4–5 and Appendix A](https://arxiv.org/pdf/2408.10189) uses C4 English at length 2048. Matrix orientation matches causal mixing matrices using Frobenius distance. Hidden-state alignment compares student mixer outputs with teacher attention outputs before residual and MLP addition. Both use the teacher's input to the layer. Hybrid Phi retains layers 5, 12, 17 and 23 in one-based numbering for the paper. The [GoombaLab release](https://huggingface.co/goombalab/Hybrid-Phi-Mamba/blob/main/config.json) uses 5, 11, 17 and 23. The paper specifies 5B total for this hybrid. We keep the first two pure-stage budgets and assign the remaining tokens to knowledge distillation. Set `OptimizerConfig.optimize_weights.black_list` to `[".mlp."]` to freeze MLPs during that stage.
- [Llamba §§3–4](https://arxiv.org/pdf/2502.14458) uses FineWeb-Edu with score at least 4.0. The authors describe switching to 70B at saturation. The last 800M tokens use OpenHermes 2.5 at length 4096, restarting every 200M tokens for four epochs. The switch settings and 3B alignment rule below are implementation choices.
- [Retrieval-aware distillation §§4–5 and Appendix A](https://arxiv.org/pdf/2602.11374) uses equal token counts from FineWeb-Edu and FineMath-4Plus. The paper gives 12B total. We retain the repository's 5B alignment budget and assign 7B to distillation. Retained projections stay fixed during alignment. All parameters train during knowledge distillation. Set the knowledge distillation stage's `TeacherConfig.dir` field to `meta-llama/Llama-3.1-8B-Instruct` for the larger Llama teacher variant.
- Each retained head consumes one slot. Within a layer, retained attention heads come first and recurrent heads fill the remaining slots. We permute teacher output columns accordingly, match the attention statistics to the recurrent output, concatenate and project once. Old additive-adapter checkpoints are incompatible. Appendix A.4 lists 492 SSM heads with 10 attention heads. The implemented replacement rule yields 502 SSM heads out of 512 total. The memory calculation below uses actual layer counts and excludes convolution buffers, model parameters and temporary allocations.

### Llamba teacher switching

The 1B, 3B and 8B recipes use `TrainConfig.teacher_switch.mode: plateau`. During FineWeb knowledge distillation the student is evaluated against the initial teacher every `interval` optimizer steps (250). Validation uses the first `validation_sequences` sequences per rank (4) from the same source. Training skips that prefix in all stages reading that source, including stages sharing a local token file. Keep the world size and data order fixed between stages to preserve the split.

Set `save_best` and `save_latest` under `teacher_switch` to enable periodic validation checkpoints. The first check sets the baseline. If mean validation cross-entropy across ranks fails to beat the best accepted score by more than `min_delta` (0.001) for `patience` consecutive checks (3), the next update uses the larger teacher. The checkpoint records the early boundary in `TrainConfig.switch_step`. FineWeb continues with the same stream, optimizer and learning-rate schedule. If saturation is never detected, the switch happens at the OpenHermes boundary. Schedules too short for a baseline and the required checks skip validation. Set `mode: fixed` to always switch at OpenHermes without reserving data.

### Tiled matrix orientation

On Hopper and newer NVIDIA GPUs, the BF16 Phi and Llamba pipelines use Triton for layerwise matrix orientation. Keep `mixer_only: true` and the teacher's `attn_implementation: eager` setting. During this stage only, the trainer consumes the teacher's rotated queries and keys, computes the causal Frobenius loss in tiles and recomputes tiles during backward. Packed documents stay isolated. The temporary storage grows linearly with sequence length, while the arithmetic remains quadratic.

Set `fused_matrix: false` in the stage's `DistillConfig` to compare against dense PyTorch. Other devices, unsupported head dimensions and full-model matrix requests retain the dense path. BF16 rounding can produce small differences in loss and gradients.

### Llamba 3B matrix targets

The [3B teacher](https://huggingface.co/onnx-community/Llama-3.2-3B/blob/main/config.json) has 24 query heads across eight KV groups. The [upstream training code](https://github.com/goombalab/mohawk/blob/658fabd/distill/distill_steps/matrices.py) requires equal head counts and gives no 24-to-32 correspondence. Our matrix stage uses `head_mapping: append_group_mean`. Each group supplies its three attention matrices in order and their arithmetic mean as the fourth target. This preserves every original matrix and the group average. Giving all four heads the mean loses individual targets. The older `repeat` option duplicates the first query and shifts the group average. This comparison concerns target construction only. Downstream accuracy remains unmeasured.

### Retrieval experiments

`DistillConfig.heads` selects a ranked prefix for Llama or Qwen. The default is 10. To regenerate a ranking, run the ablation on the base teacher and set `DistillConfig.ranking` to the resulting JSON path. The probe measures exact completion of a numeric value for the same seeded 50-pair dictionaries across all head removals. The original probe samples were unavailable.

```bash
python -m evals.retrieval --config configs/Llama/1B/hybrid/pipeline.yaml \
  --rank heads.json --samples 1000
python -m evals.retrieval --config configs/Llama/1B/hybrid/arch_10_dstate_8.yaml --length 4096
```

For group coverage, run `evals/benchmark.py` on teacher and student with `--scores teacher.json` and `--scores student.json` respectively. Use the same evaluation settings and the task list `arc_challenge,arc_easy,piqa,winogrande,hellaswag,openbookqa,lambada_openai,mmlu,gsm8k,swde`. Run the following to add KV accuracy and compute the ratio of group means.

```bash
python -m evals.retrieval --config configs/Llama/1B/hybrid/pipeline.yaml \
  --checkpoint runs/retrieval-llama-k10-d64/2-knowledge_distillation \
  --teacher-scores teacher.json --student-scores student.json
```

## Regression tests

Run from the repository root with the project dependencies installed. The default suite runs offline on CPU. It constructs all seven full-size students on the meta device and trains reduced-size versions with local teachers. It also checks numerical gradients, cached decoding, stage handoffs, head transfer and the data streams. It does not download checkpoints or evaluate published benchmark scores.

```bash
OMP_NUM_THREADS=1 python -m pytest -q tests
```

Set `MOHAWK_TEST_FSDP=1` to include the two-process CPU run on a PyTorch build with CPU FSDP support. To collect line and branch coverage including those workers, install `coverage>=7.10,<8` and run the following commands in the same shell.

```bash
export COVERAGE_RCFILE="$PWD/tests/coverage.ini"
export MOHAWK_TEST_FSDP=1 OMP_NUM_THREADS=1
python -m coverage erase
python -m coverage run -m pytest -q tests
python -m coverage combine
python -m coverage report -m --include='distill/*,utils/retrieval.py,dataloaders/*,training_wrapper/*,evals/retrieval.py,run.py'
python -m coverage report -m --include='components/*'
```

The first report covers the distillation pipeline, input streams, retrieval utilities and CLI. The second shows the model modules exercised by the suite. Neither report measures the whole repository or the optional CUDA kernels.

## Legacy configuration

Every run is driven by YAML. The important top-level sections are:

- `ComponentsConfig`: architecture definition (block sequence and layer types)
- `TrainConfig`: optimization schedule and training length
- `DistillConfig`: objective selection and logging run name
- `TeacherConfig`: teacher checkpoint/path and tokenizer context
- `TrainDataConfig`: dataset source and loader strategy
- `LoadConfig`: initialization and checkpoint loading rules
- `ManagementConfig`: cache paths, W&B config, environment defaults

Useful starting points:

- `configs/Llama/1B/hybrid/mohawk_8.yaml`
- `configs/Llama/8B/bases/_knowledge_distillation.yaml`

## Load Phi-Mamba and Hybrid-Phi-Mamba

Use a migrated checkpoint directory containing a Mohawk `config.json` and `model.safetensors`. The original numbered-block configs on the Hub require migration first. Both checkpoints use the `microsoft/phi-1_5` tokenizer. The hybrid checkpoint retains its released attention layout.

```python
from utils.build_model import build_n_load_model
from utils.tokenizer import get_tokenizer

source = "checkpoints/migrated/goombalab/Phi-Mamba"  # or Hybrid-Phi-Mamba
model = build_n_load_model(source, device="cpu").model.eval()
tokenizer = get_tokenizer(source)
```

## Load Cartesia Llamba

Use `build_n_load_model("cartesia-ai/Llamba-1B").model.eval()` with `Llamba-1B`, `Llamba-3B`, `Llamba-8B`, or `Llamba-8B-untied`. A local snapshot directory also works. Mohawk reads the checkpoint's embedding-tying flag and loads the original SafeTensors or PyTorch weights directly. The model weights are public. `get_tokenizer` uses the corresponding Meta Llama tokenizer, which requires separate access or a cached copy.

## Evaluation and Analysis

### Perplexity

Perplexity is integrated through training/eval wrappers and `evals/eval_ppl.py` implements the evaluator class used by those wrappers.

### lm-eval-harness Benchmarks

```bash
python evals/benchmark.py --dir <checkpoint_or_hf_model_dir> --tasks mmlu
```

`--tasks` is a comma-separated list, for example:
`arc_challenge,arc_easy,piqa,winogrande,hellaswag,mmlu`.

## Utility Scripts

- `tools/hybrid_weights_transfer.py`
  Copies selected attention heads from a teacher to a hybrid student. Accepts a retrieval pipeline via `--config` and saves the initialized student under `--output`.

- `tools/benchmark_throughput.py`
  CUDA throughput benchmark using pretrained weights, including Codestral and Falcon-Mamba. Only `--llamba-config-only` uses random weights. Native recurrent models use CUDA graphs when supported.

- `tools/visualize_attention.py`
  Plots attention heads and recurrent transfer matrices on a fixed example. For retrieval models, `--heads` selects layer and slot pairs in projection order, with retained attention heads first and recurrent slots afterward.

- `tools/generate.py`
  Inference/sampling script with timing output.

## Repository Layout

```text
mohawk/
├── components/          # Blocks, mixers, LM heads and recurrent decoding
├── configs/             # Train/eval architecture recipes
├── dataloaders/         # Sources, collators, packing, mixing and checkpointing
├── distill/             # Run orchestration and objective steps
├── evals/               # Evaluation entrypoints and adapters
├── tools/               # Generation, benchmarking and visualization
├── training_wrapper/    # DDP/FSDP/centralized wrappers
├── utils/               # Config, logging, init, distributed helpers
└── run.py               # Main training entrypoint
```

## Publications

This codebase was used in the following research publications:

### Retrieval-Aware Distillation for Transformer-SSM Hybrids
```bibtex
@misc{bick2026retrieval,
      title={Retrieval-Aware Distillation for Transformer-SSM Hybrids}, 
      author={Aviv Bick and Eric P. Xing and Albert Gu},
      year={2026},
      eprint={2602.11374},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2602.11374}, 
}
```

### Llamba: Scaling Distilled Recurrent Models for Efficient Language Processing
```bibtex
@article{bick2025llamba,
  title={Llamba: Scaling distilled recurrent models for efficient language processing},
  author={Bick, Aviv and Katsch, Tobias and Sohoni, Nimit and Desai, Arjun and Gu, Albert},
  journal={arXiv preprint arXiv:2502.14458},
  year={2025}
}
```

### Thinking Slow, Fast: Scaling Inference Compute with Distilled Reasoners
```bibtex
@misc{paliotta2025thinking,
      title={Thinking Slow, Fast: Scaling Inference Compute with Distilled Reasoners}, 
      author={Daniele Paliotta and Junxiong Wang and Matteo Pagliardini and Kevin Y. Li and Aviv Bick and J. Zico Kolter and Albert Gu and François Fleuret and Tri Dao},
      year={2025},
      eprint={2502.20339},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2502.20339}, 
}
```

### Transformers to SSMs: Distilling Quadratic Knowledge to Subquadratic Models (Mohawk)
```bibtex
@misc{mohawk,
      title={Transformers to SSMs: Distilling Quadratic Knowledge to Subquadratic Models}, 
      author={Aviv Bick and Kevin Y. Li and Eric P. Xing and J. Zico Kolter and Albert Gu},
      year={2025},
      eprint={2408.10189},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2408.10189}, 
}
```

## Citation

If this repository is useful in your work, cite:

```bibtex
@software{mohawk,
  title = {Knowledge Distillation for Hybrid Transformer-SSM Models},
  author = {Aviv Bick},
  year = {2024},
  url = {https://github.com/goombalab/mohawk}
}
```

## License

MIT. See [LICENSE](LICENSE).

## Contributing

Keep pull requests focused and reuse existing components and YAML configurations.
Run the relevant [regression tests](#regression-tests) and include the commands,
results, and any skipped GPU checks in your PR.

For bug reports, include the command, configuration, traceback, and hardware and
software versions needed to reproduce the issue. Remove credentials before sharing.
