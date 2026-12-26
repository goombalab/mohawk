# Knowledge Distillation for Hybrid Transformer-SSM Models

A PyTorch framework for knowledge distillation from large language models (LLMs) to hybrid architectures that combine Transformer attention mechanisms with State-Space Models (SSM), such as Mamba.

## What This Repository Contains

- Model building blocks for Llama, Qwen2, Falcon, and Phi-style hybrids.
- A composable YAML config system (`LOAD`-based inheritance).
- Distillation objectives: `supervised`, `hstates`, `matrices`, and `dpo`.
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
pip install -r requirements.txt
```

Optional accelerators:

```bash
pip install flash-attn --no-build-isolation
```

### Environment Variables

Use environment variables for credentials instead of hardcoding:

- `HF_TOKEN` for private/gated Hugging Face models
- `WANDB_API_KEY` for experiment tracking
- `CUDA_VISIBLE_DEVICES` to pin GPUs

Global runtime defaults live in `configs/management.yaml`.

## Distillation pipelines

Run from the repository root. Each pipeline initializes the student from the base teacher, trains each objective and writes a full student checkpoint at every phase boundary. The next objective reloads the previous weights strictly. The initial teacher supplies the embedding tying and rotary settings. Subsequent phases preserve those choices. Llamba and retrieval recipes use a learning-rate floor of `1e-8`. Stage 3 keeps its optimizer and scheduler across the Llamba teacher change. Each checkpoint directory contains `config.json` and `pytorch_model.bin`. Keep separate output roots for separate experiments. Repeating a run replaces its checkpoints.

| Recipe under `configs/` | Matrix tokens | Mixer output tokens | Logit tokens |
|---|---:|---:|---:|
| `Phi/1.5B/pure/pipeline.yaml` | 80M | 160M | 2.76B |
| `Phi/1.5B/hybrid/pipeline.yaml` (paper) | 80M | 160M | 4.76B |
| `Phi/1.5B/hybrid/released.yaml` (checkpoint layout) | 80M | 160M | 4.76B |
| `Llama/1B/pure/pipeline.yaml` | 300M | 2.7B | 5B |
| `Llama/3B/pure/pipeline.yaml` | 500M | 4B | 5.5B |
| `Llama/8B/pure/pipeline.yaml` | 500M | 5B | 6.5B |
| `Llama/1B/hybrid/pipeline.yaml` | skipped | 5B | 7B |
| `Qwen2/1.5B/hybrid/pipeline.yaml` | skipped | 5B | 7B |

```bash
torchrun --standalone --nproc-per-node=8 run.py \
  --config configs/Llama/1B/pure/pipeline.yaml --output runs/experiment-1
```

Use a Slurm allocation sized for the student, teacher, data and checkpoints. Multi-process runs use FSDP. CUDA enables BF16 autocast. CPU works for small local runs. The default microbatch is one sequence per rank. The global batch must be divisible by the microbatch times the number of ranks. Training rounds each budget down to whole optimizer steps. For an offline token stream, pass `--tokens /path/to/tokens.pt` with a contiguous int64 token tensor saved by PyTorch. The tensor is cycled and shared across stages in this mode. Teachers must be available locally or through Hugging Face, including access to the 70B teacher for Llamba.

To train one objective at a time, select `matrices.yaml`, `hstates.yaml` or `supervised.yaml` in the same directory and keep the same output root. A comma-separated list runs the requested configs in order. Individual stages require the previous stage's checkpoint. There is no mid-stage optimizer resume. `adapter.yaml` selects hybrid hidden-state alignment only. The other experimental base configs use the legacy runner.

### Method and interpretation

- [MOHAWK §§4–5 and Appendix A](https://arxiv.org/pdf/2408.10189) uses C4 English at length 2048. Matrix alignment matches causal mixing matrices using Frobenius distance. Hidden alignment compares student mixer outputs with teacher attention outputs before residual and MLP addition. Both use the teacher's input to the layer. Hybrid Phi retains layers 5, 12, 17 and 23 in one-based numbering for the paper. The [GoombaLab release](https://huggingface.co/goombalab/Hybrid-Phi-Mamba/blob/main/config.json) uses 5, 11, 17 and 23. Select `released.yaml` for that layout. It trains from the Phi teacher in its own output directory. For individual stages, load `released.yaml` and set `PipelineConfig.only` to the desired stage. The paper specifies 5B total for this hybrid. We keep the first two pure-stage budgets and assign the remaining tokens to logit distillation. Set `freeze_mlp: true` to freeze MLPs during that stage.
- [Llamba §§3–4](https://arxiv.org/pdf/2502.14458) uses FineWeb-Edu with score at least 4.0. The authors describe switching to 70B at saturation. The last 800M tokens use OpenHermes 2.5 at length 4096, restarting every 200M tokens for four epochs. The switch settings and 3B alignment rule below are implementation choices.
- [Retrieval-aware distillation §§4–5 and Appendix A](https://arxiv.org/pdf/2602.11374) uses equal token counts from FineWeb-Edu and FineMath-4Plus. The paper gives 12B total. We retain the repository's 5B alignment budget and assign 7B to distillation. Retained projections stay fixed during alignment. All parameters train during logit distillation. Set the supervised stage's `teacher` field to `meta-llama/Llama-3.1-8B-Instruct` for the larger Llama teacher variant.
- Each retained head consumes one slot. Within a layer, retained attention heads come first and recurrent heads fill the remaining slots. We permute teacher output columns accordingly, match the attention statistics to the recurrent output, concatenate and project once. Old additive-adapter checkpoints are incompatible. Appendix A.4 lists 492 SSM heads with 10 attention heads. The implemented replacement rule yields 502 SSM heads out of 512 total. The memory calculation below uses actual layer counts and excludes convolution buffers, model parameters and temporary allocations.

### Llamba teacher switching

The 1B, 3B and 8B recipes use `PipelineConfig.teacher_switch.mode: plateau`. During FineWeb logit distillation the student is evaluated against the initial teacher every `interval` optimizer steps (250). Validation uses the first `validation_sequences` sequences per rank (4) from the same source. Training skips that prefix in all stages reading that source, including stages sharing a local token file. Keep the world size and data order fixed between stages to preserve the split.

The first check sets the baseline. If mean validation cross-entropy across ranks fails to beat the best accepted score by more than `min_delta` (0.001) for `patience` consecutive checks (3), the next update uses the larger teacher. The checkpoint records the early boundary in `PipelineConfig.switch_step`. FineWeb continues with the same stream, optimizer and learning-rate schedule. If saturation is never detected, the switch happens at the OpenHermes boundary. Schedules too short for a baseline and the required checks skip validation. Set `mode: fixed` to always switch at OpenHermes without reserving data.

### Llamba 3B matrix targets

The [3B teacher](https://huggingface.co/onnx-community/Llama-3.2-3B/blob/main/config.json) has 24 query heads across eight KV groups. The [upstream training code](https://github.com/goombalab/mohawk/blob/658fabd/distill/distill_steps/matrices.py) requires equal head counts and gives no 24-to-32 correspondence. Our matrix stage uses `head_mapping: append_group_mean`. Each group supplies its three attention matrices in order and their arithmetic mean as the fourth target. This preserves every original matrix and the group average. Giving all four heads the mean loses individual targets. The older `repeat` option duplicates the first query and shifts the group average. This comparison concerns target construction only. Downstream accuracy remains unmeasured.

### Retrieval experiments

`architecture_{0,5,10,20,30,40}.yaml` selects a ranked prefix for Llama or Qwen. The default is 10. To regenerate a ranking, run the ablation on the base teacher and set `PipelineConfig.ranking` to the resulting JSON path. The probe measures exact completion of a numeric value for the same seeded 50-pair dictionaries across all head removals. The original probe samples were unavailable.

```bash
python -m evals.retrieval --config configs/Llama/1B/hybrid/pipeline.yaml \
  --rank heads.json --samples 1000
python -m evals.retrieval --config configs/Llama/1B/hybrid/arch_10_dstate_8.yaml --length 4096
```

For group coverage, run `evals/benchmark.py` on teacher and student with `--scores teacher.json` and `--scores student.json` respectively. Use the same evaluation settings and the task list `arc_challenge,arc_easy,piqa,winogrande,hellaswag,openbookqa,lambada_openai,mmlu,gsm8k,swde`. Run the following to add KV accuracy and compute the ratio of group means.

```bash
python -m evals.retrieval --config configs/Llama/1B/hybrid/pipeline.yaml \
  --checkpoint runs/retrieval-llama-k10-d64/2-supervised \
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
python -m coverage report -m --include='distill/pipeline.py,utils/retrieval.py,dataloaders/streaming.py,evals/retrieval.py,run.py'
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
- `configs/Llama/8B/bases/_supervised.yaml`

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
  CUDA-graph throughput microbenchmark. This script is research-oriented and currently contains model-specific assumptions and hardcoded defaults.

- `tools/visualize_attention.py`
  Produces attention heatmaps for manually selected heads on a fixed example. Useful for qualitative inspection, not automated evaluation.

- `generation/generate.py`
  Inference/sampling script with timing output.

## Repository Layout

```text
mohawk/
├── components/          # Blocks, mixers, LM heads
├── configs/             # Train/eval architecture recipes
├── dataloaders/         # Dataset generators and wrappers
├── distill/             # Run orchestration and objective steps
├── evals/               # Evaluation entrypoints and adapters
├── external_models/     # External model definitions integrated here
├── generation/          # Text generation utilities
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

Contribution workflow and expectations are documented in [CONTRIBUTING.md](CONTRIBUTING.md).
