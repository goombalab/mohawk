"""Multi-stage distillation with strict student checkpoint handoffs."""
import gc
import json
import math
import os
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP, FullStateDictConfig, StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils.build_model import build_local_model
from dataloaders.streaming import batches
from distill.distill_steps import hstates, matrices, supervised
from utils.retrieval import transfer_heads
from utils.wsd_scheduler import get_wsd_scheduler


@torch.no_grad()
def initialize_from_teacher(student, teacher):
    backbone = student.backbone
    source = teacher.model
    backbone.embedding.load_state_dict(source.embed_tokens.state_dict())
    final_norm = getattr(source, "norm", None)
    if final_norm is None:
        final_norm = source.final_layernorm
    backbone.final_layernorm.load_state_dict(final_norm.state_dict())
    if isinstance(student.lm_head, torch.nn.Module):
        student.lm_head.load_state_dict(teacher.lm_head.state_dict())
    for block, original in zip(backbone.layers, source.layers, strict=True):
        for name in ("input_layernorm", "post_attention_layernorm", "mlp"):
            if hasattr(block, name):
                getattr(block, name).load_state_dict(getattr(original, name).state_dict())
        if getattr(block, "split_heads", False):
            transfer_heads(block, original.self_attn, block.config.heads)
        elif hasattr(block.mixer, "self_attn"):
            block.mixer.self_attn.load_state_dict(original.self_attn.state_dict())


def configure_trainable_layers(student, objective, freeze_mlp):
    end_to_end = objective == "supervised"
    student.requires_grad_(end_to_end)
    alignment_layers = []
    for i, layer in enumerate(student.backbone.layers):
        if end_to_end:
            if freeze_mlp:
                layer.mlp.requires_grad_(False)
            continue
        mixer = layer.mixer1 if getattr(layer, "split_heads", False) else layer.mixer
        if mixer is None or hasattr(mixer, "self_attn"):
            continue
        mixer.requires_grad_(True)
        if objective == "matrices":
            mixer.conv1d.requires_grad_(False)
        alignment_layers.append(i)
    if not alignment_layers and not end_to_end:
        raise ValueError("No recurrent layers to align")
    return alignment_layers


def matrix_target(attention, student_heads, kv_heads, mapping="repeat"):
    # Llamba-3B has four student heads per KV group vs three teacher queries.
    teacher_heads = attention.size(1)
    if teacher_heads == student_heads:
        return attention
    if (teacher_heads, student_heads, kv_heads) != (24, 32, 8):
        raise ValueError("Unsupported matrix alignment geometry")
    if mapping == "append_group_mean":
        groups = attention.unflatten(1, (kv_heads, -1))
        return torch.cat((groups, groups.mean(2, keepdim=True)), dim=2).flatten(1, 2)
    if mapping != "repeat":
        raise ValueError(f"Unknown head mapping {mapping}")
    indices = torch.arange(student_heads, device=attention.device) * 3 // 4
    return attention.index_select(1, indices)


def alignment_backward(student, teacher, alignment_layers, tokens, objective, accumulation_steps, mapping="append_group_mean"):
    """Consume targets during the teacher forward, keeping only one quadratic target live."""
    losses = []
    positions = torch.arange(tokens.size(1), device=tokens.device)[None]
    match_matrices = objective == "matrices"
    kv_heads = teacher.config.num_key_value_heads

    residuals = {}

    def capture_input(index, module, args, kwargs):
        residuals[index] = args[0] if args else kwargs["hidden_states"]

    def match(index, module, args, kwargs, output):
        inputs = residuals.pop(index)
        with torch.enable_grad():
            result = student.backbone.layers[index](
                inputs.detach(), position_ids=positions, run_mlp_component=False,
                position_embeddings=kwargs.get("position_embeddings"),
                return_mixer_matrix=match_matrices,
            )
            if match_matrices:
                matrix = result["transfer_matrix"]
                target = matrix_target(output[1], matrix.size(1), kv_heads, mapping)
                loss = matrices.distance(matrix, target)
            else:
                loss = hstates.distance(result["hidden_states"], output[0])
            with torch.autocast("cuda", enabled=False):
                (loss / accumulation_steps).backward()
            losses.append(loss.detach())

    with ExitStack() as stack, torch.no_grad():
        for i in alignment_layers:
            layer = teacher.model.layers[i]
            # Capture the raw residual stream before normalization.
            handle = layer.register_forward_pre_hook(
                partial(capture_input, i), with_kwargs=True
            )
            stack.callback(handle.remove)
            handle = layer.self_attn.register_forward_hook(partial(match, i), with_kwargs=True)
            stack.callback(handle.remove)
        teacher(tokens, use_cache=False, logits_to_keep=1)
    if len(losses) != len(alignment_layers):
        raise RuntimeError("Teacher did not produce every expected mixer target")
    return torch.stack(losses).mean()


def shard_model(model, layers, device):
    policy = partial(transformer_auto_wrap_policy, transformer_layer_cls={type(x) for x in layers})
    return FSDP(model, auto_wrap_policy=policy, device_id=device, use_orig_params=True)


def save_student(student, cfg, output, rank, distributed):
    with ExitStack() as stack:
        if distributed:
            stack.enter_context(FSDP.state_dict_type(
                student, StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(offload_to_cpu=torch.cuda.is_available(), rank0_only=True),
            ))
        state = student.state_dict()
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        metadata = cfg.to_dict()
        metadata["TrainConfig"] = dict(tokenizer=cfg.PipelineConfig.teacher, model_dtype="float32",
                                       attn_implementation="eager", mixed_precision=False)
        (output / "config.json").write_text(json.dumps(metadata, indent=2))
        temporary = output / "pytorch_model.tmp"
        torch.save(state, temporary)
        temporary.replace(output / "pytorch_model.bin")
    if distributed:
        dist.barrier()


def inherit_rope(model, source):
    """Use the initial teacher's rotary settings, including on standalone attention paths."""
    targets = [model.input]
    for block in model.Blocks:
        layer = block.get("attn_layer") or block.get("Layer")
        if layer and layer.name in ("LlamaAttention", "Qwen2Attention", "PhiAttention"):
            targets.append(layer.input)
    for key in ("rope_theta", "rope_scaling", "max_position_embeddings", "partial_rotary_factor"):
        if key in source:
            for target in targets:
                target[key] = source[key]


def build_student(cfg, teacher=None):
    components = cfg.ComponentsConfig
    if teacher is not None:
        inherit_rope(components.MixerModel, teacher.config.to_dict())
        components.input.tie_embeddings = (
            teacher.get_input_embeddings().weight is teacher.get_output_embeddings().weight
        )
    return build_local_model(components, device="cpu", dtype=torch.float32, attn_implementation="eager")


def load_teacher(pipeline_cfg, stage, device):
    return AutoModelForCausalLM.from_pretrained(
        stage.get("teacher", pipeline_cfg.teacher),
        attn_implementation="eager" if stage.type == "matrices" else "sdpa",
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).eval().requires_grad_(False)


def step_count(stage):
    return stage.n_tokens // (stage.effective_batch_size * stage.max_seq_len)


def get_monitored_phase(pipeline_cfg):
    switch = pipeline_cfg.get("teacher_switch")
    if not switch or switch.mode == "fixed":
        return None
    if switch.mode != "plateau":
        raise ValueError("teacher_switch.mode must be fixed or plateau")
    for key in ("interval", "patience", "validation_sequences"):
        if type(switch[key]) is not int or switch[key] < 1:
            raise ValueError(f"teacher_switch.{key} must be a positive integer")
    if not math.isfinite(switch.min_delta) or switch.min_delta < 0:
        raise ValueError("teacher_switch.min_delta must be finite and nonnegative")
    first, last = pipeline_cfg.stages[-2:]
    if (first.type != "supervised" or last.type != "supervised"
            or first.get("teacher", pipeline_cfg.teacher) == last.get("teacher", pipeline_cfg.teacher)):
        raise ValueError("Plateau switching requires two final supervised phases with different teachers")
    # No early switch is possible without a baseline and enough subsequent observations.
    if step_count(first) > switch.interval * (switch.patience + 1):
        return first


def logit_loss(student, teacher, ids):
    with torch.no_grad():
        target = teacher(ids, use_cache=False).logits
    logits = student(input_ids=ids).logits
    return supervised.cross_entropy(logits.flatten(0, 1), target.flatten(0, 1), 1.0)


@torch.no_grad()
def validation_loss(student, teacher, validation, device, world_size):
    student.eval()
    try:
        loss = torch.zeros((), device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for ids in validation:
                loss += logit_loss(student, teacher, ids[None].to(device))
        if world_size > 1:
            dist.all_reduce(loss)
        loss /= world_size * len(validation)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite validation loss")
        return loss.item()
    finally:
        student.train()


def train_stage(cfg, phases, previous_checkpoint, args, rank, world_size, device, monitored_phase):
    pipeline_cfg = cfg.PipelineConfig
    stage, _ = phases[0]
    if previous_checkpoint is not None:
        # A later logit teacher can have a different embedding layout.
        metadata = json.loads((previous_checkpoint / "config.json").read_text())
        saved = metadata["ComponentsConfig"]
        inherit_rope(cfg.ComponentsConfig.MixerModel, saved["MixerModel"]["input"])
        cfg.ComponentsConfig.input.tie_embeddings = saved["input"]["tie_embeddings"]
        if saved != cfg.ComponentsConfig.to_dict():
            raise ValueError(f"Student architecture or retained heads changed since {previous_checkpoint}")
    teacher = load_teacher(pipeline_cfg, stage, device)
    student = build_student(cfg, teacher if previous_checkpoint is None else None)
    if previous_checkpoint is None:
        initialize_from_teacher(student, teacher)
    else:
        weights = torch.load(previous_checkpoint / "pytorch_model.bin", weights_only=True,
                             map_location="cpu", mmap=True)
        student.load_state_dict(weights, strict=True)
        del weights
    alignment_layers = configure_trainable_layers(student, stage.type, pipeline_cfg.get("freeze_mlp", False))
    if stage.type == "supervised":
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            apply_activation_checkpointing,
        )
        blocks = set(student.backbone.layers)
        apply_activation_checkpointing(student, check_fn=lambda module: module in blocks)
    distributed = world_size > 1
    if distributed:
        teacher = shard_model(teacher, teacher.model.layers, device)
        if alignment_layers:
            # Alignment calls blocks independently, so each is its own FSDP root.
            for i in alignment_layers:
                layers = student.backbone.layers
                layers[i] = FSDP(layers[i], device_id=device, use_orig_params=True)
        else:
            student = shard_model(student, student.backbone.layers, device)
    else:
        teacher.to(device)
        student.to(device)

    tokenizer = None if args.tokens else AutoTokenizer.from_pretrained(pipeline_cfg.teacher)
    params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=stage.lr, betas=(0.9, 0.95), weight_decay=0.1)
    steps = sum(step_count(phase) for phase, _ in phases)
    ramp = steps // 10
    floor = pipeline_cfg.get("min_lr", 0.0)
    scheduler = get_wsd_scheduler(
        optimizer, stage.lr, ramp, steps - ramp, steps, warmup_start_lr=floor, min_lr=floor
    )
    # Hold out the same prefix from every stage that reads the validation source.
    switch = pipeline_cfg.get("teacher_switch")
    current_teacher = stage.get("teacher", pipeline_cfg.teacher)
    for phase, output in phases:
        if phase.lr != stage.lr:
            raise ValueError("Phases within one stage must share the same peak learning rate")
        reserved_tokens = 0
        validation = None
        if monitored_phase and (args.tokens or phase.data == monitored_phase.data):
            reserved_tokens = switch.validation_sequences * monitored_phase.max_seq_len
        if phase is monitored_phase:
            validation = next(batches(phase, tokenizer, rank, world_size, switch.validation_sequences, args.tokens))
        stream = batches(phase, tokenizer, rank, world_size, args.micro_batch, args.tokens, reserved_tokens)
        start = 0
        teacher_phase = phase
        while start < step_count(phase):
            requested_teacher = teacher_phase.get("teacher", pipeline_cfg.teacher)
            if requested_teacher != current_teacher:
                del teacher
                gc.collect()
                torch.cuda.empty_cache()
                teacher = load_teacher(pipeline_cfg, teacher_phase, device)
                teacher = shard_model(teacher, teacher.model.layers, device) if distributed else teacher.to(device)
                current_teacher = requested_teacher
            start = train_phase(student, teacher, alignment_layers, optimizer, scheduler, phase, output, stream,
                                args.micro_batch, rank, world_size, device, start, switch, validation)
            if start < step_count(phase):
                # Continue the same FineWeb stream and WSD schedule with the larger teacher.
                teacher_phase = phases[-1][0]
                validation = None
                pipeline_cfg.switch_step = start
                if rank == 0:
                    next_teacher = teacher_phase.get("teacher", pipeline_cfg.teacher)
                    print(f"Validation plateau at step {start}, switching to {next_teacher}", flush=True)
        save_student(student, cfg, output, rank, distributed)


def train_phase(student, teacher, alignment_layers, optimizer, scheduler, stage, output, stream,
                micro_batch, rank, world_size, device, start=0, switch=None, validation=None):
    best, stale = math.inf, 0
    distributed = world_size > 1
    params = optimizer.param_groups[0]["params"]
    accumulation_steps = stage.effective_batch_size // (world_size * micro_batch)
    steps = step_count(stage)
    for step in range(start, steps):
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for _ in range(accumulation_steps):
            ids = next(stream).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if alignment_layers:
                    loss = alignment_backward(
                        student, teacher, alignment_layers, ids, stage.type, accumulation_steps,
                        stage.get("head_mapping", "append_group_mean"),
                    )
                else:
                    loss = logit_loss(student, teacher, ids)
            if not alignment_layers:
                (loss / accumulation_steps).backward()
            total += loss.detach() / accumulation_steps
        if distributed:
            dist.all_reduce(total, op=dist.ReduceOp.AVG)
            if alignment_layers:
                # FSDP shards all trainable parameters across the same group.
                norm_sq = torch.zeros((), device=device)
                for param in params:
                    if param.grad is not None:
                        norm_sq += param.grad.norm().square()
                dist.all_reduce(norm_sq)
                scale = (norm_sq.sqrt() + 1e-6).reciprocal().clamp_max(1)
                for param in params:
                    if param.grad is not None:
                        param.grad.mul_(scale)
            else:
                student.clip_grad_norm_(1.0)
        else:
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if not torch.isfinite(total):
            raise FloatingPointError(f"Nonfinite {stage.type} loss")
        optimizer.step()
        scheduler.step()
        if rank == 0 and (step % 50 == 0 or step == steps - 1):
            print(f"{output.name} {step+1}/{steps} loss={total.item():.6f}", flush=True)

        completed = step + 1
        if validation is not None and completed < steps and completed % switch.interval == 0:
            score = validation_loss(student, teacher, validation, device, world_size)
            if score < best - switch.min_delta:
                best, stale = score, 0
            else:
                stale += 1
            if rank == 0:
                print(f"step={completed} validation_ce={score:.6f} stale={stale}", flush=True)
            if stale >= switch.patience:
                return completed
    return steps


def run(configs, args):
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        for cfg in configs:
            pipeline_cfg = cfg.PipelineConfig
            name = pipeline_cfg.name
            if "heads" in pipeline_cfg:
                state_size = cfg.ComponentsConfig.MixerModel.Blocks[0].ssm_layer.input.d_state
                name += f"-k{pipeline_cfg.heads}-d{state_size}"
            root = Path(args.output or "runs") / name
            groups = []
            for i, stage in enumerate(pipeline_cfg.stages):
                if stage.type not in ("matrices", "hstates", "supervised"):
                    raise ValueError(f"Unknown stage {stage.type}")
                if not 0 <= pipeline_cfg.get("min_lr", 0.0) <= stage.lr or stage.lr <= 0:
                    raise ValueError("Expected a positive peak learning rate and 0 <= min_lr <= lr")
                if args.micro_batch < 1 or stage.effective_batch_size < 1 or stage.effective_batch_size % (world_size * args.micro_batch):
                    raise ValueError("Global batch must be divisible by world size times micro batch")
                if step_count(stage) < 1:
                    raise ValueError("Token budget is smaller than one optimizer step")
                if not groups or stage.type != groups[-1][-1][0].type:
                    groups.append([])
                groups[-1].append((stage, root / f"{i+1}-{stage.type}"))
            if not groups or ("only" in pipeline_cfg and pipeline_cfg.only not in {s.type for s in pipeline_cfg.stages}):
                raise ValueError("No matching distillation stage")
            monitored_phase = get_monitored_phase(pipeline_cfg)
            previous_checkpoint = None
            for phases in groups:
                objective = phases[0][0].type
                if pipeline_cfg.get("only", objective) == objective:
                    torch.manual_seed(args.seed)
                    train_stage(cfg, phases, previous_checkpoint, args, rank, world_size, device, monitored_phase)
                    gc.collect()
                    torch.cuda.empty_cache()
                previous_checkpoint = phases[-1][1]
    finally:
        if world_size > 1:
            dist.destroy_process_group()
