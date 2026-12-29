import contextlib
import gc
import time

import torch
import torch.distributed as torch_dist

from dataloaders import setup_dataloader

from utils.distributed import get_device, world_size
from utils.weights_utils import DATALOADER_STATE, restore_training_state
from utils.logging import logger, wandb
from evals.evaluator import Evaluator
from utils.utils import set_seed
from utils.config import Config, checkpoint_dir
from distill.distill_steps.registry import Registry
from distill.utils import configure_schedule, data_metrics, phase_complete
from utils.init_model import init_student, lazy_init


def load_teacher(cfg, on_load=None):
    if get_device().type == "cpu":
        cfg.TeacherConfig.mixed_precision = False
        cfg.TeacherConfig.model_dtype = "float32"
    if cfg.TeacherConfig.get("attn_implementation") == "flash_attention_2":
        from transformers.utils import is_flash_attn_2_available

        if get_device().type != "cuda" or not is_flash_attn_2_available():
            logger.info("FlashAttention-2 unavailable, using SDPA for the teacher.")
            cfg.TeacherConfig.attn_implementation = "sdpa"
    return lazy_init(
        details_cfg=cfg.TeacherConfig,
        load_cfg=Config(model=[Config(path=cfg.TeacherConfig.dir)]),
        cfg=cfg, mode="inference", on_load=on_load,
    )


def update_teacher(evaluator):
    """Apply a plateau decision once, releasing the smaller teacher before loading."""
    if evaluator.cfg.TrainConfig.get("switch_step") == evaluator.step:
        evaluator.teacher_wrapper = None
        gc.collect()
        torch.cuda.empty_cache()
        evaluator.cfg.TeacherConfig = evaluator.cfg.TrainConfig.next_teacher
        evaluator.teacher_wrapper = load_teacher(evaluator.cfg)


def distill(cfg, student_wrapper=None, teacher_wrapper=None):
    """Run one objective, optionally continuing the same optimizer across a teacher change."""
    train_dataloader = None
    dataloader_iter = None
    evaluator = None
    try:
        torch.cuda.empty_cache()
        device = get_device()

        # Set up logging TAG
        TAG = (cfg.DistillConfig.name + "-" + cfg.DistillConfig.type).upper()

        # Set seed
        set_seed(cfg.TrainConfig.seed)

        train = cfg.TrainConfig
        if device.type == "cpu":
            train.mixed_precision = False
        train_dataloader = setup_dataloader(data_cfg=cfg.TrainDataConfig)
        distill_step = Registry(cfg.DistillConfig,
                                assistant_only_loss=getattr(train_dataloader, "assistant_only_loss", False))
        batch_size = train_dataloader.batch_size
        if ("steps" not in train or "accumulation_steps" not in train
                or train.accumulation_steps * batch_size * world_size != train.effective_batch_size):
            configure_schedule(train, batch_size, train_dataloader.max_seq_len)
        steps, accumulation_steps = train.steps, train.accumulation_steps
        train.n_batches = train.get("total_steps", steps) * accumulation_steps

        if hasattr(cfg.LoadConfig, "dataloader"):
            state = torch.load(checkpoint_dir(cfg.LoadConfig.dataloader.path) / DATALOADER_STATE,
                               map_location="cpu", weights_only=True)
            train_dataloader.load_state_dict(state)
        dataloader_iter = iter(train_dataloader)

        if "switch_step" in train:
            cfg.TeacherConfig = train.next_teacher
        if student_wrapper is not None:
            train.previous_empty_updates = getattr(student_wrapper.scheduler, "empty_updates", 0)
            cfg.ComponentsConfig = student_wrapper.config.ComponentsConfig
            student_wrapper.config = cfg
            if teacher_wrapper is None:
                teacher_wrapper = load_teacher(cfg)
            else:
                teacher_wrapper.config = cfg
        elif cfg.LoadConfig.get("initialize_from_teacher") and not cfg.LoadConfig.get("model"):
            def bootstrap(teacher):
                nonlocal student_wrapper
                student_wrapper = init_student(cfg, teacher)

            teacher_wrapper = load_teacher(cfg, on_load=bootstrap)
        else:
            student_wrapper = init_student(cfg)
            teacher_wrapper = load_teacher(cfg)

        # Evaluator
        evaluator = Evaluator(
            cfg,
            dataloader=train_dataloader,
            student_wrapper=student_wrapper,
            teacher_wrapper=teacher_wrapper,
        )

        teacher_wrapper = None  # The evaluator owns the live teacher during training.
        resume = cfg.get("LoadConfig", {}).get("scheduler")
        if resume:
            restore_training_state(resume.path, student_wrapper)

        # Start training
        logger.info(f"[{TAG}] Training started.")
        wandb.define_metric("Data/tokens_seen")
        wandb.define_metric("Train/_" + cfg.DistillConfig.type, step_metric="Data/tokens_seen")
        times = []
        scheduler = student_wrapper.scheduler
        evaluator.set_step(scheduler.last_epoch)
        if scheduler.last_epoch == 0:
            wandb.log(evaluator.eval())
        evaluated_end = phase_complete(train, scheduler)
        while not phase_complete(train, scheduler):
            step = scheduler.last_epoch
            scores = []
            # Forward & Backward
            start = time.time()
            update = distill_step.microbatches(dataloader_iter, train, student_wrapper)
            if update is None:
                break
            for micro_step, (batch, options) in enumerate(update):
                sync_context = (
                    student_wrapper.no_sync()
                    if micro_step < accumulation_steps - 1
                    else contextlib.nullcontext()
                )
                with sync_context:
                    score = distill_step(batch, student_wrapper, evaluator.teacher_wrapper, cfg,
                                         tokenizer=train_dataloader.tokenizer, **options)
                scores.extend(score)

            # Step
            if cfg.OptimizerConfig.get("max_grad_norm"):
                student_wrapper.clip_grad_norm(cfg.OptimizerConfig.max_grad_norm)
            student_wrapper.step()
            if scheduler.last_epoch == step:
                # A GradScaler overflow consumed data without applying an update.
                continue

            # Record time & score
            duration = torch.tensor(time.time() - start).to(device)
            avg_score = (torch.stack(scores).sum() if distill_step.finalize_score
                         else torch.tensor(scores, device=device).mean())
            if torch_dist.is_initialized():
                torch_dist.all_reduce(avg_score, op=torch_dist.ReduceOp.AVG)
                torch_dist.all_reduce(duration, op=torch_dist.ReduceOp.AVG)

            if distill_step.finalize_score:
                avg_score = distill_step.finalize_score(avg_score)
            times.append(duration)

            # Print metrics
            if step % 100 == 0:
                avg_step_time = torch.tensor(times).mean().item()
                score_text = f"AVG_SCORE {avg_score:.6f}"
                logger.info(
                    f"[{TAG}] Step {step}/{scheduler.num_steps} - {score_text} - AVG_STEP_TIME {avg_step_time:.4f}s"
                )
                times = []

            # Evaluate
            evaluator.set_step(scheduler.last_epoch)
            evaluated_end = phase_complete(train, scheduler)
            metrics = evaluator.eval(last=evaluated_end)
            update_teacher(evaluator)

            # Record metrics
            metrics["Train/_"+cfg.DistillConfig.type] = metrics["Train/"+cfg.DistillConfig.type] = avg_score.item()
            metrics["Train/lr"] = student_wrapper.optimizer.param_groups[-1]["lr"]
            metrics.update(data_metrics(train, scheduler, train_dataloader.max_seq_len))
            wandb.log(metrics)

        if not evaluated_end:
            # The final group contained no targets or overflowed. The last
            # optimizer update has already run its periodic evaluations.
            metrics = evaluator.eval(last=True, end_only=True)
            metrics.update(data_metrics(train, scheduler, train_dataloader.max_seq_len))
            wandb.log(metrics)
        saved_dir = evaluator.save()
        logger.info(f'[TRAIN] Training finished.\nWeights saved in {saved_dir}')
        if train.get("teacher_switch"):
            return student_wrapper, evaluator.teacher_wrapper if "switch_step" in train else None
        return None, None
    finally:
        if dataloader_iter is not None:
            close = getattr(dataloader_iter, "close", None)
            if close is not None:
                close()
        if train_dataloader is not None:
            close = getattr(train_dataloader, "close", None)
            if close is not None:
                close()
        evaluator = teacher_wrapper = student_wrapper = None
        train_dataloader = None
        gc.collect()
        torch.cuda.empty_cache()
