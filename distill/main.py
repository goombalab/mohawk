import contextlib
import gc

import torch

from dataloaders import setup_dataloader

from utils.distributed import get_device, world_size
from utils.weights_utils import restore_dataloader_state, restore_training_state
from utils.logging import TrainingMetrics, logger, wandb
from evals.evaluator import Evaluator
from utils.utils import set_seed
from distill.distill_steps.registry import Registry
from distill.teacher_switch import record_validation, restore_teacher
from distill.schedule import configure_schedule, data_metrics, phase_complete
from utils.init_model import init_student, load_teacher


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
            train.model_dtype = "float32"
        train_dataloader = setup_dataloader(data_cfg=cfg.TrainDataConfig)
        distill_step = Registry(cfg.DistillConfig,
                                assistant_only_loss=getattr(train_dataloader, "assistant_only_loss", False))
        if distill_step.layerwise:
            train.find_unused_parameters = True
        batch_size = train_dataloader.batch_size
        if ("steps" not in train or "accumulation_steps" not in train
                or train.accumulation_steps * batch_size * world_size != train.effective_batch_size):
            configure_schedule(train, batch_size, train_dataloader.max_seq_len)
        steps, accumulation_steps = train.steps, train.accumulation_steps
        train.n_batches = train.get("total_steps", steps) * accumulation_steps

        if hasattr(cfg.LoadConfig, "dataloader"):
            restore_dataloader_state(cfg.LoadConfig.dataloader.path, train_dataloader)
        dataloader_iter = iter(train_dataloader)

        restore_teacher(cfg)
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
        )

        validation = None
        if train.get("teacher_switch", {}).get("mode") == "plateau":
            # The switch policy appends its held-out evaluation after user evaluations.
            for settings, obj in zip(cfg.get('EvalConfig') or [], evaluator.eval_objects):
                if settings["Evaluation"] == "distillation":
                    validation = obj
            if validation is not None and "switch_step" in train:
                validation.frequency = torch.inf

        def on_result(obj, results):
            if obj is validation and record_validation(train, evaluator.step, results["validation_ce"]):
                validation.frequency = torch.inf

        resume = cfg.get("LoadConfig", {}).get("scheduler")
        if resume:
            restore_training_state(resume.path, student_wrapper)

        # Start training
        logger.info(f"[{TAG}] Training started.")
        wandb.define_metric("Data/tokens_seen")
        wandb.define_metric("Train/_" + cfg.DistillConfig.type, step_metric="Data/tokens_seen")
        progress = TrainingMetrics(TAG, device, distill_step.finalize_score)
        scheduler = student_wrapper.scheduler
        evaluator.set_step(scheduler.last_epoch)
        if scheduler.last_epoch == 0:
            wandb.log(evaluator.eval(teacher_wrapper=teacher_wrapper, on_result=on_result))
        evaluated_end = phase_complete(train, scheduler)
        while not phase_complete(train, scheduler):
            step = scheduler.last_epoch
            scores = []
            # Forward & Backward
            progress.start_step()
            update = distill_step.microbatches(
                dataloader_iter, train, student_wrapper, teacher=teacher_wrapper,
                cfg=cfg, tokenizer=train_dataloader.tokenizer,
            )
            if update is None:
                break
            for micro_step, (batch, options) in enumerate(update):
                sync_context = (
                    student_wrapper.no_sync()
                    if not distill_step.layerwise and micro_step < accumulation_steps - 1
                    else contextlib.nullcontext()
                )
                with sync_context:
                    score = distill_step(batch, student_wrapper, teacher_wrapper, cfg,
                                         tokenizer=train_dataloader.tokenizer, **options)
                scores.extend(score)

            # Step
            if cfg.OptimizerConfig.get("max_grad_norm"):
                student_wrapper.clip_grad_norm(cfg.OptimizerConfig.max_grad_norm)
            student_wrapper.step()
            if scheduler.last_epoch == step:
                # A GradScaler overflow consumed data without applying an update.
                continue

            avg_score = progress.finish_step(scores, step, scheduler.num_steps)

            # Evaluate
            evaluator.set_step(scheduler.last_epoch)
            evaluated_end = phase_complete(train, scheduler)
            metrics = evaluator.eval(teacher_wrapper=teacher_wrapper, on_result=on_result, last=evaluated_end)
            if train.get("switch_step") == scheduler.last_epoch:
                teacher_wrapper = None
                gc.collect()
                torch.cuda.empty_cache()
                restore_teacher(cfg)
                teacher_wrapper = load_teacher(cfg)

            # Record metrics
            metrics["Train/_"+cfg.DistillConfig.type] = metrics["Train/"+cfg.DistillConfig.type] = avg_score
            metrics["Train/lr"] = student_wrapper.optimizer.param_groups[-1]["lr"]
            metrics.update(data_metrics(train, scheduler, train_dataloader.max_seq_len))
            wandb.log(metrics)

        if not evaluated_end:
            # The final group contained no targets or overflowed. The last
            # optimizer update has already run its periodic evaluations.
            metrics = evaluator.eval(teacher_wrapper=teacher_wrapper, on_result=on_result, last=True, end_only=True)
            metrics.update(data_metrics(train, scheduler, train_dataloader.max_seq_len))
            wandb.log(metrics)
        saved_dir = evaluator.save()
        logger.info(f'[TRAIN] Training finished.\nWeights saved in {saved_dir}')
        if train.get("teacher_switch"):
            return student_wrapper, teacher_wrapper if "switch_step" in train else None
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
