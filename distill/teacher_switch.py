"""Teacher handoff policy and checkpointed validation history."""
import math

from dataloaders import reserve_validation, sequence_length
from utils.checkpoints import load_checkpoint_config
from utils.config import Config


def configure_teacher_switch(configs):
    """Keep one schedule across knowledge distillation phases and reserve validation data."""
    for i, cfg in enumerate(configs):
        train = cfg.TrainConfig
        switch = train.get("teacher_switch")
        if not switch:
            continue
        if (i + 1 >= len(configs) or cfg.DistillConfig.type != "knowledge_distillation"
                or configs[i + 1].DistillConfig.type != "knowledge_distillation"
                or cfg.TeacherConfig.dir == configs[i + 1].TeacherConfig.dir):
            raise ValueError("Teacher switching requires two knowledge distillation phases with different teachers")
        next_phase = configs[i + 1]
        if next_phase.OptimizerConfig != cfg.OptimizerConfig:
            raise ValueError("Teacher switching requires one optimizer schedule")
        train.total_steps = train.steps + next_phase.TrainConfig.steps
        if next_phase.TrainConfig.get("continue_optimizer", True) or next_phase.LoadConfig.get("scheduler"):
            next_phase.TrainConfig.total_steps = train.total_steps
        length = sequence_length(cfg.TrainDataConfig)
        next_phase.TrainConfig.previous_tokens = train.steps * train.effective_batch_size * length
        train.next_teacher = next_phase.TeacherConfig
        resume = cfg.LoadConfig.get("scheduler")
        if resume:
            # A pipeline overlay has the original settings, while the periodic
            # checkpoint records validation history and the actual switch step.
            saved = load_checkpoint_config(resume.path).TrainConfig
            if (saved.get("next_teacher", {}).get("dir") != train.next_teacher.dir
                    or saved.get("teacher_switch", {}).get("mode") != switch.mode):
                raise ValueError("Teacher switch configuration differs from the resumed checkpoint")
            for key in ("best", "stale"):
                if key in saved.teacher_switch:
                    switch[key] = saved.teacher_switch[key]
            if "switch_step" in saved:
                train.switch_step = saved.switch_step
        if switch.mode == "fixed":
            continue
        if switch.mode != "plateau" or not math.isfinite(switch.min_delta) or switch.min_delta < 0:
            raise ValueError("Invalid teacher switch mode or min_delta")
        for key in ("interval", "patience", "validation_sequences"):
            if type(switch[key]) is not int or switch[key] < 1:
                raise ValueError(f"teacher_switch.{key} must be a positive integer")
        if train.steps > switch.interval * (switch.patience + 1):
            validation = reserve_validation(cfg.TrainDataConfig, configs, switch.validation_sequences)
            cfg.EvalConfig.append(Config(Evaluation="distillation", frequency=switch.interval,
                                         DataConfig=validation,
                                         save_latest=switch.get("save_latest", False),
                                         save_best=switch.get("save_best", False)))


def record_validation(train, step, score):
    """Record the decision before a periodic checkpoint can be saved."""
    if "switch_step" in train:
        return True
    switch = train.teacher_switch
    if score < switch.get("best", float("inf")) - switch.min_delta:
        switch.best, switch.stale = score, 0
    else:
        switch.stale = switch.get("stale", 0) + 1
    if switch.stale >= switch.patience and step < train.steps:
        train.switch_step = step
        return True
    return False


def restore_teacher(cfg):
    if "switch_step" in cfg.TrainConfig:
        cfg.TeacherConfig = cfg.TrainConfig.next_teacher
