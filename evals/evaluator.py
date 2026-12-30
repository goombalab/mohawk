from collections import Counter
import gc
import hashlib
from importlib import import_module
import json
import numbers
from pathlib import Path

import pandas
import torch

from utils.config import Config
from utils.distributed import barrier
from utils.logging import logger
from utils.utils import nested_dict_to_table
from utils.weights_utils import load_evaluation_scores, save_training_checkpoint


class Evaluator:
    def __init__(self, cfg, dataloader, student_wrapper):
        self.cfg = cfg

        # Keep reference to other objects
        self.dataloader = dataloader
        self.student_wrapper = student_wrapper

        # Load the evaluation objects
        self.eval_objects = []
        self.score_keys = []
        names = set()
        explicit = set()
        for item in cfg.get("EvalConfig") or []:
            options = dict(item)
            name = options.pop("name", None)
            obj = import_module(f"evals.{item['Evaluation']}").evaluator(cfg=cfg, **options)
            if name is not None:
                obj.name = name
                explicit.add(name)
            # Scheduling and checkpoint frequency do not change the measured metric.
            settings = Config(**options).to_dict(redact=True)
            for key in ("frequency", "save_latest", "save_best", "eval_at_start", "eval_at_end"):
                settings.pop(key, None)
            signature = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()
            self.score_keys.append((obj.name, signature))
            self.eval_objects.append(obj)

        # Keep implicit names stable when multiple evaluations share a metric.
        counts = Counter(name for name, _ in self.score_keys)
        for obj, (name, signature) in zip(self.eval_objects, self.score_keys):
            if counts[name] > 1 and name not in explicit:
                obj.name = f"{name}_{signature[:10]}"
            if obj.name in names:
                raise ValueError(f"Duplicate evaluation name: {name}. Give each evaluation a unique name.")
            names.add(obj.name)

        # Initialize bests
        self.bests = [None] * len(self.eval_objects)
        resume = cfg.get("LoadConfig", {}).get("scheduler")
        if resume:
            scores = load_evaluation_scores(resume.path)
            # Old checkpoints used the list index as the first component.
            legacy = {name: score for (index, name), score in scores.items() if isinstance(index, int)}
            for i, key in enumerate(self.score_keys):
                score = scores.get(key, legacy.get(key[0]) if counts[key[0]] == 1 else None)
                if score is not None:
                    self.bests[i] = {"eval_score": score}

        # Initialize variables
        self.step = 0
    
    def set_step(self, step):
        self.step = step

    def is_my_turn(self, eval_obj, last=False, end_only=False, **kwargs):
        """
        Check if it is time to evaluate
        Args:
            eval_obj: evaluation object
            idx: current index
            train_dataloader: training dataloader
        Returns:
            bool: whether it is time to evaluate
        """
        eval_at_start = eval_obj.eval_at_start and self.step == 0
        eval_at_end = eval_obj.eval_at_end and last
        my_turn = (
            (self.step % eval_obj.frequency == 0)
            and (eval_obj.frequency != torch.inf)
            and (self.step > 0)
        )
        if end_only:
            return eval_at_end and not (my_turn or eval_at_start)
        return my_turn or eval_at_start or eval_at_end

    def write_metrics(self, results, name):
        """
        Write metrics to logger and return them as a dictionary
        Args:
            results: dict of results to write
        Returns:
            metrics: dict of metrics
        """
        metrics = {}
        prefix = f"{name}/" if len(self.eval_objects) > 1 else ""
        for key, value in results.items():
            key = prefix + key
            if isinstance(value, torch.Tensor) and value.numel() == 1:
                value = value.item()
            if isinstance(value, numbers.Number):
                logger.info(f"[EVAL] {key}: {float(value):.6f}")
                metrics[key] = float(value)
            elif type(value) == pandas.DataFrame:
                logger.info(f"[EVAL] {key}: \n {value.to_string()}")
                rows = {
                    f"{prefix}Benchmark/{row[0]}": row[1]["Result"] for row in value.iterrows()
                }
                metrics.update(rows)
            else:
                logger.info(f"[EVAL] {key}: \n {nested_dict_to_table(value)}")
                # logger.info(f"[EVAL] {key}: \n {value}")
        return metrics

    def eval(self, *, teacher_wrapper=None, on_result=None, **kwargs):
        """
        Evaluate the model
        Args:
            student_wrapper: student model
            teacher_wrapper: teacher model
        Returns:
            metrics: dict of metrics
        """
        
        metrics = {}
        pending = []
        for _idx_, eval_obj in enumerate(self.eval_objects):

            # Check if evaluation conditions are met
            if not self.is_my_turn(eval_obj, **kwargs):
                continue

            # EVALUATE
            barrier()
            results = eval_obj(self.student_wrapper, wrapper_teacher=teacher_wrapper, step=self.step)
            barrier()

            # clean up
            torch.cuda.empty_cache()
            gc.collect()


            # RECORD BEST
            current_best = self.bests[_idx_]
            is_best = current_best is None or eval_obj.is_better(
                current_best=current_best,
                new=results,
                )
            if is_best:
                self.bests[_idx_] = results

            # WANDB & LOG
            metrics.update(self.write_metrics(results, eval_obj.name))

            if on_result is not None:
                on_result(eval_obj, results)
            pending.append((eval_obj, results, is_best))

        # Every checkpoint at this step must include all best scores and
        # validation decisions, even if its evaluator ran first.
        for eval_obj, results, is_best in pending:
            # SAVE BEST
            if is_best and eval_obj.save_best:
                eval_score = results["eval_score"]
                logger.info(f"[SAVE] Saving best model with {eval_obj.name} score of {eval_score}")
                self._save_checkpoint(
                    eval_obj=eval_obj,
                    results=results,
                    checkpoint_type="best"
                )

            # SAVE LATEST
            if eval_obj.save_latest:
                eval_score = results["eval_score"]
                logger.info(f"[SAVE] Saving latest model with {eval_obj.name} score of {eval_score}")
                self._save_checkpoint(
                    eval_obj=eval_obj,
                    results=results,
                    checkpoint_type="latest"
                )

        return metrics

    def _save_checkpoint(self, eval_obj, results, checkpoint_type="best"):
        name = f"{checkpoint_type}_{eval_obj.name}"
        target = Path(self.student_wrapper.config.ManagementConfig.paths.save_dir) / name
        return self.save(target, (f"{name}.txt", results))

    def save(self, target=None, report=None):
        target = Path(target or self.student_wrapper.config.ManagementConfig.paths.save_dir)
        scores = {key: float(best["eval_score"])
                  for key, best in zip(self.score_keys, self.bests) if best is not None}
        return save_training_checkpoint(self.student_wrapper, self.dataloader, scores, target, report)
