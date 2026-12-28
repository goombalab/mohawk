import os
import tempfile
from pathlib import Path
from contextlib import contextmanager
import torch
import pandas
import numbers
from utils.weights_utils import DATALOADER_STATE, publish_checkpoint, save_training_state
from utils.config import checkpoint_dir
from utils.logging import logger
from utils.distributed import barrier, is_master
from importlib import import_module
from utils.utils import nested_dict_to_table
import gc

@contextmanager
def checkpoint_step():
    """Do not let other ranks continue after a rank-local write failure."""
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    if torch.distributed.is_initialized():
        errors = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(errors, repr(error) if error else None)
        if not error and any(errors):
            raise RuntimeError(f"Checkpoint failed on a peer: {errors}")
    if error:
        raise error


class Evaluator:
    def __init__(
            self, 
            cfg,
            dataloader, 
            student_wrapper, 
            teacher_wrapper,
            ):

        self.cfg = cfg

        # Keep reference to other objects
        self.dataloader = dataloader
        self.student_wrapper = student_wrapper
        self.teacher_wrapper = teacher_wrapper

        # Load the evaluation objects
        self.eval_objects = [
            import_module(f"evals.{item['Evaluation']}").evaluator(
                cfg=cfg, **item
                )
            for item in (cfg.EvalConfig or [])
            ]

        # Initialize bests
        self.bests = [None] * len(self.eval_objects)
        resume = cfg.get("LoadConfig", {}).get("scheduler")
        if resume:
            path = checkpoint_dir(resume.path) / "evaluation.pth"
            if os.path.isfile(path):
                scores = torch.load(path, map_location="cpu", weights_only=True)
                for i, obj in enumerate(self.eval_objects):
                    key = (i, obj.name)
                    if key in scores:
                        self.bests[i] = {"eval_score": scores[key]}

        # Initialize variables
        self.step = 0
    
    def increment_step(self):
        self.step += 1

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

    def write_metrics(self, results):
        """
        Write metrics to logger and return them as a dictionary
        Args:
            results: dict of results to write
        Returns:
            metrics: dict of metrics
        """
        metrics = {}
        # WANDB & LOG
        for key, value in results.items():
            if isinstance(value, torch.Tensor) and value.numel() == 1:
                value = value.item()
            if isinstance(value, numbers.Number):
                logger.info(f"[EVAL] {key}: {float(value):.6f}")
                metrics[key] = float(value)
            elif type(value) == pandas.DataFrame:
                logger.info(f"[EVAL] {key}: \n {value.to_string()}")
                rows = {
                    f"Benchmark/{row[0]}": row[1]["Result"] for row in value.iterrows()
                }
                # NOTE: Benchmark_AVG is already included (overriden)
                metrics.update(rows)
            else:
                logger.info(f"[EVAL] {key}: \n {nested_dict_to_table(value)}")
                # logger.info(f"[EVAL] {key}: \n {value}")
        return metrics

    def eval(self, **kwargs):
        """
        Evaluate the model
        Args:
            student_wrapper: student model
            teacher_wrapper: teacher model
        Returns:
            metrics: dict of metrics
        """
        
        metrics = {}
        for _idx_, eval_obj in enumerate(self.eval_objects):

            # Check if evaluation conditions are met
            if not self.is_my_turn(eval_obj, **kwargs):
                continue

            # EVALUATE
            barrier()
            results = eval_obj(self.student_wrapper, wrapper_teacher=self.teacher_wrapper, step=self.step)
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
            metrics.update(self.write_metrics(results))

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
        with checkpoint_step():
            if is_master:
                target.mkdir(parents=True, exist_ok=True)
                staging = tempfile.TemporaryDirectory(dir=target)
        directory = self.student_wrapper.broadcast(staging.name if is_master else None)
        try:
            with checkpoint_step():
                self.student_wrapper.write_checkpoint_files(directory)
                self._save_progress(directory)
            with checkpoint_step():
                if is_master:
                    if report is not None:
                        name, results = report
                        (Path(directory) / name).write_text(str(results))
                    publish_checkpoint(Path(directory), target)
        finally:
            if is_master:
                staging.cleanup()
        return str(target)

    def _save_progress(self, saved_dir):
        if is_master:
            scores = {(i, obj.name): float(self.bests[i]["eval_score"])
                      for i, obj in enumerate(self.eval_objects) if self.bests[i] is not None}
            torch.save(scores, os.path.join(saved_dir, "evaluation.pth"))
        save_training_state(saved_dir, self.student_wrapper)
        # Save dataloader state
        try:
            dataloader_state = self.dataloader.state_dict()
        except NotImplementedError:
            logger.warning(
                "[SAVE] Dataloader state is not implemented for this loader; "
                f"skipping dataloader_state_dict.pth for {saved_dir}."
            )
        else:
            torch.save(
                dataloader_state,
                os.path.join(saved_dir, DATALOADER_STATE)
            )
