"""Muon for hidden matrices, with AdamW for all other trainable parameters."""

from collections import deque

import torch
import torch.distributed as dist
from torch import nn


def hidden_matrix_shapes(model):
    # Capture identities before FSDP replaces each original parameter's storage
    # with a flat, possibly empty shard. Tied embeddings are excluded by identity.
    excluded = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding) or name.split(".")[-1] == "lm_head":
            excluded.update(module.parameters())
    return {p: p.shape for p in model.parameters() if p.requires_grad and p.ndim == 2 and p not in excluded}


class MuonAdamW(torch.optim.Optimizer):
    """Present one optimizer to the scheduler, scaler and checkpoint wrappers."""

    def __init__(self, model, cfg, shapes=None):
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError("Muon requires a PyTorch build with torch.optim.Muon")
        if shapes is None:
            shapes = hidden_matrix_shapes(model)
        matrices = [p for p in model.parameters() if p in shapes]
        other = [p for p in model.parameters() if p.requires_grad and p not in shapes]
        if not matrices:
            raise ValueError("Muon requires at least one trainable hidden matrix")
        options = dict(cfg.get("muon", {}))
        options.setdefault("adjust_lr_fn", "match_rms_adamw")
        defaults = dict(lr=cfg.lr, weight_decay=cfg.weight_decay)
        if "ns_coefficients" in options:
            options["ns_coefficients"] = tuple(options["ns_coefficients"])
        self.shards = None
        if any(p.ndim != 2 for p in matrices):
            self.shards = _MatrixShards(model.process_group, matrices, shapes)
        # Native Muon validates two-dimensional parameters at construction.
        # For flat shards, use it to validate settings and supply group defaults.
        self.muon = torch.optim.Muon([{"params": []}] if self.shards else matrices, **(defaults | options))
        groups = [dict(self.muon.param_groups[0], params=matrices)]
        self.adam = None
        if other:
            self.adam = torch.optim.AdamW(other, betas=tuple(cfg.betas), eps=cfg.eps, **defaults)
            groups.extend(self.adam.param_groups)
        super().__init__(groups, defaults)

    def gather_sharded_state(self, gather):
        # FSDP gathers one tensor per state key across an entire flat block.
        # Give both groups the same layout only during this collective. Never
        # materialize a second momentum matrix in the live optimizer.
        local = self.state_dict()
        for key, values in local["state"].items():
            if "momentum_buffer" in values:
                buf = values["momentum_buffer"]
                local["state"][key] = {"exp_avg": buf, "exp_avg_sq": buf.new_zeros(()).expand_as(buf)}
        full = gather(optim_state_dict=local)
        if full:
            for name in full["param_groups"][0]["params"]:
                if name in full["state"]:
                    full["state"][name] = {"momentum_buffer": full["state"][name]["exp_avg"]}
        return full

    def load_state_dict(self, state_dict):
        if "ns_steps" not in state_dict["param_groups"][0]:
            raise ValueError("Cannot restore AdamW state into Muon")
        super().load_state_dict(state_dict)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        # load_state_dict replaces groups and state. Share the current objects
        # so both native optimizers see restored buffers and scheduled rates.
        if self.shards is not None:
            self.shards.step(self.param_groups[0], self.state)
        else:
            self.muon.param_groups = self.param_groups[:1]
            self.muon.state = self.state
            self.muon.step()
        if self.adam:
            self.adam.param_groups = self.param_groups[1:]
            self.adam.state = self.state
            self.adam.step()
        return loss


class _MatrixShards:
    """Keep momentum sharded, routing each complete update to one worker."""

    def __init__(self, group, params, shapes):
        try:
            from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz
        except ImportError as exc:
            raise RuntimeError("This PyTorch build lacks the Muon helpers required for FSDP") from exc

        self.adjust_lr = _adjust_lr
        self.orthogonalize = _zeropower_via_newtonschulz
        self.group = group
        self.device = params[0].device
        if self.device.type == "cpu" and dist.get_backend(group) == "nccl":
            raise ValueError("Muon does not support FSDP CPU offload with NCCL")
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        local = torch.tensor([p.numel() for p in params], device=self.device)
        sizes = [torch.empty_like(local) for _ in range(self.world_size)]
        dist.all_gather(sizes, local, group=group)
        self.counts = dict(zip(params, torch.stack(sizes, 1).tolist()))
        self.shapes = shapes
        for p, counts in self.counts.items():
            if sum(counts) != shapes[p].numel():
                raise ValueError("Muon requires contiguous FSDP shards of each original parameter")

    def _rounds(self, params):
        # A rank with no shard also has no grad. Agree on the active set before
        # assigning work so unused parameters get neither momentum nor decay.
        mask = torch.tensor([p.grad is not None for p in params], device=self.device, dtype=torch.int32)
        dist.all_reduce(mask, op=dist.ReduceOp.MAX, group=self.group)
        active = [p for p, used in zip(params, mask.tolist()) if used]
        return _schedule(active, self.shapes, self.world_size)

    def _exchange(self, data, send, recv):
        result = data.new_empty(sum(recv))
        work = dist.all_to_all_single(result, data, recv, send, group=self.group, async_op=True)
        return result, work

    def _dispatch(self, params, group, state):
        # One destination per matrix. Concatenating incoming pieces in source
        # rank order restores FSDP's original flattened matrix.
        pieces = []
        send = [0] * self.world_size
        recv = [0] * self.world_size
        shape = None
        for worker, p in enumerate(params):
            if p is None:
                continue
            if worker == self.rank:
                recv = self.counts[p]
                shape = self.shapes[p]
            send[worker] = p.numel()
            if not p.numel():
                continue
            if p.grad is None:
                pieces.append(torch.zeros_like(p, dtype=torch.bfloat16))
                continue
            buffers = state[p]
            if "momentum_buffer" not in buffers:
                buffers["momentum_buffer"] = torch.zeros_like(p)
            buf = buffers["momentum_buffer"]
            momentum = group["momentum"]
            buf.lerp_(p.grad, 1 - momentum)
            update = p.grad.lerp(buf, momentum) if group["nesterov"] else buf
            pieces.append(update.bfloat16().flatten())

        data = torch.cat(pieces) if pieces else torch.empty(0, device=self.device, dtype=torch.bfloat16)
        full, work = self._exchange(data, send, recv)
        return params, send, recv, full.view(shape) if shape is not None else full, work

    def _compute(self, batch, group):
        inputs = []
        for _, _, _, matrix, work in batch:
            work.wait()
            inputs.append(matrix)
        if len(inputs) == 2 and inputs[0].ndim == 2 and inputs[0].shape == inputs[1].shape:
            directions = _batched_direction(inputs, group)
        else:
            directions = [
                self.orthogonalize(x, group["ns_coefficients"], group["ns_steps"], group["eps"])
                if x.numel() else x for x in inputs
            ]
        results = []
        for (params, send, recv, _, _), direction in zip(batch, directions):
            # Reverse the original routing to return only the slices needed locally.
            data, work = self._exchange(direction.reshape(-1), recv, send)
            results.append((params, data.split(send), work))
        return results

    def _apply(self, results, group):
        for params, pieces, work in results:
            work.wait()
            for p, piece in zip(params, pieces):
                if p is None or p.grad is None:
                    continue
                lr = group["lr"]
                p.mul_(1 - lr * group["weight_decay"])
                p.add_(piece.view_as(p), alpha=-self.adjust_lr(lr, group["adjust_lr_fn"], self.shapes[p]))

    def step(self, group, state):
        # Prefetch the next pair on the collective stream. Delay consuming
        # returned slices until the next pair's computation has been enqueued.
        rounds = self._rounds(group["params"])
        pending = deque()
        results = []
        for start in range(0, len(rounds), 2):
            pending.append([self._dispatch(row, group, state) for row in rounds[start:start + 2]])
            if len(pending) == 2:
                current = self._compute(pending.popleft(), group)
                self._apply(results, group)
                results = current
        if pending:
            current = self._compute(pending.popleft(), group)
            self._apply(results, group)
            self._apply(current, group)


def _schedule(params, shapes, workers):
    """Deal similarly sized matrices across ranks, reversing every other row."""
    def cost(p):
        shape = shapes[p]
        return shape.numel() * min(shape), shape

    ordered = sorted(params, key=cost, reverse=True)
    rows = []
    for start in range(0, len(ordered), workers):
        row = ordered[start:start + workers]
        row.extend([None] * (workers - len(row)))
        rows.append(row[::-1] if len(rows) % 2 else row)
    return rows


def _batched_direction(inputs, group):
    """Batched equivalent of PyTorch Muon's quintic Newton-Schulz iteration."""
    a, b, c = group["ns_coefficients"]
    x = torch.stack(inputs)
    transpose = x.size(1) > x.size(2)
    if transpose:
        x = x.mT
    # Keep the native per-matrix norm reduction and BF16 rounding points.
    norms = torch.stack([matrix.norm() for matrix in x])
    x.div_(norms.clamp_min(group["eps"])[:, None, None])
    for _ in range(group["ns_steps"]):
        gram = x @ x.mT
        polynomial = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, polynomial, x, beta=a)
    return (x.mT if transpose else x).unbind()
