"""AdamW with BF16 parameter shards, BF16 moments and stochastic weight rounding."""

import math

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor


def local_tensor(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def stochastic_bf16_copy_(target, value):
    # Add uniform noise to the discarded 16 mantissa bits in FP32 storage.
    bits = value.view(torch.int32)
    noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, device=bits.device)
    noise.add_(bits).bitwise_and_(-(1 << 16))
    target.copy_(torch.where(torch.isfinite(value), noise.view(torch.float32), value))


class BF16AdamW(torch.optim.Optimizer):
    """Keep durable state in BF16 and bound FP32 update scratch by chunk_size."""

    def __init__(self, params, *, lr, weight_decay, betas=(0.9, 0.999), eps=1e-8, chunk_size=1 << 20):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, betas=betas, eps=eps))
        self.chunk_size = chunk_size

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.dtype != torch.bfloat16 or param.grad.dtype != torch.bfloat16:
                    raise TypeError("BF16AdamW requires BF16 parameters and gradients")
                state = self.state[param]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(param)
                    state["exp_avg_sq"] = torch.zeros_like(param)
                state["step"] += 1
                step = state["step"]
                step_size = group["lr"] / (1.0 - beta1 ** step)
                scale = math.sqrt(1.0 - beta2 ** step)
                decay = 1.0 - group["lr"] * group["weight_decay"]

                tensors = (param, param.grad, state["exp_avg"], state["exp_avg_sq"])
                pieces = [local_tensor(tensor).view(-1).split(self.chunk_size) for tensor in tensors]
                for weight, grad, first, second in zip(*pieces, strict=True):
                    grad = grad.float()
                    m = first.float().lerp_(grad, 1.0 - beta1)
                    v = second.float().mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    first.copy_(m)
                    second.copy_(v)
                    denom = v.sqrt_().div_(scale).add_(group["eps"])
                    update = weight.float().mul_(decay).addcdiv_(m, denom, value=-step_size)
                    stochastic_bf16_copy_(weight, update)


@torch.no_grad()
def clip_sharded_grad_norm_(parameters, max_norm, device):
    """Compute one global norm over a one-dimensional mesh of disjoint shards."""
    gradients = [local_tensor(p.grad) for p in parameters if p.grad is not None]
    local_norms = [torch.linalg.vector_norm(g, dtype=torch.float32) for g in gradients if g.numel()]
    norm_sq = torch.stack(local_norms).square().sum() if local_norms else torch.zeros((), device=device)
    dist.all_reduce(norm_sq)
    norm = norm_sq.sqrt_()
    if not torch.isfinite(norm).item():
        raise RuntimeError("Non-finite DiT gradient norm")
    scale = (max_norm / (norm + 1e-6)).clamp_(max=1.0)
    for grad in gradients:
        grad.mul_(scale)
    return norm
