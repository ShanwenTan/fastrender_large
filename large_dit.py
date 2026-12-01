"""Wan DiT sharding, checkpoints and the per-device CUDA memory budget."""

import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from train_bridge import ProxyBridge

GIB = 1024 ** 3


class WanDenoiser(nn.Module):
    """Keep DiffSynth's function-style Wan forward inside FSDP root hooks."""

    def __init__(self, dit, model_fn):
        super().__init__()
        self.dit = dit
        self.model_fn = model_fn

    def forward(self, inputs, timestep, context):
        return self.model_fn(
            dit=self.dit, latents=inputs, timestep=timestep, context=context,
            fuse_vae_embedding_in_latents=True, use_gradient_checkpointing=False,
        )


class LargeBridge(ProxyBridge):
    def __init__(self, cfg, device, *, mesh=None):
        super().__init__(cfg, device, use_lora=False)
        dit = self.pipe.dit
        self.pipe.dit = None
        self.denoiser = WanDenoiser(dit, self.pipe.model_fn)
        if mesh is not None:
            dit.requires_grad_(True)
            if any(p.dtype != torch.bfloat16 for p in dit.parameters()):
                raise TypeError("Expected the Wan DiT parameters to load in BF16")
            policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
            for index, block in enumerate(dit.blocks):
                block = checkpoint_wrapper(block)
                dit.blocks[index] = fully_shard(block, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
            fully_shard(self.denoiser, mesh=mesh, mp_policy=policy, reshard_after_forward=True)

    def predict_velocity(self, inputs, timestep, context, checkpoint):
        return self.denoiser(inputs, timestep, context)


def configure_memory_budget(device, limit_gib):
    total = torch.cuda.get_device_properties(device).total_memory / GIB
    # NCCL, CUDA contexts and other non-PyTorch allocations need separate room.
    if not 3 < limit_gib <= total:
        raise ValueError(f"Invalid memory budget {limit_gib} GiB for a {total:.2f} GiB GPU")
    torch.cuda.set_per_process_memory_fraction((limit_gib - 3) / total, device)


def check_memory_budget(device, limit_gib):
    free, total = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    outside_allocator = max(0, total - free - reserved)
    measurements = torch.tensor([
        torch.cuda.max_memory_allocated(device) / GIB,
        torch.cuda.max_memory_reserved(device) / GIB,
        (torch.cuda.max_memory_reserved(device) + outside_allocator) / GIB,
    ], device=device, dtype=torch.float32)
    dist.all_reduce(measurements, op=dist.ReduceOp.MAX)
    allocated, max_reserved, estimated_device_used = measurements.tolist()
    if estimated_device_used > limit_gib:
        raise torch.OutOfMemoryError(
            f"Estimated per-GPU device use {estimated_device_used:.2f} GiB exceeded {limit_gib:.2f} GiB"
        )
    return {
        "gpu_peak_allocated_gib": allocated,
        "gpu_peak_reserved_gib": max_reserved,
        "gpu_estimated_peak_device_gib": estimated_device_used,
    }


def save_dit(model, path):
    path = Path(path)
    staging = path.with_name(f".{path.name}.incomplete")
    if dist.get_rank() == 0:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        staging.mkdir()
    dist.barrier()
    dcp.save({"dit": model.denoiser.dit.state_dict()}, checkpoint_id=staging)
    if dist.get_rank() == 0:
        os.rename(staging, path)
    dist.barrier()


def load_dit(model, path):
    path = Path(path)
    if not (path / ".metadata").is_file():
        raise FileNotFoundError(f"DiT checkpoint is incomplete or missing: {path}")
    state = {"dit": model.denoiser.dit.state_dict()}
    dcp.load(state, checkpoint_id=path)
    model.denoiser.dit.load_state_dict(state["dit"], strict=True)
