"""Train the complete BF16 Wan2.2 TI2V-5B DiT using eight-way FSDP2."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs, set_seed
from diffsynth.utils.data import save_video
from torch.distributed.device_mesh import init_device_mesh
from torch.utils.data import DataLoader

from bf16_adamw import BF16AdamW, clip_sharded_grad_norm_
from large_dit import LargeBridge, check_memory_budget, configure_memory_budget, load_dit, save_dit
from proxy_types import PROXY_TYPES
from solar_pairs import read_clip, read_ref
from step_metrics import StepLogger, collect_step_metrics
from train_bridge import collate_pairs, load_config, setup_data, validate_video_shape
from validation import load_validation_cases, render_validation_case, validation_video_record

DEFAULT_CONFIG = "configs/train_magpie_large_b32.json"


def load_large_config(path, stage=None):
    cfg = load_config(path, stage)
    if stage == "full":
        cfg.pop("init_lora")
        cfg["init_dit"] = str(Path(cfg["curriculum"]["short"]["output_dir"]) / "last")
    validate_video_shape(cfg)
    return cfg


@torch.no_grad()
def validate(model, cfg, cases, checkpoint=None):
    if not cases:
        return {}
    rank, world_size = dist.get_rank(), dist.get_world_size()
    frames_per_video = cfg["source_frames"]
    model.eval()
    try:
        torch.cuda.reset_peak_memory_stats(model.pipe.device)
        if checkpoint is not None:
            step = int(checkpoint.name.split("-")[-1])
            out = checkpoint.parent / "validation" / checkpoint.name
            staging = out.with_name(f".{out.name}.incomplete")
            names = [f"{case[1].name}.mp4" for case in cases]
            if len(set(names)) != len(names):
                raise ValueError("Validation output filenames must be unique")
            if rank == 0:
                if out.exists():
                    raise FileExistsError(out)
                staging.mkdir(parents=True)
            dist.barrier()
        for offset in range(0, len(cases), world_size):
            index = offset + rank
            # FSDP requires all ranks to participate in each forward collective.
            case = cases[min(index, len(cases) - 1)]
            frames = render_validation_case(model, cfg, case)
            if checkpoint is not None and index < len(cases):
                save_video(frames, str(staging / names[index]), fps=cfg["fps"], quality=5)
            del frames
        if checkpoint is not None:
            dist.barrier()
            if rank == 0:
                rows = [validation_video_record(case, name) for case, name in zip(cases, names, strict=True)]
                metadata = {
                    "optimizer_step": step, "dit": str(checkpoint.resolve()),
                    "denoiser_steps": 1, "frames": frames_per_video, "fps": cfg["fps"], "cases": rows,
                }
                (staging / "cases.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
                )
                os.rename(staging, out)
                print(f"Validation step {step}: saved {len(cases)} videos to {out}", flush=True)
            dist.barrier()
        return check_memory_budget(model.pipe.device, cfg["memory_limit_gib"])
    finally:
        model.train()
        model.pipe.vae.eval()
        model.pipe.text_encoder.eval()


def run_steps(cfg, accelerator, out, logger, probe_steps):
    if accelerator.num_processes != 8:
        raise ValueError("This configuration requires eight ranks on one node")
    if (cfg["micro_batch_size"], cfg["gradient_accumulation_steps"], cfg["global_batch_size"]) != (4, 1, 32):
        raise ValueError("Expected micro-batch 4, accumulation 1 and global batch 32")
    device = accelerator.device
    configure_memory_budget(device, cfg["memory_limit_gib"])
    set_seed(cfg["seed"], device_specific=True)
    validation = cfg.get("validation")
    cases = load_validation_cases(validation, default_proxy_type=cfg.get("default_proxy_type")) if validation else []
    data = setup_data(cfg)
    loader = accelerator.prepare(DataLoader(
        data, batch_size=cfg["micro_batch_size"], shuffle=True,
        drop_last=cfg.get("drop_last", False), collate_fn=collate_pairs,
        num_workers=cfg["data_workers"], persistent_workers=cfg["data_workers"] > 0,
        generator=torch.Generator().manual_seed(cfg["seed"]),
    ))
    mesh = init_device_mesh("cuda", (accelerator.num_processes,))
    model = LargeBridge(cfg, device, mesh=mesh)
    if cfg.get("init_dit") and (not probe_steps or (Path(cfg["init_dit"]) / ".metadata").is_file()):
        load_dit(model, cfg["init_dit"])
    parameters = list(model.denoiser.parameters())
    optimizer = BF16AdamW(parameters, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    model.train()
    model.pipe.vae.eval()
    model.pipe.text_encoder.eval()
    limit = probe_steps or cfg["max_steps"]
    if accelerator.is_main_process:
        if not probe_steps:
            (out / "training_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        print(
            f"{cfg['stage']} · {len(data)} samples · {sum(p.numel() for p in parameters):,} trainable DiT parameters "
            f"· {cfg['learning_rate']:.2g} LR · 8 GPUs × 4 samples · {cfg['memory_limit_gib']} GiB target",
            flush=True,
        )
    started_at = time.monotonic()
    step_started_at = started_at
    step = 0
    for epoch in range(cfg["epochs"]):
        loader.set_epoch(epoch)
        for pairs in loader:
            torch.cuda.reset_peak_memory_stats(device)
            with accelerator.autocast():
                loss, progress = model(pairs, return_progress=True)
            accelerator.backward(loss)
            grad_norm = clip_sharded_grad_norm_(parameters, cfg["gradient_clip"], device)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            step += 1
            memory = check_memory_budget(device, cfg["memory_limit_gib"])
            metrics = collect_step_metrics(
                accelerator, [(loss.detach(), progress, len(pairs), sum(len(p["target"]) for p in pairs))],
                grad_norm,
            )
            if not math.isfinite(metrics["bridge_loss"]):
                raise RuntimeError(f"Non-finite loss at step {step}")
            now = time.monotonic()
            elapsed = now - started_at
            step_time = max(now - step_started_at, 1e-9)
            if logger is not None:
                logger.record({
                    **metrics, **memory, "step": step, "epoch": epoch + 1,
                    "learning_rate": cfg["learning_rate"], "step_time_s": step_time, "elapsed_s": elapsed,
                    "samples_per_s": metrics["samples"] / step_time,
                })
            if (probe_steps or step == 1 or step % cfg["log_every"] == 0) and accelerator.is_main_process:
                print(f"step={step} loss={metrics['bridge_loss']:.6f} "
                      f"estimated_peak={memory['gpu_estimated_peak_device_gib']:.2f} GiB", flush=True)
            if not probe_steps and step % cfg["save_every"] == 0:
                checkpoint = out / f"step-{step:06d}"
                save_dit(model, checkpoint)
                val_memory = validate(model, cfg, cases, checkpoint)
                if val_memory and accelerator.is_main_process:
                    print(f"Validation estimated peak {val_memory['gpu_estimated_peak_device_gib']:.2f} GiB", flush=True)
            step_started_at = time.monotonic()
            if step == limit:
                break
        if step == limit:
            break
    if step != limit:
        raise RuntimeError(f"Stage ended at step {step}, expected {limit}")
    if probe_steps:
        val_memory = validate(model, cfg, cases)
        if accelerator.is_main_process:
            print(f"PREFLIGHT OK · {step} in-memory updates · validation memory {val_memory}", flush=True)
    elif step % cfg["save_every"] == 0:
        if dist.get_rank() == 0:
            (out / "last").symlink_to(f"step-{step:06d}", target_is_directory=True)
        dist.barrier()
    else:
        save_dit(model, out / "last")


def train(cfg, probe_steps=0):
    accelerator = Accelerator(
        mixed_precision="bf16",
        kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(minutes=30))],
    )
    if accelerator.device.type != "cuda":
        raise ValueError("Full DiT training requires CUDA")
    out = Path(cfg["output_dir"])
    if not probe_steps and accelerator.is_main_process:
        out.mkdir(parents=True, exist_ok=False)
    accelerator.wait_for_everyone()
    logger = StepLogger(out, cfg["stage"]) if accelerator.is_main_process and not probe_steps else nullcontext()
    with logger as step_logger:
        run_steps(cfg, accelerator, out, step_logger, probe_steps)
    accelerator.end_training()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    modes = parser.add_subparsers(dest="mode", required=True)
    training = modes.add_parser("train")
    probe = modes.add_parser("preflight")
    for mode in (training, probe):
        mode.add_argument("--stage", choices=("short", "full"), required=True)
    probe.add_argument("--steps", type=int, default=2)
    render = modes.add_parser("render")
    render.add_argument("--checkpoint", required=True)
    render.add_argument("--proxy", required=True)
    render.add_argument("--reference", required=True)
    render.add_argument("--prompt", required=True)
    render.add_argument("--proxy-type", choices=tuple(PROXY_TYPES))
    render.add_argument("--output", required=True)
    render.add_argument("--steps", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    cfg = load_large_config(args.config, getattr(args, "stage", None))
    if args.mode == "train":
        if cfg.get("init_dit") and not (Path(cfg["init_dit"]) / ".metadata").is_file():
            raise FileNotFoundError(f"Stage two needs the short-stage DiT: {cfg['init_dit']}")
        train(cfg)
    elif args.mode == "preflight":
        if not 1 <= args.steps <= cfg["max_steps"]:
            parser.error("--steps must be between 1 and this stage's max_steps")
        train(cfg, args.steps)
    else:
        size = (cfg["width"], cfg["height"])
        proxy_type = args.proxy_type or cfg.get("default_proxy_type")
        proxy, _ = read_clip(
            args.proxy, cfg["source_frames"], size, cfg["fps"], require_full_clip=True, proxy_type=proxy_type,
        )
        reference = read_ref(args.reference, size)
        model = LargeBridge(cfg, torch.device("cuda")).eval()
        load_dit(model, args.checkpoint)
        frames = model.render(proxy, reference, args.prompt, args.steps, proxy_type=proxy_type)
        save_video(frames, args.output, fps=cfg["fps"], quality=5)


if __name__ == "__main__":
    main()
