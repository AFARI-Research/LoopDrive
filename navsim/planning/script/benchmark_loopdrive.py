"""Measure LoopDrive inference compute, latency, and memory."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import navsim
from omegaconf import OmegaConf
import torch
from torch.utils.flop_counter import FlopCounterMode

from .evaluate_loopdrive import evaluation_loader, load_agent


def is_attention(module):
    """Identify attention modules whose matmuls are excluded."""
    name = type(module).__name__.lower()
    return "attention" in name or "attn" in name


@torch.no_grad()
def count_macs(model, features):
    """Count one multiply-add as one operation and exclude attention matrices."""
    previous_fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    with FlopCounterMode(display=False) as counter:
        model(features)
    torch.backends.mha.set_fastpath_enabled(previous_fastpath)

    counts = counter.get_flop_counts()
    global_counts = counts["Global"]
    full = sum(global_counts.values())
    attention = sum(n for op, n in global_counts.items() if "scaled_dot_product" in op.__name__)
    for scope, ops in counts.items():
        parts = scope.split(".")[1:]
        if not parts or not is_attention(model.get_submodule(".".join(parts))):
            continue
        # Count an explicit matmul once, at its outermost attention module.
        if any(is_attention(model.get_submodule(".".join(parts[:index]))) for index in range(1, len(parts))):
            continue
        attention += sum(n for op, n in ops.items() if op.__name__ in ("bmm", "baddbmm"))
    return (full - attention) / 2e9


@torch.inference_mode()
def measure(model, features, warmup, iterations):
    """Measure complete forward passes after warm-up with data already on device."""
    for _ in range(warmup):
        model(features)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    elapsed_ms = []
    for _ in range(iterations):
        start = perf_counter()
        model(features)
        torch.cuda.synchronize()
        elapsed_ms.append((perf_counter() - start) * 1e3)
    return median(elapsed_ms), torch.cuda.max_memory_allocated() / 2**20


def main():
    """Benchmark one labelled input from the official navtest data layout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--dino", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--token")
    parser.add_argument("--warmup", default=10, type=int)
    parser.add_argument("--iterations", default=50, type=int)
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    if config.benchmark != "navtest" or min(args.warmup, args.iterations) < 1:
        parser.error("Use the navtest config and positive timing counts.")
    layout = OmegaConf.load(args.data)[config.benchmark]
    upstream = Path(navsim.__file__).resolve().parent.parent
    agent = load_agent(config, args.dino, args.checkpoint).float().eval()
    loader = evaluation_loader(layout, agent, config.benchmark, upstream)
    if len(loader.tokens) != config.evaluation_scenes:
        raise ValueError("Expected the complete official navtest split.")
    token = args.token or min(loader.tokens)
    scene = loader.get_agent_input_from_token(token)
    batch = {name: value.unsqueeze(0).float() for name, value in agent.feature_builder.compute_features(scene).items()}
    gmac = count_macs(agent.model, batch)
    model = agent.model.to("cuda")
    latency, peak = measure(model, {name: value.to("cuda") for name, value in batch.items()},
                            args.warmup, args.iterations)
    print(json.dumps({
        "checkpoint": str(args.checkpoint),
        "token": token,
        "image_shape": list(batch["image"].shape),
        "dtype": "float32",
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "encoder_count": config.encoder_count,
        "trajectory_count": config.trajectory_count,
        "parameters": sum(p.numel() for p in model.parameters()),
        "gflops": gmac,
        "latency_ms_median": latency,
        "peak_memory_mib": peak,
        "warmup": args.warmup,
        "iterations": args.iterations,
    }, indent=2))


if __name__ == "__main__":
    main()
