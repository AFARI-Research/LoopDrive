"""Distill the five-segment LoopDrive encoder from a frozen DINOv2 teacher."""

import argparse
import io
import math
import os
from pathlib import Path

from einops import rearrange
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from navsim.agents.drivoR.drivor_model import make_image_backbone
from navsim.agents.loopdrive.encoder import COUNT_RANGES, SegmentLoop, teacher_at
from navsim.agents.loopdrive.model import planner_config


W, H = 1148, 672
N_SCENE, N_PREFIX, SCENE_STD = 16, 21, 0.02
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def centre_box(w, h, ratio):
    if w / h > ratio:
        cw, ch = h * ratio, h
    else:
        cw, ch = w, w / ratio
    return ((w - cw) / 2, (h - ch) / 2, (w + cw) / 2, (h + ch) / 2)


def random_box(w, h, ratio, scale=(0.25, 1.0)):
    area, lo, hi = w * h, math.log(ratio * 3 / 4), math.log(ratio * 4 / 3)
    for _ in range(10):
        a = area * (scale[0] + (scale[1] - scale[0]) * float(torch.rand(())))
        r = math.exp(lo + (hi - lo) * float(torch.rand(())))
        cw, ch = math.sqrt(a * r), math.sqrt(a / r)
        if cw <= w and ch <= h:
            x0, y0 = float(torch.rand(())) * (w - cw), float(torch.rand(())) * (h - ch)
            return (x0, y0, x0 + cw, y0 + ch)
    return centre_box(w, h, ratio)


class ImageNetImages(Dataset):
    """Read indexed JPEGs or an extracted ImageNet train directory."""

    def __init__(self, root):
        root = Path(root)
        split = "train"
        index = root / f"{split}_index.npy"
        self.paths = None if index.is_file() else sorted((root / split).glob("*/*.JPEG"))
        if self.paths is not None:
            return
        idx = np.load(index)
        self.parts = (root / f'{split}_parts').is_dir()
        cols = 3 if self.parts else 2
        self.idx = idx[:, :cols]
        self.root, self.split, self.files = root, split, {}

    def __len__(self):
        return len(self.paths) if self.paths is not None else len(self.idx)

    def read(self, i):
        if self.parts:
            part, off, n = (int(v) for v in self.idx[i])
            path = self.root / f'{self.split}_parts' / f'{part:05d}.bin'
        else:
            (off, n), part, path = (int(v) for v in self.idx[i]), 0, self.root / f'{self.split}.bin'
        if part not in self.files:
            self.files[part] = open(path, 'rb')
        self.files[part].seek(off)
        return self.files[part].read(n)

    def __getitem__(self, i):
        path = self.paths[i] if self.paths is not None else io.BytesIO(self.read(i))
        with Image.open(path) as image:
            im = image.convert("RGB")
        box = random_box(*im.size, W / H)
        im = im.resize((W, H), Image.BICUBIC, box=box)
        if float(torch.rand(())) < 0.5:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        x = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(x).permute(2, 0, 1)[None]


class Teacher:
    """Freeze the public DINOv2 encoder and expose its intermediate features."""

    def __init__(self, cfg):
        self.e = make_image_backbone(cfg)
        self.v = self.e.model.lora_vit
        self.blocks = list(self.v.blocks)
        lora_b = [float(p.abs().max()) for n, p in self.v.named_parameters() if 'linear_b_' in n]
        assert lora_b and max(lora_b) == 0.0, 'teacher LoRA B must be zero (pretrained DINOv2 only)'
        for p in self.e.parameters():
            p.requires_grad_(False)
        self.e.eval()
        assert self.e.num_prefix_tokens == N_SCENE

    def to(self, device):
        self.e.to(device)
        return self

    def embed(self, img, scene):
        """img (b, n, 3, H, W), scene (b*n, 16, 384) -> embedded tokens (b*n, 21 + patches, 384)."""
        x = self.v.patch_embed(rearrange(img, 'b n c h w -> (b n) c h w'))
        return self.v.norm_pre(self.v.patch_drop(self.v._pos_embed(x, scene)))

    def states(self, x0):
        hs = [x0]
        for blk in self.blocks:
            hs.append(blk(hs[-1]))
        return hs

    def norm(self, x):
        return self.v.norm(x)


def rel(a, b):
    return (a.float() - b.float()).pow(2).mean() / b.float().pow(2).mean()


def state_loss(states, targets, prefix_weight):
    return sum(rel(s, h) + prefix_weight * rel(s[:, :N_PREFIX], h[:, :N_PREFIX]) for s, h in zip(states, targets)) / len(states)


def loss_connected(student, hs, fin_t, lam, a, norm):
    """Match the intermediate and final states of the connected student."""
    loss, parts = 0.0, {}
    if lam > 0:
        tf = state_loss([student.step_layer(hs[l - 1], l) for l in range(1, 13)], hs[1:], a.prefix_weight)
        loss = loss + lam * tf
        parts['tf'] = float(tf)
    if lam < 1:
        roll = student.rollout(hs[0])
        ar = state_loss(roll, [teacher_at(hs, d) for d in student.depths()], a.prefix_weight)
        fin = rel(norm(roll[-1]), fin_t)
        loss = loss + (1 - lam) * (ar + a.final_weight * fin)
        parts.update(ar=float(ar), final=float(fin))
    return loss, parts


def loss_blockwise(student, hs, fin_t, lam, a, norm):
    """Match each segment starting from its teacher state."""
    states, targets = [], []
    for j, (member, r) in enumerate(zip(student.members, student.counts)):
        d0, d1 = student.bounds[j], student.bounds[j + 1]
        x = hs[d0]
        for i in range(r):
            x = member.step_at(x, i, r)
            states.append(x)
            targets.append(teacher_at(hs, d0 + (d1 - d0) * (i + 1) / r))
    loss, parts = 0.0, {}
    if lam > 0:
        tf = state_loss([student.step_layer(hs[l - 1], l) for l in range(1, 13)], hs[1:], a.prefix_weight)
        loss = loss + lam * tf
        parts['tf'] = float(tf)
    ar = state_loss(states, targets, a.prefix_weight)
    fin = rel(norm(states[-1]), fin_t)
    loss = loss + (1 - lam) * (ar + a.final_weight * fin)
    parts.update(ar_blockwise=float(ar), final=float(fin))
    return loss, parts


def optimizer_for_stage(student, config, steps):
    """Start a fresh optimizer for blockwise or connected distillation."""
    weights, scales = [], []
    for name, parameter in student.named_parameters():
        (weights if set(name.split(".")) & {"W", "vec"} else scales).append(parameter)
    optimizer = torch.optim.AdamW([{"params": weights}, {"params": scales}],
                                  lr=config.learning_rate, weight_decay=config.weight_decay)
    warmup = min(config.warmup_steps, steps - 1)
    ratio = config.final_learning_rate / config.learning_rate

    def multiplier(step):
        if step < warmup:
            return (step + 1) / warmup
        fraction = min(1.0, (step - warmup) / (steps - warmup))
        return ratio + (1 - ratio) * 0.5 * (1 + math.cos(math.pi * fraction))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def main():
    """Train the blockwise phase followed by the connected phase."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--imagenet", type=Path, required=True)
    parser.add_argument("--dino", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    if args.steps is not None and args.steps < 2:
        parser.error("--steps must allow at least one update per phase")
    config = OmegaConf.load(args.config)
    world = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    data = ImageNetImages(args.imagenet)
    image_count = len(data)
    required_images = world * config.batch_per_gpu
    if image_count < required_images:
        parser.error(
            f"Found {image_count} ImageNet training images at {args.imagenet}. "
            f"Need at least {required_images} images to form one complete batch "
            f"({world} processes x {config.batch_per_gpu} images per process)."
        )

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl")
    torch.manual_seed(config.seed)

    planner = planner_config(args.dino, -1, {})
    teacher = Teacher(planner.config).to(device)
    student = SegmentLoop(teacher.blocks, seed=config.seed).to(device)
    parameters = list(student.parameters())
    sampler = DistributedSampler(data, num_replicas=world, rank=rank, shuffle=True,
                                 seed=config.seed, drop_last=True)
    batches = DataLoader(data, batch_size=config.batch_per_gpu, sampler=sampler,
                         num_workers=config.workers, drop_last=True, pin_memory=True,
                         persistent_workers=True, prefetch_factor=4)
    total = args.steps or config.epochs * len(batches)
    midpoint = total // 2
    optimizer, schedule = optimizer_for_stage(student, config, midpoint)
    step, epoch = 0, 0

    while step < total:
        sampler.set_epoch(epoch)
        for images in batches:
            if step == midpoint:
                optimizer, schedule = optimizer_for_stage(student, config, total - midpoint)
            forcing = config.teacher_forcing_weight * max(
                0.0, 1 - step / (midpoint * config.teacher_forcing_fraction)
            )
            generator = torch.Generator().manual_seed(5 * 1_000_003 + step)
            student.counts = tuple(
                lower + int(torch.randint(upper - lower + 1, (), generator=generator))
                for lower, upper in COUNT_RANGES
            )
            images = images.to(device, non_blocking=True)
            scene_rng = torch.Generator(device=device).manual_seed(10_007 * step + rank)
            scene = torch.randn(images.shape[0], N_SCENE, 384, device=device, generator=scene_rng) * SCENE_STD
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    states = teacher.states(teacher.embed(images, scene))
                    final = teacher.norm(states[-1])
                objective = loss_blockwise if step < midpoint else loss_connected
                loss, _ = objective(student, states, final, forcing, config, teacher.norm)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if world > 1:
                # Reduce the flattened gradients in one collective.
                flat = torch.cat([parameter.grad.reshape(-1) for parameter in parameters])
                dist.all_reduce(flat)
                flat.div_(world)
                offset = 0
                for parameter in parameters:
                    count = parameter.numel()
                    parameter.grad = flat[offset:offset + count].view_as(parameter).clone()
                    offset += count
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            if rank == 0 and (step in (1, midpoint + 1, total) or step % 50 == 0):
                phase = "blockwise" if step <= midpoint else "connected"
                print(f"phase={phase} step={step} loss={float(loss):.6f}", flush=True)
            if step == total:
                break
        epoch += 1
    if rank == 0:
        torch.save(student.state_dict(), args.output / "student.pt")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
