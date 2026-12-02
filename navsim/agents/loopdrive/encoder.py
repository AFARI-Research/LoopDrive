"""Segmented DINOv2 encoder and the driving LoRA used by LoopDrive."""

import math

from einops import rearrange
import torch
from torch import nn
import torch.nn.functional as F


D, HEADS = 384, 6
SHAPES = {'q': (D, D), 'k': (D, D), 'v': (D, D), 'proj': (D, D), 'fc1': (D, 4 * D), 'fc2': (4 * D, D)}  # (in, out)
ALL_TARGETS = ['q', 'k', 'v', 'proj', 'fc1', 'fc2']
VECS = {'norm1_w': 'norm1.weight', 'norm1_b': 'norm1.bias', 'qkv_b': 'attn.qkv.qkv.bias', 'proj_b': 'attn.proj.bias',
        'ls1': 'ls1.gamma', 'norm2_w': 'norm2.weight', 'norm2_b': 'norm2.bias', 'fc1_b': 'mlp.fc1.bias',
        'fc2_b': 'mlp.fc2.bias', 'ls2': 'ls2.gamma'}

LAYERS = (1, 3, 6, 10, 12)
BOUNDS = (0, 1, 4, 8, 11, 12)
COUNT_RANGES = ((1, 1), (2, 4), (2, 5), (2, 4), (1, 1))
EVAL_COUNTS = {8: (1, 2, 2, 2, 1), 10: (1, 2, 4, 2, 1), 12: (1, 3, 4, 3, 1), 15: (1, 4, 5, 4, 1)}


def sinusoid(t, dim=128, scale=1000.):
    """Encode an interval endpoint using the training frequencies."""
    f = torch.exp(-math.log(10000.) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    a = (t * scale)[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1)


def effective(blk):
    """Copy the teacher block with its q/v adapters folded into the weights."""
    p = dict(blk.named_parameters())
    q = blk.attn.qkv
    qkv = p['attn.qkv.qkv.weight'].detach().clone()
    qkv[:D] += q.linear_b_q.weight @ q.linear_a_q.weight
    qkv[2 * D:] += q.linear_b_v.weight @ q.linear_a_v.weight
    mats = dict(qkv=qkv, proj=p['attn.proj.weight'].detach().clone(), fc1=p['mlp.fc1.weight'].detach().clone(),
                fc2=p['mlp.fc2.weight'].detach().clone())
    return mats, {k: p[v].detach().clone() for k, v in VECS.items()}


def teacher_at(hs, d):
    """Teacher state at continuous depth d in [0, 12]: hs[d] at integers, linear between neighbouring layers."""
    if abs(d - round(d)) < 1e-9:
        return hs[int(round(d))]
    i = int(d)
    return (i + 1 - d) * hs[i] + (d - i) * hs[i + 1]


class SegmentMember(nn.Module):
    """A shared ViT block whose residual and output scales depend on the current interval."""

    def __init__(self, blocks, layer, gate_hidden=64, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.eps = blocks[0].norm1.eps
        matrices, vectors = effective(blocks[layer - 1])
        self.W = nn.ParameterDict({key: nn.Parameter(value.clone()) for key, value in matrices.items()})
        self.vec = nn.ParameterDict({key: nn.Parameter(value.clone()) for key, value in vectors.items()})
        self.gate = nn.Sequential(nn.Linear(256, gate_hidden), nn.SiLU(), nn.Linear(gate_hidden, 3 * D))
        nn.init.zeros_(self.gate[2].weight)
        nn.init.zeros_(self.gate[2].bias)
        self.dA = nn.ParameterDict()
        self.dB = nn.ParameterDict()

    def cond(self, k, count, device):
        times = torch.tensor([k / count, (k + 1) / count], device=device)
        return (1 + self.gate(sinusoid(times).reshape(-1))).view(3, D), {}

    def lora(self, target, x, gates):
        return 0

    def step(self, x, s, g):
        v, W = self.vec, self.W
        h = F.layer_norm(x, (D,), v['norm1_w'], v['norm1_b'], self.eps)
        q, kk, vv = F.linear(h, W['qkv'], v['qkv_b']).split(D, -1)
        q, kk, vv = q + self.lora('q', h, g), kk + self.lora('k', h, g), vv + self.lora('v', h, g)
        b, n = h.shape[:2]
        heads = lambda z: z.reshape(b, n, HEADS, D // HEADS).transpose(1, 2)
        vh = heads(vv)
        o = F.scaled_dot_product_attention(heads(q), heads(kk), vh)
        # Release attention buffers before the MLP.
        del q, kk, vv, vh
        o = o.transpose(1, 2).reshape(b, n, D)
        x = x + s[0] * (v['ls1'] * (F.linear(o, W['proj'], v['proj_b']) + self.lora('proj', o, g)))
        del o
        h = F.layer_norm(x, (D,), v['norm2_w'], v['norm2_b'], self.eps)
        m = F.gelu(F.linear(h, W['fc1'], v['fc1_b']) + self.lora('fc1', h, g))
        x = x + s[1] * (v['ls2'] * (F.linear(m, W['fc2'], v['fc2_b']) + self.lora('fc2', m, g)))
        return s[2] * x

    def step_at(self, x, k, K=12):
        return self.step(x, *self.cond(k, K, x.device))


class DrivingSegmentMember(SegmentMember):
    """Apply Q/V adapters per teacher layer and MLP adapters per segment."""

    def cond(self, k, count, device):
        # Pick the teacher layer containing the interval midpoint.
        start, end = self.start_depth, self.end_depth
        self.layer = min(end, (2 * count * start + (end - start) * (2 * k + 1)) // (2 * count) + 1)
        return super().cond(k, count, device)

    def lora(self, target, x, gates):
        key = f"{target}{self.layer}" if target in ("q", "v") else target
        if key in self.dA:
            return F.linear(F.linear(x, self.dA[key]), self.dB[key])
        return 0


class SegmentLoop(nn.Module):
    """Five ViT blocks covering contiguous spans of the twelve teacher layers."""

    def __init__(self, blocks, layers=LAYERS, bounds=BOUNDS, gate_hidden=64, seed=0):
        super().__init__()
        self.layers = tuple(layers)
        self.bounds = tuple(bounds)
        self.members = nn.ModuleList(
            SegmentMember(blocks, layer, gate_hidden=gate_hidden, seed=seed + index)
            for index, layer in enumerate(layers)
        )
        self.counts = EVAL_COUNTS[12]

    def depths(self):
        """Return the teacher depth corresponding to each student step."""
        return [
            start + (end - start) * (step + 1) / count
            for start, end, count in zip(self.bounds, self.bounds[1:], self.counts)
            for step in range(count)
        ]

    def rollout(self, x):
        """Apply the segments in order and collect the token states."""
        states = []
        for member, count in zip(self.members, self.counts):
            for step in range(count):
                x = member.step_at(x, step, count)
                states.append(x)
        return states

    def rollout_last(self, x):
        """Advance the same segment steps without retaining intermediate states."""
        for member, count in zip(self.members, self.counts):
            for step in range(count):
                x = member.step_at(x, step, count)
        return x

    @torch.no_grad()
    def merge_mlp_adapters(self):
        """Fold the per-segment MLP adapters into the inference weights."""
        for member in self.members:
            # Q/V adapters still depend on the interval's teacher layer.
            for layer in ("fc1", "fc2"):
                member.W[layer].add_(member.dB[layer] @ member.dA[layer])
                del member.dA[layer], member.dB[layer]

    def step_layer(self, x, layer):
        """Teacher-forced application at an integer teacher depth."""
        for member, start, end in zip(self.members, self.bounds, self.bounds[1:]):
            if start < layer <= end:
                return member.step_at(x, layer - start - 1, end - start)
        raise ValueError(layer)


def add_driving_lora(student, rank=32, seed=3):
    """Freeze the looped encoder and insert zero-initialized LoRA updates."""
    student.requires_grad_(False)
    generator = torch.Generator().manual_seed(seed)
    for member, start, end in zip(student.members, student.bounds, student.bounds[1:]):
        member.__class__ = DrivingSegmentMember
        member.start_depth = start
        member.end_depth = end
        targets = [(f"{name}{layer}", name) for layer in range(start + 1, end + 1) for name in ("q", "v")]
        targets.extend((name, name) for name in ("fc1", "fc2"))
        for key, name in targets:
            dim_in, dim_out = SHAPES[name]
            bound = 1 / math.sqrt(dim_in)
            member.dA[key] = nn.Parameter(torch.empty(rank, dim_in).uniform_(-bound, bound, generator=generator))
            member.dB[key] = nn.Parameter(torch.zeros(dim_out, rank))


class LoopedImgEncoder(nn.Module):
    """Replace the ViT stack while keeping DrivoR's image input and scene projection."""
    def __init__(self, img_encoder, student):
        super().__init__()
        self.e, self.student = img_encoder, student
        del self.e.model.lora_vit.blocks  # Replace the teacher blocks with the looped student.

    def forward(self, img, scene_tokens):
        e, v = self.e, self.e.model.lora_vit
        b, n = img.shape[:2]
        img = rearrange(img, 'b n c h w -> (b n) c h w')
        if e.use_grid_mask:
            img = e.grid_mask(img)
        st = rearrange(scene_tokens, 'b n t c -> (b n) t c')
        x = v.norm_pre(v.patch_drop(v._pos_embed(v.patch_embed(img), st)))
        x = v.norm(self.student.rollout_last(x))[:, :e.num_prefix_tokens]
        return rearrange(e.neck(x), '(b n) t c -> b (n t) c', b=b, n=n)
