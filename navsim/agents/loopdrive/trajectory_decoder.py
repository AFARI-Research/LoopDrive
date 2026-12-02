"""The shared trajectory block and its interval-conditioned residual scales."""

import math

import torch
from torch import nn

from navsim.agents.drivoR.transformer_decoder import Block


class IntervalGate(nn.Module):
    """Map the two sinusoidal time embeddings to channel scales."""

    def __init__(self, n, dim=256):
        super().__init__()
        self.n = n
        self.net = nn.Sequential(nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, n * dim))
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    @staticmethod
    def sinusoid(t, dim=128):
        f = torch.exp(-math.log(10000.) * torch.arange(dim // 2, device=t.device) / (dim // 2))
        a = (t * 1000.)[..., None] * f
        return torch.cat([a.sin(), a.cos()], -1)

    def forward(self, t_now, t_next, device):
        t = torch.tensor([t_now, t_next], device=device)
        return 1 + self.net(self.sinusoid(t).reshape(-1)).view(self.n, -1)


class ConstantGate(nn.Module):
    """No interval conditioning (ablation)."""

    def __init__(self, n, dim=256):
        super().__init__()
        self.n = n
        self.register_buffer("one", torch.ones(n, dim), persistent=False)

    def forward(self, t_now, t_next, device):
        return self.one


def gated_drivor(blk, x, scene, s):
    """DrivoR Block with channel scales on its three residual branches and on the output state."""
    x = x + s[0] * blk.self_attn_drop_path(blk.self_attn_ls(blk.self_attn(blk.self_attn_norm(x))))
    x = x + s[1] * blk.cross_attn_drop_path(blk.cross_attn_ls(blk.cross_attn(blk.cross_attn_norm_q(x), blk.cross_attn_norm_kv(scene))))
    x = x + s[2] * blk.mlp_drop_path(blk.mlp_ls(blk.mlp(blk.mlp_norm(x))))
    return x * s[3]


def sample_count(step, bounds, seed=2):
    """Sample the paper's rounded Beta(2, 1) count identically on every rank."""
    lower, upper = bounds
    generator = torch.Generator().manual_seed(seed * 1_000_003 + int(step))
    draw = torch.rand((), generator=generator).sqrt()
    return int(round(lower + float(draw) * (upper - lower)))


def decode_trajectory(block, gate, head_norm, head, queries, scene, count):
    """Refine the queries by repeatedly applying one DrivoR decoder block."""
    for step in range(count):
        scales = gate(step / count, (step + 1) / count, queries.device)
        queries = gated_drivor(block, queries, scene, scales)
    return head(head_norm(queries))


class LoopedScorerAttention(nn.Module):
    """Looped scorer (ablation)."""

    def __init__(self, dim, num_heads, init_values):
        super().__init__()
        self.block = Block(dim=dim, num_heads=num_heads, init_values=init_values, proj_drop=0.1, drop_path=0.2)
        self.gate = IntervalGate(4, dim)
        self.head_ln = nn.LayerNorm(dim)
        self.train_k = 8
        self.infer_k = 8

    def forward(self, candidates, scene):
        count = self.train_k if self.training else self.infer_k
        for step in range(count):
            candidates = gated_drivor(self.block, candidates, scene, self.gate(step / count, (step + 1) / count, candidates.device))
        return self.head_ln(candidates)
