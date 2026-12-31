"""DiT (Diffusion Transformer) backbone for 64x64 pixel diffusion, hand-rolled.

Patchify -> N transformer blocks with AdaLN-Zero modulation from (timestep +
factored animal+object condition) -> unpatchify. Same forward signature as the
UNet, so train/generate/sampler code is shared. Used for H2 (DDPM) and H3 (flow,
"SiT" = same backbone). CFG via the shared CondEmbed null token."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from unet import CondEmbed, timestep_embedding  # reuse


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class DiTBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, h), nn.GELU(approximate="tanh"), nn.Linear(h, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[-1].weight); nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x, c):
        sa, ssa, ga, sm, ssm, gm = self.ada(c).chunk(6, dim=1)
        x = x + ga.unsqueeze(1) * self.attn(modulate(self.norm1(x), sa, ssa))
        x = x + gm.unsqueeze(1) * self.mlp(modulate(self.norm2(x), sm, ssm))
        return x


class DiT(nn.Module):
    def __init__(self, in_ch=3, image_size=64, patch=4, dim=512, depth=12,
                 heads=8, mlp_ratio=4.0):
        super().__init__()
        self.patch = patch
        self.in_ch = in_ch
        self.gh = image_size // patch
        n = self.gh * self.gh
        self.x_embed = nn.Conv2d(in_ch, dim, patch, patch)
        self.pos = nn.Parameter(torch.zeros(1, n, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.t_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.cond = CondEmbed(dim)
        self.dim = dim
        self.blocks = nn.ModuleList([DiTBlock(dim, heads, mlp_ratio) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.final_lin = nn.Linear(dim, patch * patch * in_ch)
        nn.init.zeros_(self.final_ada[-1].weight); nn.init.zeros_(self.final_ada[-1].bias)
        nn.init.zeros_(self.final_lin.weight); nn.init.zeros_(self.final_lin.bias)

    def unpatchify(self, x):
        B = x.shape[0]
        p, gh, c = self.patch, self.gh, self.in_ch
        x = x.reshape(B, gh, gh, p, p, c).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(B, c, gh * p, gh * p)

    def forward(self, x, t, a, o, drop):
        h = self.x_embed(x).flatten(2).transpose(1, 2) + self.pos          # B,N,dim
        c = self.t_mlp(timestep_embedding(t, self.dim)) + self.cond(a, o, drop)
        for blk in self.blocks:
            h = blk(h, c)
        sh, sc = self.final_ada(c).chunk(2, dim=1)
        h = self.final_lin(modulate(self.final_norm(h), sh, sc))
        return self.unpatchify(h)
