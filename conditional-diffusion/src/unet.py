"""ADM-style conditional UNet for 64x64 pixel diffusion, hand-implemented.

Conditioning: factored learnable animal[10] + object[10] embeddings -> MLP ->
cond vector, ADDED to the timestep embedding, then injected into every ResBlock
via adaptive GroupNorm (FiLM scale/shift). A single learnable null token enables
classifier-free guidance (whole condition dropped together)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import NUM_ANIMALS, NUM_OBJECTS


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class CondEmbed(nn.Module):
    """Factored (animal, object) -> single embedding, with CFG null token."""
    def __init__(self, dim: int):
        super().__init__()
        self.animal = nn.Embedding(NUM_ANIMALS, dim)
        self.object = nn.Embedding(NUM_OBJECTS, dim)
        self.null = nn.Parameter(torch.zeros(dim))
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, a: torch.Tensor, o: torch.Tensor, drop: torch.Tensor):
        # drop: bool tensor [B]; True -> use null token (unconditional)
        c = self.animal(a) + self.object(o)
        c = torch.where(drop[:, None], self.null[None].expand_as(c), c)
        return self.mlp(c)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim, dropout=0.1):
        super().__init__()
        self.in_norm = nn.GroupNorm(32, in_ch)
        self.in_conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, 2 * out_ch)  # adaptive GN scale/shift
        self.out_norm = nn.GroupNorm(32, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.out_conv = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight); nn.init.zeros_(self.out_conv.bias)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        h = self.in_conv(F.silu(self.in_norm(x)))
        scale, shift = self.emb_proj(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
        h = self.out_norm(h) * (1 + scale) + shift
        h = self.out_conv(self.dropout(F.silu(h)))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv1d(channels, channels * 3, 1)
        self.proj = nn.Conv1d(channels, channels, 1)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)
        self.num_heads = num_heads

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x).reshape(B, C, H * W)
        q, k, v = self.qkv(h).reshape(B, 3, self.num_heads, C // self.num_heads, H * W).unbind(1)
        q, k, v = (t.transpose(-1, -2) for t in (q, k, v))  # B, heads, N, dim
        out = F.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(B, C, H * W)
        return x + self.proj(out).reshape(B, C, H, W)


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__(); self.op = nn.Conv2d(ch, ch, 3, stride=2, padding=1)
    def forward(self, x): return self.op(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__(); self.conv = nn.Conv2d(ch, ch, 3, padding=1)
    def forward(self, x): return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    def __init__(self, in_ch=3, base=128, ch_mult=(1, 2, 3, 4),
                 num_res_blocks=2, attn_resolutions=(16, 8), image_size=64,
                 dropout=0.1, num_heads=4):
        super().__init__()
        emb_dim = base * 4
        self.time_mlp = nn.Sequential(nn.Linear(base, emb_dim), nn.SiLU(),
                                      nn.Linear(emb_dim, emb_dim))
        self.cond = CondEmbed(emb_dim)
        self.base = base

        self.in_conv = nn.Conv2d(in_ch, base, 3, padding=1)
        self.downs = nn.ModuleList()
        chs = [base]; ch = base; res = image_size
        for level, mult in enumerate(ch_mult):
            out = base * mult
            for _ in range(num_res_blocks):
                blocks = nn.ModuleList([ResBlock(ch, out, emb_dim, dropout)])
                ch = out
                if res in attn_resolutions:
                    blocks.append(AttentionBlock(ch, num_heads))
                self.downs.append(blocks); chs.append(ch)
            if level != len(ch_mult) - 1:
                self.downs.append(nn.ModuleList([Downsample(ch)])); chs.append(ch); res //= 2

        self.mid = nn.ModuleList([ResBlock(ch, ch, emb_dim, dropout),
                                  AttentionBlock(ch, num_heads),
                                  ResBlock(ch, ch, emb_dim, dropout)])

        self.ups = nn.ModuleList()
        for level, mult in list(enumerate(ch_mult))[::-1]:
            out = base * mult
            for i in range(num_res_blocks + 1):
                blocks = nn.ModuleList([ResBlock(ch + chs.pop(), out, emb_dim, dropout)])
                ch = out
                if res in attn_resolutions:
                    blocks.append(AttentionBlock(ch, num_heads))
                if level != 0 and i == num_res_blocks:
                    blocks.append(Upsample(ch)); res *= 2
                self.ups.append(blocks)

        self.out = nn.Sequential(nn.GroupNorm(32, ch), nn.SiLU(),
                                 nn.Conv2d(ch, in_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t, a, o, drop):
        emb = self.time_mlp(timestep_embedding(t, self.base)) + self.cond(a, o, drop)
        h = self.in_conv(x)
        hs = [h]
        for blocks in self.downs:
            for b in blocks:
                h = b(h, emb) if isinstance(b, ResBlock) else b(h)
            hs.append(h)
        for b in self.mid:
            h = b(h, emb) if isinstance(b, ResBlock) else b(h)
        for blocks in self.ups:
            for b in blocks:
                if isinstance(b, ResBlock):
                    h = b(torch.cat([h, hs.pop()], dim=1), emb)
                else:
                    h = b(h)
        return self.out(h)
