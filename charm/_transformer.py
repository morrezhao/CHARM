"""RAR-derived attention and AdaLN blocks used by both inference backends."""

# Copyright (2024) Bytedance Ltd. and/or its affiliates.
# Licensed under the Apache License, Version 2.0 (see licenses/).

from functools import partial

from torch import nn

from .cache import KV


layer_norm = partial(nn.LayerNorm, eps=1e-6)


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class Attention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.q_norm = layer_norm(self.head_dim)
        self.k_norm = layer_norm(self.head_dim)
        self.proj = nn.Linear(width, width)

    def forward(self, x, attend):
        batch, length, width = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        current = KV(self.k_norm(k), v)
        out = attend(self.q_norm(q), current)
        return self.proj(out.transpose(1, 2).reshape(batch, length, width)), current


class Mlp(nn.Module):
    def __init__(self, width: int, mlp_width: int):
        super().__init__()
        self.fc1 = nn.Linear(width, mlp_width)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(mlp_width, width)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, width: int, heads: int, mlp_width: int):
        super().__init__()
        self.norm1 = layer_norm(width)
        self.attn = Attention(width, heads)
        self.norm2 = layer_norm(width)
        self.mlp = Mlp(width, mlp_width)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))

    def forward(self, x, condition, attend):
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(condition).chunk(6, dim=-1)
        )
        update, current = self.attn(modulate(self.norm1(x), shift_attn, scale_attn), attend)
        x = x + gate_attn * update
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x, current


class FinalLayer(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm_final = layer_norm(width, elementwise_affine=False)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))

    def forward(self, x, condition):
        scale, shift = self.adaLN_modulation(condition).chunk(2, dim=-1)
        return modulate(self.norm_final(x), shift, scale)
