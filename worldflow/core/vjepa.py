# Copyright (c) Meta Platforms, Inc. and affiliates.
# Adapted from V-JEPA 2.1 for WorldFlow. See THIRD_PARTY_LICENSES.txt.
from collections import OrderedDict
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .layout import GRID, STATE_DIM, grid


def _rotary_embeddings(x: Tensor) -> tuple[Tensor, Tensor]:
    t, h, w = torch.meshgrid(*(torch.arange(n, device=x.device) for n in GRID), indexing="ij")
    coords = torch.stack((t.float(), h.float() * 15 / (GRID[1] - 1), w.float() * 15 / (GRID[2] - 1)), -1)
    frequencies = 1 / 10000 ** (torch.arange(10, device=x.device, dtype=x.dtype) / 10)
    angles = (coords.reshape(-1, 3, 1) * frequencies).flatten(1).repeat_interleave(2, dim=-1)
    return angles.cos(), angles.sin()


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # Each axis rotates 20 of the 64 channels per head.
    pairs = x[..., :60].unflatten(-1, (-1, 2))
    a, b = pairs.unbind(-1)
    rotated = torch.stack((-b, a), -1).flatten(-2)
    return torch.cat(((x[..., :60] * cos + rotated * sin).to(x.dtype), x[..., 60:]), dim=-1)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(STATE_DIM, 3 * STATE_DIM)
        self.proj = nn.Linear(STATE_DIM, STATE_DIM)

    def forward(self, x: Tensor, rope: tuple[Tensor, Tensor]) -> Tensor:
        q, k, v = self.qkv(x).unflatten(-1, (3, 26, 64)).permute(2, 0, 3, 1, 4).unbind()
        out = F.scaled_dot_product_attention(_rotate(q, *rope), _rotate(k, *rope), v)
        return self.proj(out.transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(STATE_DIM, eps=1e-6)
        self.attn = Attention()
        self.norm2 = nn.LayerNorm(STATE_DIM, eps=1e-6)
        self.mlp = nn.Sequential(
            OrderedDict(fc1=nn.Linear(STATE_DIM, 8192), act=nn.GELU(), fc2=nn.Linear(8192, STATE_DIM))
        )

    def forward(self, x: Tensor, rope: tuple[Tensor, Tensor]) -> Tensor:
        x = x + self.attn(self.norm1(x), rope)
        return x + self.mlp(self.norm2(x))


class StateEncoder(nn.Module):
    """Frozen V-JEPA 2.1 ViT-G target encoder."""

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Conv3d(3, STATE_DIM, (2, 16, 16), stride=(2, 16, 16))
        self.video_mod_embed = nn.Parameter(torch.empty(1, 1, STATE_DIM))
        self.blocks = nn.ModuleList(Block() for _ in range(48))
        self.norm = nn.LayerNorm(STATE_DIM, eps=1e-6)

    @classmethod
    def load(cls, path: Path, device: torch.device) -> "StateEncoder":
        with torch.device("meta"):
            encoder = cls()
        source = torch.load(path, map_location="cpu", mmap=True, weights_only=True)["target_encoder"]
        weights = {}
        for name, value in source.items():
            key = name.removeprefix("module.").removeprefix("backbone.")
            key = key.replace("patch_embed.proj.", "patch_embed.").replace("norms_block.3.", "norm.")
            weights[key] = value
        encoder.load_state_dict({k: weights[k] for k in encoder.state_dict()}, assign=True)
        return encoder.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)

    def forward(self, video: Tensor) -> Tensor:
        x = self.patch_embed(video).flatten(2).transpose(1, 2) + self.video_mod_embed
        rope = _rotary_embeddings(x)
        for block in self.blocks:
            x = block(x, rope)
        return self.norm(x)

    @torch.inference_mode()
    def encode(self, frames: Tensor) -> Tensor:
        """Convert uint8 THWC video to a centered [C, T, H, W] world state."""
        device = self.video_mod_embed.device
        x = frames[::4].permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
        x = F.interpolate(x, (224, 384), mode="bicubic", align_corners=False, antialias=True) / 255
        x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
            [0.229, 0.224, 0.225]
        )[None, :, None, None]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            output = self(x.transpose(0, 1).unsqueeze(0).contiguous().bfloat16())
        tokens = output.float()
        tokens = F.normalize(tokens - tokens.mean(-1, keepdim=True), dim=-1) * STATE_DIM**0.5
        return grid(tokens.bfloat16())[0]
