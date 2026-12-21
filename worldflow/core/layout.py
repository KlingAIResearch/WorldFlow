import math
from functools import cache

import torch
from torch import Tensor

FPS = 24
HEIGHT, WIDTH = 448, 768
CLIP_FRAMES, VAE_FRAMES, OUTPUT_FRAMES = 125, 121, 120
GRID = (16, 14, 24)
TOKENS = math.prod(GRID)
STATE_DIM, VIDEO_DIM = 1664, 128
TEXT_SHAPE = (1024, 4096)


def tokens(grid: Tensor) -> Tensor:
    """[B, C, T, H, W] → [B, T H W, C]."""
    return grid.flatten(2).transpose(1, 2)


def grid(tokens: Tensor) -> Tensor:
    return tokens.transpose(1, 2).unflatten(2, GRID).contiguous()


@cache
def positions(stage: int, device: torch.device) -> Tensor:
    """Token bounds in seconds and pixels, with VAE tokens first in stage two."""
    t, h, w = (
        axis.flatten().float() for axis in torch.meshgrid(*(torch.arange(n) for n in GRID), indexing="ij")
    )
    height = torch.stack((h, h + 1), dim=-1) * 32
    width = torch.stack((w, w + 1), dim=-1) * 32
    state_time = torch.stack((8 * t, 8 * t + 5), dim=-1) / FPS
    bounds = torch.stack((state_time, height, width))
    if stage == 2:
        video_time = torch.stack((8 * t - 7, 8 * t + 1), dim=-1).clamp_min(0) / FPS
        bounds = torch.cat((torch.stack((video_time, height, width)), bounds), dim=1)
    return bounds.unsqueeze(0).to(device)


def validate_state(state: Tensor) -> None:
    if state.shape != (STATE_DIM, *GRID) or not state.is_floating_point():
        raise ValueError(f"Expected a floating point state of shape {(STATE_DIM, *GRID)}")
    values = state.float()
    if (
        not values.isfinite().all()
        or values.mean(0).abs().max() > 0.02
        or (values.norm(dim=0) - math.sqrt(STATE_DIM)).abs().max() > 0.2
    ):
        raise ValueError("Expected finite, centered world-state tokens with unit RMS")
