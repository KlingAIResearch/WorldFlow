import math

import torch
from ltx_core.components.diffusion_steps import EulerDiffusionStep
from ltx_core.utils import to_denoised
from torch import Tensor

from worldflow.core.flow import STATE_SHIFT, VIDEO_SHIFT, sphere, spherical_step, tangent
from worldflow.core.layout import STATE_DIM, TOKENS, VIDEO_DIM, grid, tokens
from worldflow.core.transformer import WorldFlowTransformer

NEGATIVE_PROMPT = "worst quality, inconsistent motion, blurry, jittery, distorted"
STEPS = 30


def schedule(stage: int, device: torch.device) -> Tensor:
    if stage == 1:
        times = torch.linspace(1, 0, STEPS + 1, device=device)
        factor = math.exp(STATE_SHIFT)
        times[:-1] = factor * times[:-1] / (1 + (factor - 1) * times[:-1])
        return times

    times = torch.linspace(1, 0, STEPS + 1)
    factor = math.exp(VIDEO_SHIFT)
    shifted = factor / (factor + (1 / times[:-1] - 1))
    scale = (1 - shifted[-1]) / (1 - 0.1)
    times[:-1] = 1 - (1 - shifted) / scale
    return times.to(device)


def _guided_prediction(
    model: WorldFlowTransformer,
    x: Tensor,
    time: Tensor,
    positive: Tensor,
    negative: Tensor,
    condition: Tensor | None,
) -> Tensor:
    inputs = x.to(positive.dtype)
    cfg = 3 if model.stage == 1 else 4

    def predict(context: Tensor, *, perturb: bool = False) -> Tensor:
        velocity = model(inputs, time, context, condition, perturb=perturb)
        if model.stage == 1:
            return velocity.float()
        return to_denoised(inputs, velocity, time)

    pos = predict(positive)
    neg = predict(negative)
    skipped = predict(positive, perturb=True)
    return pos + (cfg - 1) * (pos - neg) + (pos - skipped)


@torch.inference_mode()
def sample(
    model: WorldFlowTransformer,
    positive: Tensor,
    negative: Tensor,
    seed: int,
    state: Tensor | None = None,
) -> Tensor:
    """Sample a single world state or VAE latent, returned as a [C, T, H, W] grid."""
    device = positive.device
    rng = torch.Generator(device=device).manual_seed(seed)
    times = schedule(model.stage, device)
    if model.stage == 1:
        x = sphere(torch.randn(1, TOKENS, STATE_DIM, device=device, generator=rng))
        condition = None
    else:
        if state is None:
            raise ValueError("Rendering requires a world state")
        x = torch.randn(1, TOKENS, VIDEO_DIM, dtype=positive.dtype, device=device, generator=rng)
        # Match the memory layout of patchified LTX video latents.
        x = x.mT.contiguous().mT
        condition = tokens(state.unsqueeze(0)).to(positive).contiguous()
        euler = EulerDiffusionStep()

    for i in range(STEPS):
        guided = _guided_prediction(model, x, times[i : i + 1], positive, negative, condition)
        if model.stage == 1:
            x = spherical_step(x, tangent(guided, x), times[i + 1] - times[i])
        else:
            x = euler.step(x, guided, times, i)

    return grid(sphere(x) if model.stage == 1 else x)[0].bfloat16()
