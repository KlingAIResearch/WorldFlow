import torch
from torch import Tensor
from torch.nn import functional as F

from worldflow.core.flow import STATE_SHIFT, VIDEO_SHIFT, geodesic, sphere, tangent
from worldflow.core.layout import tokens
from worldflow.core.transformer import WorldFlowTransformer


def sample_time(stage: int, batch: int, device: torch.device) -> Tensor:
    normal = torch.randn(batch, device=device)
    if stage == 1:
        return (normal + STATE_SHIFT).sigmoid()

    eps = 0.001
    low, high = normal.new_tensor([VIDEO_SHIFT - 2.5758, VIDEO_SHIFT + 3.0902]).sigmoid()
    t = ((normal + VIDEO_SHIFT).sigmoid() - low) / (high - low)
    t = torch.where(t >= eps, t, 2 * eps - t).clamp(0, 1)
    uniform = (1 - eps) * torch.rand_like(t) + eps
    return torch.where(torch.rand_like(t) > 0.1, t, uniform)


def perturb_state(state: Tensor) -> Tensor:
    x = state.float()
    sigma = x.new_empty((x.size(0), 1, 1)).uniform_(0, 0.8)
    return sphere(x + sigma * torch.randn_like(x)).to(state.dtype)


def flow_loss(model: WorldFlowTransformer, batch: dict[str, Tensor]) -> Tensor:
    context = batch["context"]
    state = tokens(batch["state"])
    time = sample_time(model.stage, state.size(0), state.device)
    if model.stage == 1:
        noise = torch.randn_like(state, dtype=torch.float32)
        x, velocity, weight = geodesic(state, noise, time)
        pred = model(x.to(context.dtype), time, context)
        return (weight * (tangent(pred, x) - velocity).square()).mean()

    video = tokens(batch["latent"])
    noise = torch.randn_like(video)
    t = time[:, None, None]
    x = (1 - t) * video + t * noise
    pred = model(x, time, context, perturb_state(state))
    return F.mse_loss(pred.float(), (noise - video).float())
