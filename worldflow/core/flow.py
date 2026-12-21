import math

import torch
from torch import Tensor
from torch.nn import functional as F

from .layout import STATE_DIM, TOKENS

STATE_SHIFT = 0.5 * math.log(TOKENS * STATE_DIM / 4096)
VIDEO_SHIFT = 0.95 + (TOKENS - 1024) * (2.05 - 0.95) / (4096 - 1024)


def _sinc(angle: Tensor) -> Tensor:
    """Evaluate sin(x)/x with a smooth limit at zero using pointwise kernels."""
    small = angle.abs() < 1e-3
    squared = angle.square()
    ratio = angle.sin() / angle.masked_fill(small, 1.0)
    return torch.where(small, 1 - squared / 6 + squared.square() / 120, ratio)


def sphere(x: Tensor) -> Tensor:
    """Center each token and project it to the sphere of radius sqrt(C)."""
    x = x.float()
    x = x - x.mean(-1, keepdim=True)
    return math.sqrt(x.size(-1)) * x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def tangent(v: Tensor, x: Tensor) -> Tensor:
    v, x = v.float(), x.float()
    v = v - v.mean(-1, keepdim=True)
    norm_sq = x.square().sum(-1, keepdim=True).clamp_min(torch.finfo(x.dtype).tiny)
    return v - ((v * x).sum(-1, keepdim=True) / norm_sq) * x


def geodesic(data: Tensor, noise: Tensor, time: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return the state, forward velocity and Jacobi weight along the shortest arc."""
    x, y = sphere(data), sphere(noise)
    radius = math.sqrt(x.size(-1))
    normal = tangent(y, x)
    length = normal.norm(dim=-1, keepdim=True)
    cosine = ((x * y).sum(-1, keepdim=True) / radius**2).clamp(-1, 1)
    theta = torch.atan2(length / radius, cosine)
    initial = (radius * theta / length.clamp_min(torch.finfo(x.dtype).tiny)) * normal

    # Antipodes admit many shortest arcs. Select one tangent deterministically.
    basis = torch.zeros_like(x).scatter_(-1, x.abs().argmin(-1, keepdim=True), 1.0)
    alternate = radius * theta * F.normalize(tangent(basis, x), dim=-1)
    initial = torch.where((length / radius <= 1e-6) & (cosine < 0), alternate, initial)

    t = time.view(-1, 1, 1)
    speed = initial.norm(dim=-1, keepdim=True)
    angle = t * speed / radius
    point = angle.cos() * x + t * _sinc(angle) * initial
    velocity = -(speed / radius) * angle.sin() * x + angle.cos() * initial
    weight = _sinc((1 - t) * theta).square()
    return point, velocity, weight


def spherical_step(x: Tensor, velocity: Tensor, dt: Tensor) -> Tensor:
    point = sphere(x)
    v = tangent(velocity, point)
    angle = dt * v.norm(dim=-1, keepdim=True) / math.sqrt(x.size(-1))
    return sphere(angle.cos() * point + dt * _sinc(angle) * v)
