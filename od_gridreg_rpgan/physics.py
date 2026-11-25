"""Physical Optical Density (Beer-Lambert) transforms and differentiable image filters."""

from __future__ import annotations

import math
import torch
from torch import Tensor
import torch.nn.functional as F

OD_EPS = 1e-3
OD_MAX = 6.907755  # -ln(1e-3)


def rgb_to_od(rgb: Tensor, eps: float = OD_EPS) -> Tensor:
    """Convert brightfield RGB transmittance in [0, 1] to non-negative Optical Density."""
    return -torch.log(rgb.float().clamp(min=eps, max=1.0))


def od_to_rgb(od: Tensor) -> Tensor:
    """Convert non-negative Optical Density to brightfield RGB transmittance in (0, 1]."""
    return torch.exp(-od.float().clamp(min=0.0, max=OD_MAX))


def crop_interior(x: Tensor, margin: int) -> Tensor:
    """Crop valid interior [margin:-margin, margin:-margin] to avoid warp border artifacts."""
    if margin <= 0:
        return x
    return x[..., margin:-margin, margin:-margin]


def _gaussian_1d(sigma: float, kernel_size: int | None, device: torch.device, dtype: torch.dtype) -> Tensor:
    if kernel_size is None:
        radius = max(1, int(math.ceil(3.0 * sigma)))
        kernel_size = 2 * radius + 1
    if kernel_size % 2 == 0:
        kernel_size += 1
    half = kernel_size // 2
    coords = torch.arange(-half, half + 1, device=device, dtype=dtype)
    g = torch.exp(-0.5 * (coords / max(sigma, 1e-6)) ** 2)
    return g / g.sum()


def gaussian_blur(x: Tensor, sigma: float, kernel_size: int | None = None) -> Tensor:
    """Differentiable separable Gaussian blur with reflect padding."""
    if sigma <= 0:
        return x
    c = x.shape[1]
    k1d = _gaussian_1d(sigma, kernel_size, x.device, x.dtype)
    pad = k1d.numel() // 2
    kh = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1).contiguous()
    kv = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1).contiguous()
    out = F.pad(x, (pad, pad, 0, 0), mode="reflect")
    out = F.conv2d(out, kh, groups=c)
    out = F.pad(out, (0, 0, pad, pad), mode="reflect")
    out = F.conv2d(out, kv, groups=c)
    return out


def highpass(x: Tensor, sigma: float = 1.0, kernel_size: int = 5) -> Tensor:
    """High-pass residual x - GaussianBlur(x)."""
    return x - gaussian_blur(x, sigma=sigma, kernel_size=kernel_size)


def dog_bandpass(x: Tensor, sigma_low: float = 1.0, sigma_high: float = 3.0) -> Tensor:
    """Difference-of-Gaussians bandpass filter (default 1-3 px nuclear/nucleolus scale)."""
    return gaussian_blur(x, sigma=sigma_low) - gaussian_blur(x, sigma=sigma_high)
