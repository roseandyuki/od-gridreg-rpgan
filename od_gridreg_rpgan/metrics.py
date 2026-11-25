"""Evaluation metrics for virtual Nissl staining (all returned per image).

Includes:
- PSNR, SSIM, MS-SSIM
- mid_ncc: nuclear/nucleolus scale correlation on DoG(sigma=1, 3)
- hf_ratio: sigma=1 high-pass std ratio (pred / GT, GT=1)
- dark_grad: gradient magnitude ratio on darkest 50% of GT pixels (GT=1)
- Offline LPIPS-Alex (strictly independent eval; gracefully skipped if unavailable)
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import Tensor
import torch.nn.functional as F

from .physics import dog_bandpass, highpass


def _ssim_kernel(channels: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    axis = torch.arange(11, device=device, dtype=dtype) - 5.0
    g = torch.exp(-axis.square() / (2.0 * 1.5 ** 2))
    g = g / g.sum()
    k = torch.outer(g, g)
    return k[None, None].expand(channels, 1, -1, -1).contiguous()


def _ssim_components(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    x, y = x.float(), y.float()
    k = _ssim_kernel(x.shape[1], x.device, x.dtype)
    mx = F.conv2d(x, k, groups=x.shape[1])
    my = F.conv2d(y, k, groups=y.shape[1])
    vx = F.conv2d(x.square(), k, groups=x.shape[1]) - mx.square()
    vy = F.conv2d(y.square(), k, groups=y.shape[1]) - my.square()
    cov = F.conv2d(x * y, k, groups=x.shape[1]) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    lum = (2.0 * mx * my + c1) / (mx.square() + my.square() + c1)
    cs = (2.0 * cov + c2) / (vx + vy + c2)
    return (lum * cs).mean((1, 2, 3)), cs.mean((1, 2, 3))


def ssim(x: Tensor, y: Tensor) -> Tensor:
    return _ssim_components(x, y)[0]


def ms_ssim(x: Tensor, y: Tensor) -> Tensor:
    weights = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)
    factors = []
    cur_x, cur_y = x.float(), y.float()
    for level, w in enumerate(weights):
        score, cs = _ssim_components(cur_x, cur_y)
        factors.append((score if level == 4 else cs).clamp_min(1e-6).pow(w))
        if level < 4:
            cur_x, cur_y = F.avg_pool2d(cur_x, 2), F.avg_pool2d(cur_y, 2)
    return torch.stack(factors).prod(0)


def _luma(rgb: Tensor) -> Tensor:
    return 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]


def mid_ncc(pred: Tensor, target: Tensor) -> Tensor:
    """Per-image Pearson correlation on nuclear-scale DoG(sigma=1, 3)."""
    p = dog_bandpass(_luma(pred.float()), 1.0, 3.0).flatten(1)
    t = dog_bandpass(_luma(target.float()), 1.0, 3.0).flatten(1)
    p = p - p.mean(dim=1, keepdim=True)
    t = t - t.mean(dim=1, keepdim=True)
    num = (p * t).sum(dim=1)
    den = (p.square().sum(dim=1).clamp_min(1e-12) * t.square().sum(dim=1).clamp_min(1e-12)).sqrt()
    return num / den


def hf_ratio(pred: Tensor, target: Tensor) -> Tensor:
    """Per-image ratio of sigma=1 high-pass std (pred / target)."""
    p = highpass(_luma(pred.float()), 1.0, 5).flatten(1).std(dim=1)
    t = highpass(_luma(target.float()), 1.0, 5).flatten(1).std(dim=1).clamp_min(1e-8)
    return p / t


def dark_grad(pred: Tensor, target: Tensor) -> Tensor:
    """Gradient magnitude ratio on the darkest 50% pixels of GT luma (GT=1)."""
    p_l = _luma(pred.float())
    t_l = _luma(target.float())
    pgx = p_l[:, :, :, 1:] - p_l[:, :, :, :-1]
    pgy = p_l[:, :, 1:, :] - p_l[:, :, :-1, :]
    tgx = t_l[:, :, :, 1:] - t_l[:, :, :, :-1]
    tgy = t_l[:, :, 1:, :] - t_l[:, :, :-1, :]
    p_mag = (pgx[:, :, :-1, :].square() + pgy[:, :, :, :-1].square() + 1e-12).sqrt()
    t_mag = (tgx[:, :, :-1, :].square() + tgy[:, :, :, :-1].square() + 1e-12).sqrt()
    t_crop = t_l[:, :, :-1, :-1].flatten(1)
    med = t_crop.median(dim=1, keepdim=True).values
    mask = (t_crop <= med).float()
    p_m = (p_mag.flatten(1) * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    t_m = (t_mag.flatten(1) * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    return p_m / t_m.clamp_min(1e-8)


def compute_all_metrics(pred: Tensor, target: Tensor) -> dict[str, Tensor]:
    p = pred.float().clamp(0.0, 1.0)
    t = target.float().clamp(0.0, 1.0)
    mse = (p - t).square().mean(dim=(1, 2, 3))
    return {
        "psnr": -10.0 * torch.log10(mse.clamp_min(1e-10)),
        "ssim": ssim(p, t),
        "ms_ssim": ms_ssim(p, t),
        "mid_ncc": mid_ncc(p, t),
        "hf_ratio": hf_ratio(p, t),
        "dark_grad": dark_grad(p, t),
    }


class OfflineLPIPS:
    """Strictly offline LPIPS-Alex wrapper; never triggers network downloads."""

    def __init__(self, weights_dir: str | Path | None, device: torch.device, net: str = "alex"):
        self.model = None
        self.skip_reason: str | None = None
        if weights_dir is None:
            self.skip_reason = "weights_dir not provided"
            return
        torch_home = Path(weights_dir) / "torch_home"
        ckpt_dir = torch_home / "hub" / "checkpoints"
        prefix = "alexnet-" if net == "alex" else "vgg16-"
        if not ckpt_dir.is_dir() or not any(ckpt_dir.glob(f"{prefix}*.pth")):
            self.skip_reason = f"missing local {prefix}*.pth in {ckpt_dir}"
            return
        try:
            os.environ["TORCH_HOME"] = str(torch_home)
            import lpips  # type: ignore

            self.model = lpips.LPIPS(net=net, verbose=False).to(device).eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
        except Exception as exc:
            self.skip_reason = f"lpips load failed: {exc}"
            self.model = None

    @torch.inference_mode()
    def __call__(self, pred: Tensor, target: Tensor) -> Tensor | None:
        if self.model is None:
            return None
        p = pred.float().clamp(0.0, 1.0) * 2.0 - 1.0
        t = target.float().clamp(0.0, 1.0) * 2.0 - 1.0
        return self.model(p, t).reshape(-1)
