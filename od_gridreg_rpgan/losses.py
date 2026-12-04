"""Loss functions for OD-GridReg-RpGAN.

1. Scale-decoupled Optical Density Charbonnier loss on valid interior [6:-6, 6:-6].
2. Elastic spring + smoothness prior for the 8x8 cell-rigid registration head R.
3. Offline frozen VGG19 perceptual loss (never downloads).
4. Paired Spatial-Relativistic GAN loss (RpGAN / R3GAN) + fp32 zero-centered Lazy R1+R2 + FM.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .physics import crop_interior


def _charbonnier_per_item(pred: Tensor, target: Tensor, eps: float = 1e-6, weight: Tensor | None = None) -> Tensor:
    err = torch.sqrt((pred.float() - target.float()).square() + eps)
    if weight is None:
        return err.mean(dim=(1, 2, 3))
    w = weight.float()
    return (err * w).sum(dim=(1, 2, 3)) / (w.sum(dim=(1, 2, 3)) * err.shape[1]).clamp_min(1.0)


def _gaussian_kernel_1d(sigma: float, device: torch.device, dtype: torch.dtype) -> Tensor:
    radius = max(1, int(round(3.0 * float(sigma))))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / max(float(sigma), 1e-6)).square())
    return k / k.sum()


def _gaussian_blur2d(x: Tensor, sigma: float) -> Tensor:
    if sigma <= 0:
        return x
    c = x.shape[1]
    k1d = _gaussian_kernel_1d(sigma, x.device, x.dtype)
    r = k1d.numel() // 2
    kh = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    kv = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    y = F.pad(x, (r, r, r, r), mode="reflect")
    y = F.conv2d(y, kh, groups=c)
    y = F.conv2d(y, kv, groups=c)
    return y


def scale_decoupled_od_loss(
    od_pred: Tensor,
    od_target: Tensor,
    quality: Tensor,
    w4: float = 1.0,
    w2: float = 0.7,
    w1: float = 0.5,
    interior_crop: int = 6,
    fg_boost: float = 0.0,
    fg_floor: float = 0.18,
    fg_span: float = 0.35,
    lowpass_sigma: float = 0.0,
) -> Tensor:
    """Multi-scale OD Charbonnier loss: strong 4x/2x structure lock + annealed 1x pixel term.

    When lowpass_sigma > 0, the 1x term is applied to Gaussian-smoothed OD (frequency-decoupled
    low-pass anchor), locking SSIM/background tone without suppressing high-frequency soma rims.
    """
    p = crop_interior(od_pred.float(), interior_crop)
    t = crop_interior(od_target.float(), interior_crop)
    q = quality.float()
    q_sum = q.sum().clamp_min(1.0)
    total = p.new_zeros(())
    for weight, scale in ((w1, 1), (w2, 2), (w4, 4)):
        if weight <= 0:
            continue
        if scale > 1:
            ps = F.avg_pool2d(p, scale)
            ts = F.avg_pool2d(t, scale)
        elif lowpass_sigma > 0:
            ps = _gaussian_blur2d(p, lowpass_sigma)
            ts = _gaussian_blur2d(t, lowpass_sigma)
        else:
            ps, ts = p, t
        pix_w = None
        if fg_boost > 0:
            fg = ((ts.detach().mean(dim=1, keepdim=True) - fg_floor) / max(fg_span, 1e-6)).clamp(0.0, 1.0)
            pix_w = 1.0 + float(fg_boost) * fg
        per_item = _charbonnier_per_item(ps, ts, weight=pix_w)
        total = total + weight * (per_item * q).sum() / q_sum
    return total


def green_channel_morphology_loss(
    od_pred: Tensor,
    od_target: Tensor,
    interior_crop: int = 6,
    log_sigmas: tuple[float, ...] | list[float] = (1.5, 2.5, 4.0),
    grad_weight: float = 1.0,
    log_weight: float = 1.0,
) -> Tensor:
    """Physics-aligned green-channel OD morphology loss (Scharr gradients + scale-normalized LoG).

    Cresyl Violet absorbs maximally in the green channel (index 1). Matching multi-scale LoG
    (sigma=1.5..4.0 px -> 6..10 um somata at 0.67 um/px) and Scharr gradients directly preserves
    full cytoplasmic soma diameter and inter-nuclear cleft sharpness without any external NN.
    """
    pg = crop_interior(od_pred.float()[:, 1:2], interior_crop)
    tg = crop_interior(od_target.float()[:, 1:2], interior_crop).detach()
    total = pg.new_zeros(())

    if grad_weight > 0:
        kx = pg.new_tensor([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]]).view(1, 1, 3, 3) / 16.0
        ky = kx.transpose(-2, -1)
        pp = F.pad(pg, (1, 1, 1, 1), mode="reflect")
        tp = F.pad(tg, (1, 1, 1, 1), mode="reflect")
        grad_loss = F.l1_loss(F.conv2d(pp, kx), F.conv2d(tp, kx)) + F.l1_loss(F.conv2d(pp, ky), F.conv2d(tp, ky))
        total = total + float(grad_weight) * grad_loss

    if log_weight > 0 and log_sigmas:
        lap = pg.new_tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
        log_sum = pg.new_zeros(())
        for sigma in log_sigmas:
            s = float(sigma)
            p_blur = _gaussian_blur2d(pg, s)
            t_blur = _gaussian_blur2d(tg, s)
            p_log = (s * s) * F.conv2d(F.pad(p_blur, (1, 1, 1, 1), mode="reflect"), lap)
            t_log = (s * s) * F.conv2d(F.pad(t_blur, (1, 1, 1, 1), mode="reflect"), lap)
            log_sum = log_sum + F.l1_loss(p_log, t_log)
        total = total + float(log_weight) * (log_sum / len(log_sigmas))

    return total


def registration_loss(
    od_pred_detached: Tensor,
    od_warped: Tensor,
    u_grid: Tensor,
    quality: Tensor,
    mag_weight: float = 1e-3,
    tv_weight: float = 5e-3,
    interior_crop: int = 6,
) -> dict[str, Tensor]:
    """Alignment objective for 8x8 control-grid R: OD alignment + light elastic spring prior."""
    p = crop_interior(od_pred_detached.float(), interior_crop)
    t = crop_interior(od_warped.float(), interior_crop)
    # Alignment loss is unweighted by quality so low-NCC tiles get full alignment gradient
    align = _charbonnier_per_item(p, t).mean()
    mag = u_grid.float().square().mean()
    dx = (u_grid[:, :, :, 1:] - u_grid[:, :, :, :-1]).float().square().mean()
    dy = (u_grid[:, :, 1:, :] - u_grid[:, :, :-1, :]).float().square().mean()
    tv = dx + dy
    total = align + mag_weight * mag + tv_weight * tv
    return {"total": total, "align": align.detach(), "mag": mag.detach(), "tv": tv.detach()}


def _gram_matrix(feat: Tensor) -> Tensor:
    b, c, h, w = feat.shape
    f = feat.float().reshape(b, c, h * w)
    return torch.bmm(f, f.transpose(1, 2)) / float(h * w)


class VGGPerceptualLoss(nn.Module):
    """Offline frozen VGG19 feature L1 + optional early-layer Gram texture loss."""

    def __init__(
        self,
        weights_path: str | Path,
        layers: list[int] | None = None,
        gram_layers: list[int] | None = None,
        gram_weight: float = 0.0,
    ):
        super().__init__()
        from torchvision.models import vgg19

        weights_path = Path(weights_path)
        if not weights_path.is_file():
            raise FileNotFoundError(f"Missing local VGG19 weights: {weights_path}")
        model = vgg19(weights=None)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        if "features.0.weight" not in state or "features.19.weight" not in state:
            raise ValueError(f"Invalid torchvision VGG19 state dict: {weights_path}")
        model.load_state_dict(state, strict=False)
        self.layers = set(layers if layers is not None else [3, 8, 17, 20])
        self.gram_layers = set(gram_layers if gram_layers is not None else [3, 8])
        self.gram_weight = float(gram_weight)
        max_layer = max(self.layers | (self.gram_layers if self.gram_weight > 0 else set()))
        self.features = model.features[:max_layer + 1].eval()
        for p in self.features.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        self.eval()

    def train(self, mode: bool = True):
        super().train(False)
        return self

    def forward(self, pred: Tensor, target: Tensor, interior_crop: int = 6) -> Tensor:
        pred = (crop_interior(pred.float(), interior_crop) - self.mean) / self.std
        target = (crop_interior(target.float(), interior_crop) - self.mean) / self.std
        content = pred.new_zeros(())
        gram = pred.new_zeros(())
        for idx, layer in enumerate(self.features):
            pred = layer(pred)
            target = layer(target)
            if idx in self.layers:
                content = content + F.l1_loss(pred, target.detach())
            if self.gram_weight > 0 and idx in self.gram_layers:
                gram = gram + F.l1_loss(_gram_matrix(pred), _gram_matrix(target.detach()))
        total = content / len(self.layers)
        if self.gram_weight > 0 and self.gram_layers:
            total = total + self.gram_weight * (gram / len(self.gram_layers))
        return total


def paired_relativistic_d_loss(
    real_outputs: list[tuple[Tensor, list[Tensor]]],
    fake_outputs: list[tuple[Tensor, list[Tensor]]],
) -> dict[str, Tensor]:
    """Paired Spatial-Relativistic D loss: softplus(-(D(PI_i, y_u_i) - D(PI_i, ŷ_i)))."""
    n_scales = len(real_outputs)
    loss = real_outputs[0][0].new_zeros(())
    gap = real_outputs[0][0].new_zeros(())
    win = real_outputs[0][0].new_zeros(())
    for (r_score, _), (f_score, _) in zip(real_outputs, fake_outputs):
        delta = r_score.float() - f_score.float()
        loss = loss + F.softplus(-delta).mean()
        gap = gap + delta.detach().mean()
        win = win + (delta.detach() > 0).float().mean()
    return {"loss": loss / n_scales, "gap": gap / n_scales, "win_rate": win / n_scales}


def compute_soma_gate(
    od_target: Tensor,
    bg_weight: float = 0.10,
    od_floor: float = 0.16,
    od_span: float = 0.25,
) -> Tensor:
    """Beer-Lambert spatial soma gate in [bg_weight, 1.0] from target optical density.

    Suppresses adversarial hallucination on pale neuropil background (OD ~ 0.15) while
    preserving full adversarial sharpening on basophilic cell somata (OD > 0.25).
    """
    fg = ((od_target.detach().float().mean(dim=1, keepdim=True) - od_floor) / max(od_span, 1e-6)).clamp(0.0, 1.0)
    return float(bg_weight) + (1.0 - float(bg_weight)) * fg


def paired_relativistic_g_loss(
    real_outputs: list[tuple[Tensor, list[Tensor]]],
    fake_outputs: list[tuple[Tensor, list[Tensor]]],
    fm_weight: float = 2.0,
    soma_gate: Tensor | None = None,
) -> dict[str, Tensor]:
    """Paired Spatial-Relativistic G loss: optional OD soma-gated softplus(D_r - D_f) + FM."""
    n_scales = len(real_outputs)
    adv = fake_outputs[0][0].new_zeros(())
    fm = fake_outputs[0][0].new_zeros(())
    for (r_score, r_feats), (f_score, f_feats) in zip(real_outputs, fake_outputs):
        delta = r_score.detach().float() - f_score.float()
        if soma_gate is not None:
            gate = F.adaptive_avg_pool2d(soma_gate.float(), delta.shape[-2:])
            adv = adv + (F.softplus(delta) * gate).mean()
        else:
            adv = adv + F.softplus(delta).mean()
        if fm_weight > 0 and r_feats:
            scale_fm = sum(F.l1_loss(ff.float(), rf.detach().float()) for ff, rf in zip(f_feats, r_feats))
            fm = fm + scale_fm / len(r_feats)
    adv = adv / n_scales
    fm = fm / n_scales
    return {"adv": adv, "fm": fm, "total": adv + fm_weight * fm}


def lsgan_d_loss(
    real_outputs: list[tuple[Tensor, list[Tensor]]],
    fake_outputs: list[tuple[Tensor, list[Tensor]]],
) -> dict[str, Tensor]:
    """Multi-scale LSGAN D loss (pix2pixHD): 0.5 * ((D(real)-1)^2 + D(fake)^2)."""
    n_scales = len(real_outputs)
    loss = real_outputs[0][0].new_zeros(())
    gap = real_outputs[0][0].new_zeros(())
    win = real_outputs[0][0].new_zeros(())
    for (r_score, _), (f_score, _) in zip(real_outputs, fake_outputs):
        rf = r_score.float()
        ff = f_score.float()
        loss = loss + 0.5 * ((rf - 1.0).square().mean() + ff.square().mean())
        delta = rf.detach() - ff.detach()
        gap = gap + delta.mean()
        win = win + (delta > 0).float().mean()
    return {"loss": loss / n_scales, "gap": gap / n_scales, "win_rate": win / n_scales}


def lsgan_g_loss(
    real_outputs: list[tuple[Tensor, list[Tensor]]],
    fake_outputs: list[tuple[Tensor, list[Tensor]]],
    fm_weight: float = 10.0,
) -> dict[str, Tensor]:
    """Multi-scale LSGAN G loss + pix2pixHD multi-scale discriminator Feature Matching."""
    n_scales = len(real_outputs)
    adv = fake_outputs[0][0].new_zeros(())
    fm = fake_outputs[0][0].new_zeros(())
    for (_, r_feats), (f_score, f_feats) in zip(real_outputs, fake_outputs):
        adv = adv + 0.5 * (f_score.float() - 1.0).square().mean()
        if fm_weight > 0 and r_feats:
            scale_fm = sum(F.l1_loss(ff.float(), rf.detach().float()) for ff, rf in zip(f_feats, r_feats))
            fm = fm + scale_fm / len(r_feats)
    adv = adv / n_scales
    fm = fm / n_scales
    return {"adv": adv, "fm": fm, "total": adv + fm_weight * fm}


def lazy_r1_r2_penalty(
    disc: nn.Module,
    pi: Tensor,
    real_rgb: Tensor,
    fake_rgb: Tensor,
) -> Tensor:
    """Zero-centered R1 + R2 gradient penalty (R3GAN, NeurIPS 2024) computed strictly in fp32."""
    with torch.amp.autocast(device_type=pi.device.type, enabled=False):
        pi_f = pi.detach().float()
        r_in = real_rgb.detach().float().requires_grad_(True)
        f_in = fake_rgb.detach().float().requires_grad_(True)
        r_outs = disc(pi_f, r_in)
        f_outs = disc(pi_f, f_in)
        r_sum = sum(s.mean(dim=(1, 2, 3)).sum() for s, _ in r_outs) / len(r_outs)
        f_sum = sum(s.mean(dim=(1, 2, 3)).sum() for s, _ in f_outs) / len(f_outs)
        grad_r = torch.autograd.grad(r_sum, r_in, create_graph=True)[0]
        grad_f = torch.autograd.grad(f_sum, f_in, create_graph=True)[0]
        r1 = grad_r.square().sum(dim=(1, 2, 3)).mean()
        r2 = grad_f.square().sum(dim=(1, 2, 3)).mean()
        return 0.5 * (r1 + r2)
