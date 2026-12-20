"""Core architectures for OD-GridReg-RpGAN.

1. ODNisslGenerator:
   - 3-channel PI input, full-resolution 256x256 ResBlocks before downsampling
     (no 0.7071 skip attenuation), GroupNorm + SiLU, optional pooled context.
   - Beer-Lambert Optical Density output head: OD = softplus(z), RGB = exp(-OD).
2. ControlGridRegistrar (R, training-only):
   - 5-stage multi-scale pyramid (256 -> 8) on (OD_pred.detach(), OD_gt).
   - Predicts an 8x8x2 control grid (32px spacing > neuron diameter), bounded
     via max_disp_px * tanh, bicubically upsampled to 256x256 for cell-rigid warp.
3. MultiScaleRelativisticDiscriminator (D):
   - 3-scale (256 / 128 / 64) Spectral-Norm + AvgPool2d PatchGAN returning
     spatial score maps and intermediate features for paired RpGAN + FM.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from .physics import od_to_rgb, rgb_to_od


def _gn(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class CleanResBlock(nn.Module):
    """Pre-activation ResBlock with GroupNorm+SiLU and unit identity highway (no 0.7071 damping)."""

    def __init__(self, cin: int, cout: int, down: bool = False):
        super().__init__()
        self.down = down
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.na = _gn(cin)
        self.a = nn.Conv2d(cin, cout, 3, padding=1)
        self.nb = _gn(cout)
        self.b = nn.Conv2d(cout, cout, 3, padding=1)
        self.gamma = nn.Parameter(torch.full((1, cout, 1, 1), 0.5))

    def forward(self, x: Tensor) -> Tensor:
        if self.down:
            x = F.avg_pool2d(x, 2)
        h = self.b(F.silu(self.nb(self.a(F.silu(self.na(x))))))
        return self.skip(x) + self.gamma * h


class SpatialAttention(nn.Module):
    def __init__(self, channels: int, heads: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Linear(channels * 2, channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        seq = x.flatten(2).transpose(1, 2)
        a, _ = self.attn(self.norm1(seq), self.norm1(seq), self.norm1(seq), need_weights=False)
        seq = seq + a
        seq = seq + self.ff(seq)
        return seq.transpose(1, 2).reshape(b, c, h, w)


class ContextEncoder(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.stem = nn.Conv2d(1, width, 3, padding=1)
        self.s1 = CleanResBlock(width, width, down=True)
        self.s2 = CleanResBlock(width, width * 2, down=True)
        self.s3 = CleanResBlock(width * 2, width * 3, down=True)
        self.s4 = CleanResBlock(width * 3, width * 4, down=True)
        self.reduce = nn.Conv2d(width * 4, width * 2, 1)

    def forward(self, x: Tensor) -> Tensor:
        x = F.silu(self.stem(x))
        x = self.s4(self.s3(self.s2(self.s1(x))))
        return self.reduce(x)


class ContextGate(nn.Module):
    def __init__(self, local_channels: int, context_channels: int):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(context_channels * 2, local_channels * 2, 1),
            nn.SiLU(),
            nn.Conv2d(local_channels * 2, local_channels * 2, 1),
        )
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, x: Tensor, g_vec: Tensor, r_vec: Tensor) -> Tensor:
        cond = torch.cat((g_vec, r_vec), dim=1)
        shift, scale = self.project(cond).chunk(2, dim=1)
        return x * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * torch.tanh(shift)


def _query_pooled_field(field: Tensor, bounds: Tensor, target_xy: Tensor, output_hw: tuple[int, int]) -> Tensor:
    h, w = output_hw
    yy = (torch.arange(h, device=field.device, dtype=field.dtype) + 0.5) * (256.0 / h)
    xx = (torch.arange(w, device=field.device, dtype=field.dtype) + 0.5) * (256.0 / w)
    py, px = torch.meshgrid(yy, xx, indexing="ij")
    px = px[None] + target_xy[:, 0, None, None]
    py = py[None] + target_xy[:, 1, None, None]
    left, top, right, bottom = (bounds[:, i, None, None] for i in range(4))
    gx = 2.0 * (px - left) / (right - left).clamp_min(1.0) - 1.0
    gy = 2.0 * (py - top) / (bottom - top).clamp_min(1.0) - 1.0
    grid = torch.stack((gx, gy), dim=-1)
    sampled = F.grid_sample(field, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return sampled.mean(dim=(-2, -1), keepdim=True)


class ODNisslGenerator(nn.Module):
    """Full-res edge-preserving U-Net predicting Beer-Lambert Optical Density."""

    def __init__(self, in_channels: int = 3, width: int = 64, context_mode: str = "pooled", output_mode: str = "od"):
        super().__init__()
        if context_mode not in {"pooled", "none"}:
            raise ValueError(f"Unsupported context_mode: {context_mode}")
        if output_mode not in {"od", "rgb"}:
            raise ValueError(f"Unsupported output_mode: {output_mode}")
        self.context_mode = context_mode
        self.output_mode = output_mode
        self.use_context = context_mode == "pooled"

        # Full-resolution 256x256 stem + 2 ResBlocks BEFORE first downsampling
        self.stem = nn.Conv2d(in_channels, width, 3, padding=1)
        self.enc0 = nn.Sequential(CleanResBlock(width, width), CleanResBlock(width, width))

        self.enc1 = nn.Sequential(CleanResBlock(width, width, down=True), CleanResBlock(width, width))          # 128
        self.enc2 = nn.Sequential(CleanResBlock(width, width * 2, down=True), CleanResBlock(width * 2, width * 2))  # 64
        self.enc3 = nn.Sequential(CleanResBlock(width * 2, width * 3, down=True), CleanResBlock(width * 3, width * 3))  # 32
        self.enc4 = CleanResBlock(width * 3, width * 4, down=True)  # 16
        self.bottleneck = nn.Sequential(
            CleanResBlock(width * 4, width * 4),
            SpatialAttention(width * 4, heads=4),
            CleanResBlock(width * 4, width * 4),
        )

        if self.use_context:
            self.context = ContextEncoder(max(16, width // 2))
            ctx_c = max(16, width // 2) * 2
            self.gate64 = ContextGate(width * 2, ctx_c)
            self.gate16 = ContextGate(width * 4, ctx_c)

        self.dec3 = nn.Sequential(CleanResBlock(width * 4 + width * 3, width * 3), CleanResBlock(width * 3, width * 3))
        self.dec2 = nn.Sequential(CleanResBlock(width * 3 + width * 2, width * 2), CleanResBlock(width * 2, width * 2))
        self.dec1 = nn.Sequential(CleanResBlock(width * 2 + width, width), CleanResBlock(width, width))
        self.dec0 = nn.Sequential(CleanResBlock(width + width, width), CleanResBlock(width, width))

        # Output head: Beer-Lambert OD (default) or linear RGB sigmoid (ablation w/o OD)
        # Bias initialized to -1.7 (OD) or +1.7 (RGB) so initial RGB ≈ 0.845 (Nissl background)
        self.od_head = nn.Conv2d(width, 3, 3, padding=1)
        nn.init.normal_(self.od_head.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.od_head.bias, -1.7 if output_mode == "od" else 1.7)

    def forward(
        self,
        pi: Tensor,
        region: Tensor | None = None,
        global_view: Tensor | None = None,
        xy: Tensor | None = None,
        region_bounds: Tensor | None = None,
        slide_hw: Tensor | None = None,
    ) -> dict[str, Tensor]:
        s0 = self.enc0(F.silu(self.stem(pi)))
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)

        if self.use_context and region is not None and global_view is not None:
            gf = self.context(global_view)
            rf = self.context(region)
            full_bounds = torch.stack(
                (torch.zeros_like(slide_hw[:, 1]), torch.zeros_like(slide_hw[:, 0]),
                 slide_hw[:, 1], slide_hw[:, 0]),
                dim=1,
            )
            g_vec = _query_pooled_field(gf, full_bounds, xy, (16, 16))
            r_vec = _query_pooled_field(rf, region_bounds, xy, (16, 16))
            s2 = self.gate64(s2, g_vec, r_vec)
        else:
            g_vec = r_vec = None

        s3 = self.enc3(s2)
        s4 = self.bottleneck(self.enc4(s3))
        if g_vec is not None and r_vec is not None:
            s4 = self.gate16(s4, g_vec, r_vec)

        d3 = self.dec3(torch.cat((F.interpolate(s4, scale_factor=2, mode="bilinear", align_corners=False), s3), dim=1))
        d2 = self.dec2(torch.cat((F.interpolate(d3, scale_factor=2, mode="bilinear", align_corners=False), s2), dim=1))
        d1 = self.dec1(torch.cat((F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False), s1), dim=1))
        d0 = self.dec0(torch.cat((F.interpolate(d1, scale_factor=2, mode="bilinear", align_corners=False), s0), dim=1))

        if self.output_mode == "rgb":
            rgb = torch.sigmoid(self.od_head(d0).float())
            od = rgb_to_od(rgb)
        else:
            od = F.softplus(self.od_head(d0).float())
            rgb = od_to_rgb(od)
        return {"rgb": rgb, "od": od}


class _ResNetBlockGN(nn.Module):
    """Reflection-padded ResNet block with GroupNorm + SiLU (tile-shift invariant)."""

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3, padding=0),
            _gn(channels),
            nn.SiLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3, padding=0),
            _gn(channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.block(x)


class ODResNetGenerator(nn.Module):
    """GroupNorm ResNet GlobalGenerator (no 256x256 U-Net skip) with Beer-Lambert OD head.

    Eliminates full-resolution skip anchoring to PI nuclear cores (which shrinks Nissl somata)
    and replaces InstanceNorm2d with GroupNorm for seamless whole-brain 3D fMOST tiling.
    """

    def __init__(
        self,
        in_channels: int = 3,
        width: int = 64,
        n_blocks: int = 9,
        context_mode: str = "pooled",
    ):
        super().__init__()
        if context_mode not in {"pooled", "none"}:
            raise ValueError(f"Unsupported context_mode: {context_mode}")
        self.context_mode = context_mode
        self.use_context = context_mode == "pooled"

        # 256x256 stem (7x7 reflection pad, pix2pixHD-style)
        self.stem = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, width, 7, padding=0),
            _gn(width),
            nn.SiLU(inplace=True),
        )
        # 256 -> 128 -> 64 (width -> 2*width -> 4*width)
        self.down1 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(width, width * 2, 3, stride=2, padding=0),
            _gn(width * 2),
            nn.SiLU(inplace=True),
        )
        self.down2 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=0),
            _gn(width * 4),
            nn.SiLU(inplace=True),
        )

        if self.use_context:
            self.context = ContextEncoder(max(16, width // 2))
            ctx_c = max(16, width // 2) * 2
            self.gate64 = ContextGate(width * 4, ctx_c)

        self.res_blocks = nn.Sequential(*[_ResNetBlockGN(width * 4) for _ in range(n_blocks)])

        # Anti-aliased bilinear upsampling + Conv3x3 (zero ConvTranspose checkerboard)
        self.up1 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(width * 4, width * 2, 3, padding=0),
            _gn(width * 2),
            nn.SiLU(inplace=True),
        )
        self.up2 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(width * 2, width, 3, padding=0),
            _gn(width),
            nn.SiLU(inplace=True),
        )

        # Beer-Lambert Optical Density head: OD = softplus(z) >= 0, RGB = exp(-OD)
        self.od_head = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(width, 3, 7, padding=0),
        )
        nn.init.normal_(self.od_head[-1].weight, mean=0.0, std=0.01)
        nn.init.constant_(self.od_head[-1].bias, -1.7)

    def forward(
        self,
        pi: Tensor,
        region: Tensor | None = None,
        global_view: Tensor | None = None,
        xy: Tensor | None = None,
        region_bounds: Tensor | None = None,
        slide_hw: Tensor | None = None,
    ) -> dict[str, Tensor]:
        h = self.stem(pi)
        h = self.down1(h)
        h = self.down2(h)

        if self.use_context and region is not None and global_view is not None:
            gf = self.context(global_view)
            rf = self.context(region)
            full_bounds = torch.stack(
                (torch.zeros_like(slide_hw[:, 1]), torch.zeros_like(slide_hw[:, 0]),
                 slide_hw[:, 1], slide_hw[:, 0]),
                dim=1,
            )
            g_vec = _query_pooled_field(gf, full_bounds, xy, (16, 16))
            r_vec = _query_pooled_field(rf, region_bounds, xy, (16, 16))
            h = self.gate64(h, g_vec, r_vec)

        h = self.res_blocks(h)
        h = self.up1(F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False))
        h = self.up2(F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False))

        od = F.softplus(self.od_head(h).float())
        rgb = od_to_rgb(od)
        return {"rgb": rgb, "od": od}


def build_generator(cfg: dict, context_mode: str | None = None) -> nn.Module:
    """Instantiate generator from config['model'] (backward compatible with unet_od)."""
    mcfg = cfg["model"]
    arch = str(mcfg.get("arch", "unet_od")).lower()
    width = int(mcfg["width"])
    cmode = context_mode if context_mode is not None else str(mcfg.get("context_mode", "pooled"))
    if arch == "unet_od":
        return ODNisslGenerator(
            in_channels=3,
            width=width,
            context_mode=cmode,
            output_mode=str(mcfg.get("output_mode", "od")).lower(),
        )
    if arch == "resnet_od":
        return ODResNetGenerator(
            in_channels=3,
            width=width,
            n_blocks=int(mcfg.get("res_blocks", 9)),
            context_mode=cmode,
        )
    raise ValueError(f"Unsupported generator arch: {arch}")


class ControlGridRegistrar(nn.Module):
    """Training-only 8x8 control-grid registration head (32px spacing > neuron diameter).

    Takes same-modality (OD_pred.detach(), OD_gt) and predicts a smooth coarse displacement
    grid (B, 2, G, G) in pixel units, bicubically upsampled to (H, W) to warp target y -> y_u.
    Physically incapable of pinching or distorting single-cell/nucleolus morphology.
    """

    def __init__(self, grid_size: int = 8, max_disp_px: float = 4.5, base_ch: int = 24):
        super().__init__()
        self.grid_size = grid_size
        self.max_disp_px = float(max_disp_px)

        def _stage(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1),
                _gn(cout),
                nn.SiLU(),
                nn.AvgPool2d(2),
            )

        # 256 -> 128 -> 64 -> 32 -> 16 -> 8
        self.encoder = nn.Sequential(
            _stage(6, base_ch),
            _stage(base_ch, base_ch * 2),
            _stage(base_ch * 2, base_ch * 3),
            _stage(base_ch * 3, base_ch * 4),
            _stage(base_ch * 4, base_ch * 4),
        )
        self.head = nn.Sequential(
            nn.Conv2d(base_ch * 4, base_ch * 2, 3, padding=1),
            _gn(base_ch * 2),
            nn.SiLU(),
            nn.Conv2d(base_ch * 2, 2, 3, padding=1),
        )
        # Zero-initialize output layer so initial displacement is identically 0
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def predict_flow(self, od_pred_detached: Tensor, od_gt: Tensor) -> tuple[Tensor, Tensor]:
        x = torch.cat((od_pred_detached.float(), od_gt.float()), dim=1)
        feat = self.encoder(x)
        if feat.shape[-2:] != (self.grid_size, self.grid_size):
            feat = F.adaptive_avg_pool2d(feat, (self.grid_size, self.grid_size))
        u_grid = self.max_disp_px * torch.tanh(self.head(feat))  # (B, 2, G, G) in pixels
        u_full = F.interpolate(u_grid, size=od_gt.shape[-2:], mode="bicubic", align_corners=True)
        return u_grid, u_full

    @staticmethod
    def warp(img: Tensor, u_full: Tensor) -> Tensor:
        """Warp img (B, C, H, W) using pixel displacement field u_full (B, 2, H, W) = (dx, dy)."""
        b, _, h, w = img.shape
        yy = torch.linspace(-1.0, 1.0, h, device=img.device, dtype=torch.float32)
        xx = torch.linspace(-1.0, 1.0, w, device=img.device, dtype=torch.float32)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        base_grid = torch.stack((gx, gy), dim=-1)[None].expand(b, -1, -1, -1)
        dx = u_full[:, 0].float() * (2.0 / max(w - 1, 1))
        dy = u_full[:, 1].float() * (2.0 / max(h - 1, 1))
        grid = base_grid + torch.stack((dx, dy), dim=-1)
        return F.grid_sample(img.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)

    def forward(self, od_pred_detached: Tensor, od_gt: Tensor, rgb_gt: Tensor) -> dict[str, Tensor]:
        u_grid, u_full = self.predict_flow(od_pred_detached, od_gt)
        rgb_warped = self.warp(rgb_gt, u_full).clamp(0.0, 1.0)
        od_warped = self.warp(od_gt, u_full).clamp_min(0.0)
        return {"rgb_warped": rgb_warped, "od_warped": od_warped, "u_grid": u_grid, "u_full": u_full}


class PatchDiscriminator(nn.Module):
    """Anti-aliased PatchGAN (Conv3x3 + AvgPool2d, zero checkerboard; optional SN)."""

    def __init__(self, in_channels: int = 6, width: int = 64, use_sn: bool = True):
        super().__init__()
        wrap = spectral_norm if use_sn else (lambda m: m)
        chs = [in_channels, width, width * 2, width * 4, width * 4]
        self.blocks = nn.ModuleList()
        for i in range(4):
            layers: list[nn.Module] = [
                wrap(nn.Conv2d(chs[i], chs[i + 1], 3, padding=1)),
                nn.LeakyReLU(0.2, inplace=False),
            ]
            if i < 3:
                layers.append(nn.AvgPool2d(2))
            self.blocks.append(nn.Sequential(*layers))
        self.final = wrap(nn.Conv2d(chs[-1], 1, 3, padding=1))

    def forward(self, pi: Tensor, rgb: Tensor) -> tuple[Tensor, list[Tensor]]:
        x = torch.cat((pi, rgb), dim=1)
        feats: list[Tensor] = []
        for blk in self.blocks:
            x = blk(x)
            feats.append(x)
        return self.final(x), feats


class MultiScaleRelativisticDiscriminator(nn.Module):
    """3-scale (256 / 128 / 64) conditional PatchGAN for Paired Spatial-Relativistic GAN."""

    def __init__(self, in_channels: int = 6, width: int = 64, scales: int = 3, use_sn: bool = True):
        super().__init__()
        if not 1 <= scales <= 3:
            raise ValueError("scales must be in 1..3")
        self.discriminators = nn.ModuleList(
            PatchDiscriminator(in_channels, width, use_sn=use_sn) for _ in range(scales)
        )

    def forward(self, pi: Tensor, rgb: Tensor) -> list[tuple[Tensor, list[Tensor]]]:
        outs = []
        cur_pi, cur_rgb = pi, rgb
        for disc in self.discriminators:
            outs.append(disc(cur_pi, cur_rgb))
            cur_pi = F.avg_pool2d(cur_pi, 2)
            cur_rgb = F.avg_pool2d(cur_rgb, 2)
        return outs
