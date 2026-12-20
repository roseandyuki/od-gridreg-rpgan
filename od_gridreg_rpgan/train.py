"""Progressive 3-stage trainer for OD-GridReg-RpGAN.

Stage 1 (0 .. stage2_start):       G warmup in Optical Density space (u=0, D off)
Stage 2 (stage2_start .. stage3):  Enable 8x8 cell-rigid R + D-only warmup on aligned y_u
Stage 3 (stage3_start .. total):   Ramp Paired Spatial-Relativistic GAN + FM, anneal 1x OD
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader
import yaml

from .data import PairedNisslDataset
from .losses import (
    VGGPerceptualLoss,
    compute_soma_gate,
    green_channel_morphology_loss,
    lazy_r1_r2_penalty,
    lsgan_d_loss,
    lsgan_g_loss,
    paired_relativistic_d_loss,
    paired_relativistic_g_loss,
    registration_loss,
    scale_decoupled_od_loss,
)
from .metrics import OfflineLPIPS, compute_all_metrics
from .models import ControlGridRegistrar, MultiScaleRelativisticDiscriminator, ODNisslGenerator, build_generator
from .physics import crop_interior, rgb_to_od


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.updates = 0
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.model.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach().to(v.dtype), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cosine_lr(step: int, total_steps: int, lr_max: float, lr_min: float, warmup: int = 300) -> float:
    if warmup > 0 and step < warmup:
        return lr_max * float(step + 1) / float(warmup)
    progress = min(1.0, max(0.0, float(step - warmup) / max(1, total_steps - warmup)))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


def _gen_inputs(batch: dict, device: torch.device, use_context: bool) -> dict[str, Tensor]:
    out = {"pi": batch["pi"].to(device, non_blocking=True)}
    if use_context and "region" in batch:
        for k in ("region", "global_view", "xy", "region_bounds", "slide_hw"):
            out[k] = batch[k].to(device, non_blocking=True)
    return out


@torch.inference_mode()
def evaluate_split(
    gen: ODNisslGenerator,
    disc: MultiScaleRelativisticDiscriminator | None,
    loader: DataLoader,
    device: torch.device,
    use_context: bool,
    amp: bool,
    amp_dtype: torch.dtype,
    lpips_eval: OfflineLPIPS | None,
    interior_crop: int = 6,
) -> dict[str, float]:
    gen.eval()
    if disc is not None:
        disc.eval()
    sums: dict[str, float] = {}
    n = 0
    for batch in loader:
        inputs = _gen_inputs(batch, device, use_context)
        target = batch["rgb"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp, dtype=amp_dtype):
            pred = gen(**inputs)["rgb"]
        scores = compute_all_metrics(pred, target)
        if lpips_eval is not None:
            lp = lpips_eval(pred, target)
            if lp is not None:
                scores["lpips"] = lp
        bsz = target.shape[0]
        for k, v in scores.items():
            sums[k] = sums.get(k, 0.0) + float(v.sum().item())
        if disc is not None:
            pi_i = crop_interior(inputs["pi"], interior_crop)
            r_i = crop_interior(target, interior_crop)
            f_i = crop_interior(pred, interior_crop)
            with torch.amp.autocast(device_type=device.type, enabled=amp, dtype=amp_dtype):
                r_outs = disc(pi_i, r_i)
                f_outs = disc(pi_i, f_i)
            d_stats = paired_relativistic_d_loss(r_outs, f_outs)
            sums["d_gap"] = sums.get("d_gap", 0.0) + float(d_stats["gap"].item()) * bsz
            sums["d_win"] = sums.get("d_win", 0.0) + float(d_stats["win_rate"].item()) * bsz
        n += bsz
    return {k: v / max(n, 1) for k, v in sums.items()}


def _save_ckpt(
    path: Path,
    step: int,
    gen: ODNisslGenerator,
    ema: ModelEMA,
    reg: ControlGridRegistrar,
    disc: MultiScaleRelativisticDiscriminator,
    cfg: dict,
):
    torch.save(
        {
            "step": step,
            "generator": gen.state_dict(),
            "ema_generator": ema.model.state_dict(),
            "ema_updates": ema.updates,
            "registrar": reg.state_dict(),
            "discriminator": disc.state_dict(),
            "config": cfg,
        },
        path,
    )


def load_config(config_path: str | Path) -> dict:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train OD-GridReg-RpGAN (PI -> Nissl)")
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--slides", type=Path, default=None)
    p.add_argument("--vgg-weights", type=Path, default=None)
    p.add_argument("--lpips-weights-dir", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--max-items", type=int, default=None)
    return p


def train(cfg: dict, dataset: Path, slides: Path | None, vgg_weights: Path | None,
          lpips_weights_dir: Path | None, output: Path, device_str: str = "auto",
          max_items: int | None = None) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else torch.device(device_str)
    _set_seed(int(cfg["train"]["seed"]))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    prec = cfg["train"]["precision"]
    if device.type == "cpu":
        amp, amp_dtype, use_scaler = False, torch.float32, False
    elif prec == "bf16":
        amp, amp_dtype, use_scaler = True, torch.bfloat16, False
    elif prec == "fp16":
        amp, amp_dtype, use_scaler = True, torch.float16, True
    else:
        amp, amp_dtype, use_scaler = False, torch.float32, False

    use_context = bool(cfg["data"]["use_context"]) and (slides is not None) and (cfg["model"]["context_mode"] == "pooled")
    context_mode = "pooled" if use_context else "none"
    cfg["model"]["context_mode"] = context_mode

    output.mkdir(parents=True, exist_ok=True)
    (output / "config.resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    train_ds = PairedNisslDataset(
        dataset, "train", slides if use_context else None,
        region_um=cfg["data"]["region_um"], augment=True,
        pi_gain_jitter=cfg["data"]["pi_gain_jitter"], max_items=max_items,
    )
    val_ds = PairedNisslDataset(
        dataset, "val", slides if use_context else None,
        region_um=cfg["data"]["region_um"], augment=False,
        pi_gain_jitter=0.0, max_items=max_items,
    )
    bsz = int(cfg["train"]["batch_size"])
    workers = int(cfg["train"]["workers"]) if device.type == "cuda" else 0
    train_loader = DataLoader(train_ds, batch_size=bsz, shuffle=True, drop_last=len(train_ds) >= bsz,
                              num_workers=workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=bsz, shuffle=False,
                            num_workers=workers, pin_memory=(device.type == "cuda"))

    gen = build_generator(cfg, context_mode=context_mode).to(device)
    reg = ControlGridRegistrar(
        grid_size=int(cfg["model"]["reg_grid_size"]),
        max_disp_px=float(cfg["model"]["reg_max_disp_px"]),
    ).to(device)
    disc = MultiScaleRelativisticDiscriminator(
        in_channels=6,
        width=int(cfg["model"]["disc_width"]),
        scales=int(cfg["model"]["disc_scales"]),
        use_sn=bool(cfg["model"].get("disc_use_sn", True)),
    ).to(device)
    ema = ModelEMA(gen, decay=float(cfg["train"]["ema_decay"]))

    vgg = None
    if float(cfg["loss"]["vgg_weight"]) > 0 and vgg_weights is not None:
        vgg = VGGPerceptualLoss(
            vgg_weights,
            layers=cfg["loss"]["vgg_layers"],
            gram_layers=cfg["loss"].get("vgg_gram_layers", [3, 8]),
            gram_weight=float(cfg["loss"].get("vgg_gram_weight", 0.0)),
        ).to(device)
    elif float(cfg["loss"]["vgg_weight"]) > 0:
        print("WARNING: vgg_weight > 0 but --vgg-weights not provided; VGG perceptual loss disabled.", flush=True)

    lpips_eval = OfflineLPIPS(lpips_weights_dir, device, net=cfg["eval"]["lpips_net"]) if cfg["eval"]["lpips_enabled"] else None
    if lpips_eval is not None and lpips_eval.skip_reason:
        print(f"INFO: Offline LPIPS skipped ({lpips_eval.skip_reason})", flush=True)

    opt_g = torch.optim.AdamW(gen.parameters(), lr=float(cfg["train"]["lr_g"]), betas=(0.5, 0.999), weight_decay=1e-4)
    opt_r = torch.optim.Adam(reg.parameters(), lr=float(cfg["train"]["lr_r"]), betas=(0.9, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=float(cfg["train"]["lr_d"]), betas=(0.0, 0.99))
    scaler_g = torch.amp.GradScaler("cuda", enabled=use_scaler)
    scaler_r = torch.amp.GradScaler("cuda", enabled=use_scaler)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_scaler)

    total_steps = int(cfg["train"]["total_steps"])
    s2_start = int(cfg["train"]["stage2_start"])
    s3_start = int(cfg["train"]["stage3_start"])
    adv_ramp = max(1, int(cfg["train"]["adv_ramp_steps"]))
    crop = int(cfg["loss"]["interior_crop"])
    log_every = int(cfg["train"]["log_every"])
    val_every = int(cfg["train"]["val_every"])
    save_every = int(cfg["train"]["save_every"])

    history_path = output / "history.jsonl"
    train_iter = iter(train_loader)
    t0 = time.perf_counter()
    last_val: dict[str, float] = {}

    for step in range(1, total_steps + 1):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        lr_now = _cosine_lr(step - 1, total_steps, float(cfg["train"]["lr_g"]), float(cfg["train"]["lr_g_min"]), warmup=300)
        for pg in opt_g.param_groups:
            pg["lr"] = lr_now

        gen.train()
        reg.train()
        disc.train()

        inputs = _gen_inputs(batch, device, use_context)
        rgb_gt = batch["rgb"].to(device, non_blocking=True)
        od_gt = rgb_to_od(rgb_gt)
        quality = batch["quality"].to(device, non_blocking=True)
        ncc = batch["ncc"].to(device, non_blocking=True)

        use_reg = step >= s2_start
        use_d = step >= s2_start
        use_g_adv = step >= s3_start

        if use_g_adv:
            ramp = min(1.0, float(step - s3_start + 1) / float(adv_ramp))
        else:
            ramp = 0.0
        cur_adv = float(cfg["loss"]["adv_weight"]) * ramp
        cur_fm = float(cfg["loss"]["fm_weight"]) * ramp
        cur_w1 = float(cfg["loss"]["od_w1_start"]) + (float(cfg["loss"]["od_w1_end"]) - float(cfg["loss"]["od_w1_start"])) * ramp

        # 1) Forward G
        with torch.amp.autocast(device_type=device.type, enabled=amp, dtype=amp_dtype):
            g_out = gen(**inputs)
            rgb_pred, od_pred = g_out["rgb"], g_out["od"]

        # 2) Optional Stage 2+: Update 8x8 cell-rigid registration head R on (OD_pred.detach(), OD_gt)
        r_loss_val = 0.0
        u_hi_mean = u_lo_mean = 0.0
        if use_reg:
            opt_r.zero_grad(set_to_none=True)
            r_out = reg(od_pred.detach(), od_gt, rgb_gt)
            r_losses = registration_loss(
                od_pred.detach(), r_out["od_warped"], r_out["u_grid"], quality,
                mag_weight=float(cfg["loss"]["reg_mag_weight"]),
                tv_weight=float(cfg["loss"]["reg_tv_weight"]),
                interior_crop=crop,
            )
            scaler_r.scale(r_losses["total"]).backward()
            scaler_r.unscale_(opt_r)
            torch.nn.utils.clip_grad_norm_(reg.parameters(), float(cfg["train"]["grad_clip"]))
            scaler_r.step(opt_r)
            scaler_r.update()
            r_loss_val = float(r_losses["total"].item())
            rgb_target = r_out["rgb_warped"].detach()
            od_target = r_out["od_warped"].detach()
            # Per-sample displacement magnitude (px)
            u_mag = r_out["u_full"].detach().norm(dim=1).mean(dim=(1, 2))
            hi_mask = ncc >= 0.75
            lo_mask = ~hi_mask
            if hi_mask.any():
                u_hi_mean = float(u_mag[hi_mask].mean().item())
            if lo_mask.any():
                u_lo_mean = float(u_mag[lo_mask].mean().item())
        else:
            rgb_target = rgb_gt
            od_target = od_gt

        # 3) Optional Stage 2+: Update Discriminator D (RpGAN or LSGAN)
        gan_type = str(cfg["loss"].get("gan_type", "rpgan")).lower()
        d_loss_val = d_gap_val = d_win_val = r12_val = 0.0
        pi_int = crop_interior(inputs["pi"], crop)
        real_int = crop_interior(rgb_target, crop)
        fake_int_det = crop_interior(rgb_pred.detach(), crop)
        if use_d:
            for p in disc.parameters():
                p.requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp, dtype=amp_dtype):
                r_outs = disc(pi_int, real_int)
                f_outs = disc(pi_int, fake_int_det)
                d_res = lsgan_d_loss(r_outs, f_outs) if gan_type == "lsgan" else paired_relativistic_d_loss(r_outs, f_outs)
                d_total = d_res["loss"]
            if float(cfg["loss"]["r1_gamma"]) > 0 and (step % int(cfg["loss"]["r1_every"]) == 0):
                r12 = lazy_r1_r2_penalty(disc, pi_int, real_int, fake_int_det)
                d_total = d_total + float(cfg["loss"]["r1_gamma"]) * float(cfg["loss"]["r1_every"]) * 0.5 * r12
                r12_val = float(r12.item())
            scaler_d.scale(d_total).backward()
            scaler_d.unscale_(opt_d)
            torch.nn.utils.clip_grad_norm_(disc.parameters(), float(cfg["train"]["grad_clip"]))
            scaler_d.step(opt_d)
            scaler_d.update()
            d_loss_val = float(d_res["loss"].item())
            d_gap_val = float(d_res["gap"].item())
            d_win_val = float(d_res["win_rate"].item())

        # 4) Update Generator G
        opt_g.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp, dtype=amp_dtype):
            out_mode = str(cfg["model"].get("output_mode", "od")).lower()
            recon_pred = rgb_pred if out_mode == "rgb" else od_pred
            recon_target = rgb_target if out_mode == "rgb" else od_target
            od_loss = scale_decoupled_od_loss(
                recon_pred, recon_target, quality,
                w4=float(cfg["loss"]["od_w4"]),
                w2=float(cfg["loss"]["od_w2"]),
                w1=cur_w1,
                interior_crop=crop,
                fg_boost=float(cfg["loss"].get("od_fg_boost", 0.0)),
                fg_floor=float(cfg["loss"].get("od_fg_floor", 0.18)),
                fg_span=float(cfg["loss"].get("od_fg_span", 0.35)),
                lowpass_sigma=float(cfg["loss"].get("od_lowpass_sigma", 0.0)),
            )
            g_total = od_loss
            morph_val = 0.0
            morph_w = float(cfg["loss"].get("morph_weight", 0.0))
            if morph_w > 0:
                m_loss = green_channel_morphology_loss(
                    od_pred, od_target,
                    interior_crop=crop,
                    log_sigmas=cfg["loss"].get("morph_log_sigmas", [1.5, 2.5, 4.0]),
                    grad_weight=float(cfg["loss"].get("morph_grad_weight", 1.0)),
                    log_weight=float(cfg["loss"].get("morph_log_weight", 1.0)),
                )
                g_total = g_total + morph_w * m_loss
                morph_val = float(m_loss.item())
            vgg_val = 0.0
            if vgg is not None:
                v_loss = vgg(rgb_pred, rgb_target, interior_crop=crop)
                g_total = g_total + float(cfg["loss"]["vgg_weight"]) * v_loss
                vgg_val = float(v_loss.item())

            g_adv_val = g_fm_val = 0.0
            if use_g_adv and (cur_adv > 0 or cur_fm > 0):
                for p in disc.parameters():
                    p.requires_grad_(False)
                with torch.no_grad():
                    r_outs_g = disc(pi_int, real_int)
                f_outs_g = disc(pi_int, crop_interior(rgb_pred, crop))
                if gan_type == "lsgan":
                    g_gan = lsgan_g_loss(r_outs_g, f_outs_g, fm_weight=1.0)
                else:
                    soma_gate = None
                    if bool(cfg["loss"].get("adv_soma_gate", False)):
                        soma_gate = compute_soma_gate(
                            crop_interior(od_target, crop),
                            bg_weight=float(cfg["loss"].get("adv_bg_weight", 0.10)),
                            od_floor=float(cfg["loss"].get("adv_od_floor", 0.16)),
                            od_span=float(cfg["loss"].get("adv_od_span", 0.25)),
                        )
                    g_gan = paired_relativistic_g_loss(r_outs_g, f_outs_g, fm_weight=1.0, soma_gate=soma_gate)
                g_total = g_total + cur_adv * g_gan["adv"] + cur_fm * g_gan["fm"]
                g_adv_val = float(g_gan["adv"].item())
                g_fm_val = float(g_gan["fm"].item())

        if not torch.isfinite(g_total):
            raise FloatingPointError(f"Non-finite G loss at step {step}")
        scaler_g.scale(g_total).backward()
        scaler_g.unscale_(opt_g)
        torch.nn.utils.clip_grad_norm_(gen.parameters(), float(cfg["train"]["grad_clip"]))
        scaler_g.step(opt_g)
        scaler_g.update()
        ema.update(gen)

        if step == 1 or step % log_every == 0 or step == total_steps:
            elapsed = time.perf_counter() - t0
            rec = {
                "step": step,
                "stage": 3 if use_g_adv else (2 if use_reg else 1),
                "lr_g": lr_now,
                "od_loss": float(od_loss.item()),
                "morph": morph_val,
                "vgg": vgg_val,
                "g_adv": g_adv_val,
                "fm": g_fm_val,
                "d_loss": d_loss_val,
                "d_gap": d_gap_val,
                "d_win": d_win_val,
                "r12": r12_val,
                "r_loss": r_loss_val,
                "u_hi": u_hi_mean,
                "u_lo": u_lo_mean,
                "sec": round(elapsed, 1),
            }
            with history_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[step {step:5d}/{total_steps} S{rec['stage']}] "
                f"od={rec['od_loss']:.4f} morph={morph_val:.4f} vgg={vgg_val:.4f} adv={g_adv_val:.4f} fm={g_fm_val:.4f} | "
                f"d={d_loss_val:.4f} gap={d_gap_val:+.3f} win={d_win_val:.3f} | "
                f"u_hi={u_hi_mean:.2f} u_lo={u_lo_mean:.2f}px ({elapsed:.0f}s)",
                flush=True,
            )

        if step % val_every == 0 or step == total_steps:
            last_val = evaluate_split(
                ema.model, disc if use_d else None, val_loader, device, use_context,
                amp, amp_dtype, lpips_eval, interior_crop=crop,
            )
            val_rec = {"step": step, "split": "val", **last_val}
            with history_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(val_rec) + "\n")
            print(
                f"  >>> VAL@{step}: " + " ".join(f"{k}={v:.4f}" for k, v in last_val.items()),
                flush=True,
            )

        if step % save_every == 0 or step == total_steps:
            _save_ckpt(output / f"ckpt_{step:05d}.pt", step, gen, ema, reg, disc, cfg)
            _save_ckpt(output / "latest.pt", step, gen, ema, reg, disc, cfg)

    (output / "DONE").write_text(json.dumps({"step": total_steps, "val": last_val}, indent=2), encoding="utf-8")
    return last_val


def main():
    args = build_parser().parse_args()
    cfg = load_config(args.config)
    if args.total_steps is not None:
        cfg["train"]["total_steps"] = args.total_steps
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    train(
        cfg, args.dataset, args.slides, args.vgg_weights,
        args.lpips_weights_dir, args.output, args.device, args.max_items,
    )


if __name__ == "__main__":
    main()
