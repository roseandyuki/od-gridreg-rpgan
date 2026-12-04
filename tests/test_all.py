"""Comprehensive CPU unit and end-to-end smoke tests for OD-GridReg-RpGAN."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import tifffile
import torch

from od_gridreg_rpgan.eval import run_eval
from od_gridreg_rpgan.losses import (
    _gram_matrix,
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
from od_gridreg_rpgan.metrics import compute_all_metrics
from od_gridreg_rpgan.models import (
    ControlGridRegistrar,
    MultiScaleRelativisticDiscriminator,
    ODNisslGenerator,
    ODResNetGenerator,
    build_generator,
)
from od_gridreg_rpgan.physics import crop_interior, od_to_rgb, rgb_to_od
from od_gridreg_rpgan.train import load_config, train


def test_beer_lambert_roundtrip_and_dark_gradient_ratio():
    rgb = torch.tensor([0.25, 0.50, 0.80, 0.85]).view(1, 1, 2, 2)
    od = rgb_to_od(rgb)
    rec = od_to_rgb(od)
    assert torch.allclose(rgb, rec, atol=1e-5)
    # Deep purple nucleolus delta (0.25 vs 0.50) vs background delta (0.80 vs 0.85)
    dark_delta = float((od[0, 0, 0, 0] - od[0, 0, 0, 1]).abs())
    bg_delta = float((od[0, 0, 1, 0] - od[0, 0, 1, 1]).abs())
    assert dark_delta / bg_delta > 10.0


def test_generator_init_near_nissl_background_and_backward():
    gen = ODNisslGenerator(in_channels=3, width=16, context_mode="none")
    pi = torch.rand(2, 3, 256, 256)
    out = gen(pi)
    assert out["rgb"].shape == (2, 3, 256, 256)
    assert out["od"].shape == (2, 3, 256, 256)
    # Initial bias -1.7 -> RGB near ~0.84 background
    mean_rgb = float(out["rgb"].detach().mean())
    assert 0.78 < mean_rgb < 0.90
    loss = out["od"].mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in gen.parameters())


def test_control_grid_registrar_zero_init_and_bounded_warp():
    reg = ControlGridRegistrar(grid_size=8, max_disp_px=4.5, base_ch=8)
    od_p = torch.rand(2, 3, 256, 256)
    od_g = torch.rand(2, 3, 256, 256)
    rgb_g = od_to_rgb(od_g)
    out = reg(od_p, od_g, rgb_g)
    assert out["u_grid"].shape == (2, 2, 8, 8)
    assert out["u_full"].shape == (2, 2, 256, 256)
    # Zero-initialized output layer -> exact identity warp at step 0 (within float32 grid_sample tolerance)
    assert float(out["u_grid"].detach().abs().max()) < 1e-6
    assert torch.allclose(out["rgb_warped"].detach(), rgb_g, atol=1e-4)
    # Non-zero forward + loss backward
    with torch.no_grad():
        reg.head[-1].weight.fill_(0.05)
    out2 = reg(od_p, od_g, rgb_g)
    assert float(out2["u_grid"].abs().max()) <= 4.5 + 1e-5
    losses = registration_loss(od_p, out2["od_warped"], out2["u_grid"], torch.ones(2))
    losses["total"].backward()
    assert torch.isfinite(losses["total"])


def test_paired_relativistic_discriminator_and_r1_r2():
    for use_sn in (True, False):
        disc = MultiScaleRelativisticDiscriminator(in_channels=6, width=16, scales=3, use_sn=use_sn)
        pi = torch.rand(2, 3, 244, 244)
        real = torch.rand(2, 3, 244, 244)
        fake = torch.rand(2, 3, 244, 244, requires_grad=True)
        r_outs = disc(pi, real)
        f_outs = disc(pi, fake)
        d_res = paired_relativistic_d_loss(r_outs, f_outs)
        g_res = paired_relativistic_g_loss(r_outs, f_outs, fm_weight=2.0)
        r12 = lazy_r1_r2_penalty(disc, pi, real, fake.detach())
        assert torch.isfinite(d_res["loss"])
        assert torch.isfinite(g_res["total"])
        assert torch.isfinite(r12) and float(r12) >= 0.0
        g_res["total"].backward()
        assert fake.grad is not None and torch.isfinite(fake.grad).all()
    feat = torch.randn(2, 16, 32, 32)
    gram = _gram_matrix(feat)
    assert gram.shape == (2, 16, 16) and torch.isfinite(gram).all()
    # Verify Beer-Lambert soma gate suppresses background (~0.1) and preserves somata (~1.0)
    od_sample = torch.full((2, 3, 244, 244), 0.14)
    od_sample[:, :, 60:180, 60:180] = 0.55
    gate = compute_soma_gate(od_sample, bg_weight=0.10, od_floor=0.16, od_span=0.25)
    assert float(gate[:, :, 10, 10].mean()) < 0.12
    assert float(gate[:, :, 120, 120].mean()) > 0.99
    g_gated = paired_relativistic_g_loss(r_outs, f_outs, fm_weight=1.0, soma_gate=gate)
    assert torch.isfinite(g_gated["total"]) and float(g_gated["adv"]) < float(g_res["adv"])


def test_metrics_identical_and_scale_decoupled_loss():
    x = torch.rand(2, 3, 256, 256).clamp(0.1, 0.9)
    m = compute_all_metrics(x, x)
    assert float(m["ssim"].mean()) > 0.999
    assert float(m["ms_ssim"].mean()) > 0.999
    assert abs(float(m["mid_ncc"].mean()) - 1.0) < 1e-4
    assert abs(float(m["hf_ratio"].mean()) - 1.0) < 1e-4
    assert abs(float(m["dark_grad"].mean()) - 1.0) < 1e-4
    od = rgb_to_od(x)
    l0 = scale_decoupled_od_loss(od, od, torch.ones(2), w4=1.0, w2=0.7, w1=0.5, interior_crop=6)
    assert float(l0) < 0.005
    # Verify Beer-Lambert foreground soma weighting emphasizes high-OD soma error over low-OD background error
    od_bg = torch.full((1, 3, 64, 64), 0.15)
    od_bg[:, :, 20:44, 20:44] = 0.60  # high-OD soma patch
    err_fg = od_bg.clone()
    err_fg[:, :, 24:36, 24:36] -= 0.20  # error inside soma
    err_bg = od_bg.clone()
    err_bg[:, :, 8:20, 8:20] -= 0.20    # identical-area error in background
    l_fg = scale_decoupled_od_loss(err_fg, od_bg, torch.ones(1), w4=0.0, w2=0.0, w1=1.0, interior_crop=4, fg_boost=2.5)
    l_bg = scale_decoupled_od_loss(err_bg, od_bg, torch.ones(1), w4=0.0, w2=0.0, w1=1.0, interior_crop=4, fg_boost=2.5)
    assert float(l_fg) > float(l_bg) * 2.0


def test_end_to_end_progressive_smoke(tmp_path: Path):
    """Run a full 6-step progressive 3-stage training + evaluation on synthetic TIFFs."""
    ds_root = tmp_path / "synth_ds"
    for split in ("train", "val", "test"):
        (ds_root / f"{split}_PI").mkdir(parents=True)
        (ds_root / f"{split}_Nissl").mkdir(parents=True)

    rows = []
    rng = np.random.default_rng(42)
    for split, count in (("train", 4), ("val", 2), ("test", 2)):
        for i in range(count):
            fn = f"01_x{i*128:05d}_y00000.tif"
            pi = rng.integers(0, 255, size=(256, 256), dtype=np.uint8)
            nissl = rng.integers(60, 230, size=(256, 256, 3), dtype=np.uint8)
            tifffile.imwrite(ds_root / f"{split}_PI" / fn, pi)
            tifffile.imwrite(ds_root / f"{split}_Nissl" / fn, nissl)
            rows.append({"split": split, "pair": "01", "x": i * 128, "y": 0, "ncc_final": 0.80 if i % 2 == 0 else 0.65, "filename": fn})

    with (ds_root / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "pair", "x", "y", "ncc_final", "filename"])
        writer.writeheader()
        writer.writerows(rows)

    cfg = load_config(Path(__file__).resolve().parent.parent / "configs" / "default.yaml")
    cfg["data"]["use_context"] = False
    cfg["model"]["width"] = 8
    cfg["model"]["disc_width"] = 8
    cfg["loss"]["vgg_weight"] = 0.0
    cfg["loss"]["r1_every"] = 2
    cfg["train"]["batch_size"] = 2
    cfg["train"]["workers"] = 0
    cfg["train"]["total_steps"] = 6
    cfg["train"]["stage2_start"] = 2
    cfg["train"]["stage3_start"] = 4
    cfg["train"]["adv_ramp_steps"] = 2
    cfg["train"]["log_every"] = 2
    cfg["train"]["val_every"] = 6
    cfg["train"]["save_every"] = 6
    cfg["train"]["precision"] = "fp32"

    out_dir = tmp_path / "run_out"
    val_metrics = train(cfg, ds_root, None, None, None, out_dir, device_str="cpu")
    assert (out_dir / "DONE").is_file()
    assert (out_dir / "ckpt_00006.pt").is_file()
    assert "ssim" in val_metrics and "mid_ncc" in val_metrics

    eval_dir = tmp_path / "eval_out"
    eval_res = run_eval(out_dir / "ckpt_00006.pt", ds_root, None, "test", None, eval_dir, batch_size=2, device_str="cpu")
    assert (eval_dir / "metrics.json").is_file()
    assert eval_res["count"] == 2
    assert any((eval_dir / "figures").glob("zoom3x_*.png"))
    assert any((eval_dir / "figures").glob("zoom6x_*.png"))


def test_resnet_od_green_morph_lowpass_and_lsgan():
    gen = ODResNetGenerator(in_channels=3, width=16, n_blocks=2, context_mode="none")
    pi = torch.rand(2, 3, 256, 256)
    out = gen(pi)
    assert out["rgb"].shape == (2, 3, 256, 256)
    assert out["od"].shape == (2, 3, 256, 256)
    assert 0.78 < float(out["rgb"].detach().mean()) < 0.90
    out["od"].mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in gen.parameters())

    # Factory backward compatibility
    assert isinstance(build_generator({"model": {"width": 8, "context_mode": "none"}}), ODNisslGenerator)
    assert isinstance(build_generator({"model": {"arch": "resnet_od", "width": 8, "res_blocks": 2, "context_mode": "none"}}), ODResNetGenerator)

    # Green-channel morphology loss: zero on identical, positive + finite grad on perturbed
    od_gt = torch.rand(2, 3, 64, 64).clamp(0.1, 0.8)
    assert float(green_channel_morphology_loss(od_gt, od_gt, interior_crop=4)) < 1e-6
    od_p = (od_gt + 0.05 * torch.randn_like(od_gt)).detach().requires_grad_(True)
    ml = green_channel_morphology_loss(od_p, od_gt, interior_crop=4)
    assert float(ml) > 0.0
    ml.backward()
    assert od_p.grad is not None and torch.isfinite(od_p.grad).all()

    # Low-pass OD anchor suppresses high-frequency checkerboard penalty vs raw 1x OD
    od_base = torch.full((1, 3, 64, 64), 0.30)
    grid_y, grid_x = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
    checker = ((grid_x + grid_y) % 2).float().view(1, 1, 64, 64) * 0.20 - 0.10
    od_hf = od_base + checker
    l_raw = scale_decoupled_od_loss(od_hf, od_base, torch.ones(1), w4=0.0, w2=0.0, w1=1.0, interior_crop=4, lowpass_sigma=0.0)
    l_lp = scale_decoupled_od_loss(od_hf, od_base, torch.ones(1), w4=0.0, w2=0.0, w1=1.0, interior_crop=4, lowpass_sigma=3.0)
    assert float(l_lp) < float(l_raw) * 0.15

    # LSGAN losses
    disc = MultiScaleRelativisticDiscriminator(in_channels=6, width=8, scales=3, use_sn=True)
    pi_d = torch.rand(2, 3, 128, 128)
    real_d = torch.rand(2, 3, 128, 128)
    fake_d = torch.rand(2, 3, 128, 128, requires_grad=True)
    r_outs = disc(pi_d, real_d)
    f_outs = disc(pi_d, fake_d)
    d_ls = lsgan_d_loss(r_outs, f_outs)
    g_ls = lsgan_g_loss(r_outs, f_outs, fm_weight=10.0)
    assert torch.isfinite(d_ls["loss"]) and torch.isfinite(g_ls["total"])
    g_ls["total"].backward()
    assert fake_d.grad is not None and torch.isfinite(fake_d.grad).all()


def test_plan_a_and_plan_b_configs_smoke(tmp_path: Path):
    """End-to-end smoke test for both Plan A (Freq-OD-LSGAN) and Plan B (Non-GAN Morph)."""
    ds_root = tmp_path / "synth_ab"
    for split in ("train", "val", "test"):
        (ds_root / f"{split}_PI").mkdir(parents=True)
        (ds_root / f"{split}_Nissl").mkdir(parents=True)

    rows = []
    rng = np.random.default_rng(7)
    for split, count in (("train", 4), ("val", 2), ("test", 2)):
        for i in range(count):
            fn = f"02_x{i*128:05d}_y00000.tif"
            tifffile.imwrite(ds_root / f"{split}_PI" / fn, rng.integers(0, 255, size=(256, 256), dtype=np.uint8))
            tifffile.imwrite(ds_root / f"{split}_Nissl" / fn, rng.integers(60, 230, size=(256, 256, 3), dtype=np.uint8))
            rows.append({"split": split, "pair": "02", "x": i * 128, "y": 0, "ncc_final": 0.85, "filename": fn})
    with (ds_root / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "pair", "x", "y", "ncc_final", "filename"])
        w.writeheader()
        w.writerows(rows)

    cfg_dir = Path(__file__).resolve().parent.parent / "configs"
    for name in ("plan_b_nongan_morph_10k.yaml", "plan_a_freq_od_lsgan_10k.yaml"):
        cfg = load_config(cfg_dir / name)
        cfg["data"]["use_context"] = False
        cfg["model"]["width"] = 8
        cfg["model"]["res_blocks"] = 2
        cfg["model"]["disc_width"] = 8
        cfg["loss"]["vgg_weight"] = 0.0
        cfg["train"]["batch_size"] = 2
        cfg["train"]["workers"] = 0
        cfg["train"]["total_steps"] = 4
        if "plan_a" in name:
            cfg["train"]["stage2_start"] = 2
            cfg["train"]["stage3_start"] = 3
            cfg["train"]["adv_ramp_steps"] = 2
        cfg["train"]["log_every"] = 2
        cfg["train"]["val_every"] = 4
        cfg["train"]["save_every"] = 4
        cfg["train"]["precision"] = "fp32"

        out_dir = tmp_path / name.replace(".yaml", "")
        val_m = train(cfg, ds_root, None, None, None, out_dir, device_str="cpu")
        assert (out_dir / "DONE").is_file()
        assert "ssim" in val_m
        ev_dir = tmp_path / (name.replace(".yaml", "") + "_eval")
        ev = run_eval(out_dir / "ckpt_00004.pt", ds_root, None, "test", None, ev_dir, batch_size=2, device_str="cpu")
        assert ev["count"] == 2
