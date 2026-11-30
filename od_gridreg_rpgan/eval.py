"""Standalone evaluator and 3x/6x zoom montage exporter for OD-GridReg-RpGAN."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from .data import PairedNisslDataset
from .metrics import OfflineLPIPS, compute_all_metrics
from .models import MultiScaleRelativisticDiscriminator, ODNisslGenerator
from .train import evaluate_split


def _to_u8(arr_chw: np.ndarray) -> np.ndarray:
    arr = np.clip(arr_chw.transpose(1, 2, 0), 0.0, 1.0)
    return (arr * 255.0 + 0.5).astype(np.uint8)


def _save_zoom_montage(pi_chw: np.ndarray, gt_chw: np.ndarray, pred_chw: np.ndarray,
                       out_path: Path, zoom: int = 3):
    pi_vis = np.repeat(np.clip(pi_chw[0:1], 0.0, 1.0), 3, axis=0)
    h, w = gt_chw.shape[1:]
    crop_sz = max(32, h // zoom)
    y0, x0 = (h - crop_sz) // 2, (w - crop_sz) // 2
    panels = []
    for img in (pi_vis, gt_chw, pred_chw):
        sub = _to_u8(img[:, y0:y0 + crop_sz, x0:x0 + crop_sz])
        pil = Image.fromarray(sub).resize((crop_sz * zoom, crop_sz * zoom), Image.Resampling.NEAREST)
        panels.append(np.asarray(pil))
    strip = np.concatenate(panels, axis=1)
    Image.fromarray(strip).save(out_path)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate OD-GridReg-RpGAN checkpoint")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--slides", type=Path, default=None)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--lpips-weights-dir", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="auto")
    p.add_argument("--zoom-tiles", nargs="*", default=[])
    p.add_argument("--max-items", type=int, default=None)
    return p


@torch.inference_mode()
def run_eval(checkpoint: Path, dataset: Path, slides: Path | None, split: str,
             lpips_weights_dir: Path | None, output: Path, batch_size: int = 8,
             device_str: str = "auto", zoom_tiles: list[str] | None = None,
             max_items: int | None = None) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else torch.device(device_str)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    use_context = cfg["model"]["context_mode"] == "pooled" and slides is not None

    gen = ODNisslGenerator(
        in_channels=3, width=int(cfg["model"]["width"]),
        context_mode="pooled" if use_context else "none",
    ).to(device)
    gen.load_state_dict(ckpt.get("ema_generator", ckpt["generator"]))
    gen.eval()

    disc = None
    if "discriminator" in ckpt:
        disc = MultiScaleRelativisticDiscriminator(
            in_channels=6,
            width=int(cfg["model"]["disc_width"]),
            scales=int(cfg["model"]["disc_scales"]),
            use_sn=bool(cfg["model"].get("disc_use_sn", True)),
        ).to(device)
        disc.load_state_dict(ckpt["discriminator"])
        disc.eval()

    ds = PairedNisslDataset(
        dataset, split, slides if use_context else None,
        region_um=cfg["data"]["region_um"], augment=False,
        pi_gain_jitter=0.0, max_items=max_items,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    lpips_eval = OfflineLPIPS(lpips_weights_dir, device, net=cfg["eval"]["lpips_net"])
    amp = device.type == "cuda" and cfg["train"]["precision"] == "bf16"
    amp_dtype = torch.bfloat16 if amp else torch.float32

    summary = evaluate_split(
        gen, disc, loader, device, use_context, amp, amp_dtype,
        lpips_eval, interior_crop=int(cfg["loss"]["interior_crop"]),
    )
    output.mkdir(parents=True, exist_ok=True)
    result = {
        "checkpoint": str(checkpoint),
        "step": ckpt.get("step"),
        "split": split,
        "count": len(ds),
        "lpips_skipped": lpips_eval.skip_reason,
        "metrics": summary,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    # Export 3x and 6x zoom strips (PI | GT | Pred) for requested tiles or first 4 tiles
    targets = set(zoom_tiles or [])
    fig_dir = output / "figures"
    fig_dir.mkdir(exist_ok=True)
    exported = 0
    for idx, row in enumerate(ds.rows):
        fn = row["filename"]
        if targets and fn not in targets:
            continue
        if not targets and exported >= 4:
            break
        sample = ds[idx]
        pi = sample["pi"][None].to(device)
        kwargs = {"pi": pi}
        if use_context and "region" in sample:
            for k in ("region", "global_view", "xy", "region_bounds", "slide_hw"):
                kwargs[k] = sample[k][None].to(device)
        pred = gen(**kwargs)["rgb"][0].cpu().numpy()
        stem = Path(fn).stem
        _save_zoom_montage(sample["pi"].numpy(), sample["rgb"].numpy(), pred, fig_dir / f"zoom3x_{stem}.png", zoom=3)
        _save_zoom_montage(sample["pi"].numpy(), sample["rgb"].numpy(), pred, fig_dir / f"zoom6x_{stem}.png", zoom=6)
        exported += 1

    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    args = build_parser().parse_args()
    run_eval(
        args.checkpoint, args.dataset, args.slides, args.split,
        args.lpips_weights_dir, args.output, args.batch_size,
        args.device, args.zoom_tiles, args.max_items,
    )


if __name__ == "__main__":
    main()
