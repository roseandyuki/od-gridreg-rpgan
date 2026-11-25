"""Paired PI -> Nissl dataset compatible with existing manifest/slides layout.

Key improvements over legacy data.py:
- 3-channel PI input: [pi_log, pi_local_contrast, pi_linear] so dense bright
  nuclei retain their uncompressed dynamic range.
- Removes destructive +-15% uncorrelated PI gain jitter (defaults to <= +-2%),
  preserving the physical correspondence between PI intensity and Nissl depth.
- Auto-handles both train_PI and trian_PI directories, uint8/uint16 TIFFs,
  and optional slides.json (runs seamlessly in local-only mode if omitted).
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset


def load_slide_index(path: str | Path) -> dict:
    path = Path(path)
    index = json.loads(path.read_text(encoding="utf-8"))
    if not index:
        raise ValueError("Slide index is empty")
    for slide in index.values():
        if float(slide["mpp"]) <= 0:
            raise ValueError("Every PI slide needs a positive mpp value")
        cache = Path(slide["cache_path"])
        slide["cache_path"] = str(cache if cache.is_absolute() else path.parent / cache)
    return index


def normalize_pi_log(image: np.ndarray, scale: float) -> np.ndarray:
    image = image.astype(np.float32)
    return np.log1p(np.clip(image, 0.0, None) / max(scale, 1.0) * 12.0) / math.log1p(12.0)


def build_pi_3ch(patch: np.ndarray, scale: float) -> np.ndarray:
    """Return 3-channel PI: [log_compressed, local_contrast, linear_calibrated]."""
    raw_f = patch.astype(np.float32)
    pi_log = normalize_pi_log(raw_f, scale).clip(0.0, 1.0)
    bg = cv2.GaussianBlur(pi_log, (0, 0), 12)
    pi_contrast = np.clip(0.5 + (pi_log - bg) * 2.0, 0.0, 1.0)
    pi_linear = np.clip(raw_f / max(scale, 1.0), 0.0, 1.5)
    return np.stack((pi_log, pi_contrast, pi_linear), axis=0).astype(np.float32)


def _normalize_nissl_rgb(nissl: np.ndarray) -> np.ndarray:
    if nissl.ndim == 2:
        nissl = np.repeat(nissl[..., None], 3, axis=2)
    if nissl.dtype == np.uint16:
        rgb = nissl.astype(np.float32) / 65535.0
    elif nissl.dtype == np.uint8:
        rgb = nissl.astype(np.float32) / 255.0
    else:
        rgb = nissl.astype(np.float32)
        if rgb.max() > 1.5:
            rgb = rgb / (65535.0 if rgb.max() > 255.0 else 255.0)
    return np.clip(rgb.transpose(2, 0, 1), 0.0, 1.0).astype(np.float32)


def _crop_region(pyramid: np.ndarray, x: int, y: int, size: int,
                 downsample: int, output_size: int = 256) -> tuple[np.ndarray, list[int]]:
    left = int(x + 128 - size / 2)
    top = int(y + 128 - size / 2)
    right, bottom = left + size, top + size
    ds = max(int(downsample), 1)
    x0, y0 = math.floor(left / ds), math.floor(top / ds)
    x1, y1 = math.ceil(right / ds), math.ceil(bottom / ds)
    out = np.zeros((y1 - y0, x1 - x0), dtype=pyramid.dtype)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x1, pyramid.shape[1]), min(y1, pyramid.shape[0])
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = pyramid[sy0:sy1, sx0:sx1]
    resized = cv2.resize(out, (output_size, output_size), interpolation=cv2.INTER_AREA)
    return resized, [x0 * ds, y0 * ds, x1 * ds, y1 * ds]


class PairedNisslDataset(Dataset):
    """Paired PI -> Nissl 256x256 dataset with optional pooled slide context."""

    def __init__(
        self,
        dataset_root: str | Path,
        split: str = "train",
        slide_index: str | Path | None = None,
        region_um: float = 1300.0,
        augment: bool = False,
        pi_gain_jitter: float = 0.02,
        max_items: int | None = None,
        filenames: list[str] | None = None,
    ):
        self.root = Path(dataset_root)
        self.split = split
        self.region_um = float(region_um)
        self.augment = augment
        self.pi_gain_jitter = float(pi_gain_jitter)
        self.index = load_slide_index(slide_index) if slide_index else None

        # Support both standard train_PI and legacy typo trian_PI
        if split == "train":
            candidates = [self.root / "train_PI", self.root / "trian_PI"]
            self.pi_dir = next((p for p in candidates if p.is_dir()), candidates[0])
        else:
            self.pi_dir = self.root / f"{split}_PI"
        self.nissl_dir = self.root / f"{split}_Nissl"
        if not self.pi_dir.is_dir() or not self.nissl_dir.is_dir():
            raise FileNotFoundError(f"Missing paired directories: {self.pi_dir}, {self.nissl_dir}")

        manifest = self.root / "manifest.csv"
        if not manifest.is_file():
            raise FileNotFoundError(f"Missing manifest.csv in {self.root}")
        with manifest.open(newline="", encoding="utf-8-sig") as f:
            self.rows = [r for r in csv.DictReader(f) if r["split"] == split]

        for row in self.rows:
            if "filename" not in row or not row["filename"]:
                row["filename"] = f"{row['pair']}_x{int(row['x']):05d}_y{int(row['y']):05d}.tif"
            if self.index is not None and row["pair"] not in self.index:
                raise KeyError(f"Slide {row['pair']} missing from slides.json")

        if filenames is not None:
            keep = set(filenames)
            self.rows = [r for r in self.rows if r["filename"] in keep]
        if max_items is not None:
            self.rows = self.rows[:max_items]

        self._pyramids: dict[str, np.ndarray] = {}
        self._globals: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def _context(self, pair: str, x: int, y: int):
        assert self.index is not None
        meta = self.index[pair]
        if pair not in self._pyramids:
            self._pyramids[pair] = np.load(meta["cache_path"], mmap_mode="r")
            thumb = cv2.resize(self._pyramids[pair], (256, 256), interpolation=cv2.INTER_AREA)
            self._globals[pair] = normalize_pi_log(thumb, meta["scale"]).clip(0.0, 1.0)[None]
        region_px = max(256, int(round(self.region_um / meta["mpp"])))
        region, bounds = _crop_region(self._pyramids[pair], x, y, region_px, meta["downsample"])
        return (
            normalize_pi_log(region, meta["scale"]).clip(0.0, 1.0)[None].astype(np.float32),
            self._globals[pair].astype(np.float32),
            np.asarray(bounds, np.float32),
            np.asarray([meta["height"], meta["width"]], np.float32),
        )

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        filename, pair = row["filename"], row["pair"]
        pi_raw = tifffile.imread(self.pi_dir / filename)
        nissl_raw = tifffile.imread(self.nissl_dir / filename)
        if pi_raw.ndim == 3:
            pi_raw = pi_raw[..., 0]
        if pi_raw.shape != (256, 256):
            raise ValueError(f"Expected 256x256 PI patch, got {pi_raw.shape} for {filename}")

        if self.index is not None:
            scale = float(self.index[pair]["scale"])
        else:
            scale = 255.0 if pi_raw.dtype == np.uint8 else 65535.0

        pi = build_pi_3ch(pi_raw, scale)
        rgb = _normalize_nissl_rgb(nissl_raw)
        x, y = int(row.get("x", 0)), int(row.get("y", 0))

        if self.augment:
            k = int(np.random.randint(4))
            flip = bool(np.random.randint(2))
            pi = np.rot90(pi, k, axes=(-2, -1))
            rgb = np.rot90(rgb, k, axes=(-2, -1))
            if flip:
                pi = np.flip(pi, axis=-1)
                rgb = np.flip(rgb, axis=-1)
            pi = pi.copy()
            rgb = rgb.copy()
            orientation = np.asarray([k, int(flip)], np.int64)
            if self.pi_gain_jitter > 0:
                gain = float(np.random.uniform(1.0 - self.pi_gain_jitter, 1.0 + self.pi_gain_jitter))
                pi[0] = np.clip(pi[0] * gain, 0.0, 1.0)
                pi[1] = np.clip(0.5 + (pi[1] - 0.5) * gain, 0.0, 1.0)
                pi[2] = np.clip(pi[2] * gain, 0.0, 1.5)
        else:
            orientation = np.asarray([0, 0], np.int64)

        ncc_str = row.get("ncc_final") or row.get("ncc") or "1.0"
        ncc = float(ncc_str)
        quality = float(0.5 + 0.5 * np.clip((ncc - 0.7) / 0.3, 0.0, 1.0))
        if row.get("qc_reasons"):
            quality *= 0.5

        item: dict = {
            "pi": torch.from_numpy(pi),
            "rgb": torch.from_numpy(rgb),
            "ncc": torch.tensor(ncc, dtype=torch.float32),
            "quality": torch.tensor(quality, dtype=torch.float32),
            "orientation": torch.from_numpy(orientation),
            "filename": filename,
        }

        if self.index is not None:
            region, global_view, bounds, slide_hw = self._context(pair, x, y)
            item.update(
                region=torch.from_numpy(region),
                global_view=torch.from_numpy(global_view),
                xy=torch.tensor([x, y], dtype=torch.float32),
                region_bounds=torch.from_numpy(bounds),
                slide_hw=torch.from_numpy(slide_hw),
            )
        return item
