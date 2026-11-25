# OD-GridReg-RpGAN: Physics-Anchored Virtual Nissl Staining (PI → Nissl)

A clean, standalone PyTorch implementation of a unified single-stage progressive framework for paired **PI (Propidium Iodide) → Nissl** virtual staining, designed to achieve **both high structural fidelity (SSIM/MS-SSIM/PSNR) and crisp cellular morphology (closed nuclear membranes, dark-purple nucleoli, and natural neuropil texture)**.

## Core Design (4 Orthogonal Pillars)

1. **Physical Optical Density (OD) Representation & Clean PI Input** (`physics.py`, `data.py`, `models.py`)
   - **Fixes destructive PI gain augmentation**: removes the `±15%` uncorrelated random PI gain jitter that broke the physical link between PI fluorescence intensity and Nissl staining depth, and adds an uncompressed linear PI intensity channel (`3ch PI = [pi_log, pi_local_contrast, pi_linear]`).
   - **Beer–Lambert OD Output Head**: predicts non-negative 3-channel Optical Density $\widehat{\text{OD}} = \operatorname{softplus}(z)$ and converts to brightfield transmittance via $\hat{Y} = \exp(-\widehat{\text{OD}})$ (bias initialized to `-1.7` so step 0 starts at Nissl background `~0.84`). Computing reconstruction losses in OD space naturally amplifies deep-purple nucleolus/membrane gradients by ~10× without heuristic dark weights.
   - **Full-Resolution Edge Preservation**: adds 2 full-resolution `256×256` residual blocks (no `0.7071` skip attenuation) before the first downsampling so sharp 1.5 px nuclear rims in PI pass directly to the decoder.

2. **Cell-Rigid 8×8 Control-Grid Registration Head $R$** (`models.py`, `losses.py`)
   - Training-only lightweight 4-stage pyramid (`256 → 8`) operating on `(OD(ŷ.detach()), OD(y))` that outputs a coarse **`8×8×2` displacement control grid** (spacing `32 px ≈ 21 µm`, larger than a single neuron!), bicubically upsampled to `256×256` and bounded to `±4.5 px`.
   - Physically **incapable of distorting single-cell or nucleolus morphology**, while cleanly absorbing 1–4 px residual cross-modal registration drift.
   - All losses (OD reconstruction, VGG19, and conditional D) are evaluated consistently on the same aligned interior `[6:-6, 6:-6]` (`244×244`), eliminating double-ghosting and warp-border artifacts. Discarded at inference (zero inference overhead, preserves exact PI coordinates).

3. **Scale-Decoupled OD Loss** (`losses.py`)
   - Strong `4×` (`1.0`) and `2×` (`0.7`) downsampled OD Charbonnier losses lock cell positions, staining depth, and macro SSIM/PSNR.
   - `1×` full-resolution pixel OD loss smoothly anneals from `0.5 → 0.10` when adversarial refinement starts, preventing 1 px L1 from smearing nuclear rims or painting flat plastic-gray backgrounds.

4. **Paired Spatial-Relativistic Multi-Scale PatchGAN (RpGAN / R3GAN)** (`models.py`, `losses.py`)
   - Compares real and fake **head-to-head at the exact same `(sample i, spatial location h, w)` on the exact same PI**:
     $$\Delta D^{(s)}_{i,h,w} = D^{(s)}(\text{PI}_i, y_{u,i})_{h,w} - D^{(s)}(\text{PI}_i, \hat{y}_i)_{h,w}$$
   - Optimized with smooth `softplus(-ΔD)` / `softplus(ΔD)` + fp32 zero-centered Lazy **R1 + R2** gradient penalty + multi-scale Feature Matching (`SN + Conv3x3 + AvgPool2d(2)`). Cancels additive cross-slide brightness offsets per patch and eliminates Hinge=2 constant collapse.

## Progressive 3-Stage Curriculum (Single Run, 12k Steps)

- **Stage 1 (`0 – 1,500` steps)**: $G$ OD warmup ($u \equiv 0$, $D$ off) — establishes clean cell somas in OD space.
- **Stage 2 (`1,500 – 3,000` steps)**: Enable $8\times 8$ Control-Grid $R$ + warm up $D$ on `(PI, y_u)` vs `(PI, ŷ.detach())` (`λ_adv = 0`).
- **Stage 3 (`3,000 – 12,000` steps)**: Ramp `λ_adv: 0 → 0.15` over 1,000 steps, anneal `1×` OD weight `0.5 → 0.10`, joint optimization with `EMA(0.999)` and Cosine LR.

## Quick Start (Training Machine)

```bash
git clone <REPO_URL>
cd od_gridreg_rpgan
pip install -r requirements.txt

# 1. Run CPU unit & smoke tests first
pytest tests/ -q

# 2. Train (replace paths with your dataset & local VGG19 / LPIPS weights)
python -m od_gridreg_rpgan.train \
  --config configs/default.yaml \
  --dataset /path/to/dataset \
  --slides /path/to/slides.json \
  --vgg-weights /path/to/weights/vgg19-dcbb9e9d.pth \
  --lpips-weights-dir /path/to/weights \
  --output runs/od_gridreg_rpgan_v1

# 3. Evaluate & export 3x/6x zoom comparison figures
python -m od_gridreg_rpgan.eval \
  --checkpoint runs/od_gridreg_rpgan_v1/ckpt_12000.pt \
  --dataset /path/to/dataset \
  --slides /path/to/slides.json \
  --split test \
  --lpips-weights-dir /path/to/weights \
  --output runs/od_gridreg_rpgan_v1/eval_test \
  --zoom-tiles 012_x06656_y05248.tif 108_x05888_y01152.tif 011_x11008_y04224.tif 012_x07168_y02816.tif
```

> **Note on `LPIPS-Alex`**: Strictly excluded from training losses and used **only** as an independent evaluation metric (offline local weights; gracefully skipped if absent).
