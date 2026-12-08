# APICE: Atmospheric Physics-Inspired Cross-Modal Enhancement for Infrared–Visible Image Fusion

Official PyTorch implementation of **APICE** (*Atmospheric Physics-Inspired Cross-Modal Enhancement for Infrared–Visible Image Fusion*, submitted to *Expert Systems with Applications*).

---

## Network Architecture

![APICE Framework](assets/APICE_framework.png)

### Repository Structure

```text
APICECode/
├── assets/
│   └── APICE_framework.png   # Overall Enhance-Before-Fusion architecture diagram
├── models/
│   ├── backbone/
│   │   ├── APICE.py          # DualBranchEncoder, Decoder, and top-level APICE network
│   │   ├── ATM.py            # SingleAtmDecomp: atmospheric-transmission-inspired calibration
│   │   ├── MSGE.py           # IRGuidedMSGE: multi-scale Laplacian guided enhancement
│   │   ├── CBAM.py           # Convolutional Block Attention Module
│   │   └── simple_conv_baseline.py
│   └── loss/
│       ├── loss_vif.py       # Directional gradient, intensity, and dual-source SSIM fusion losses
│       ├── loss_ssim.py      # Differentiable SSIM implementation
│       └── APCL_loss.py      # APCLLoss: directional gradient alignment on t_ir vs. scene gradient
├── data/
│   └── data_preprocess.py    # Paired IR-VIS FusionDataset loader
├── Tests/
│   ├── complexity.py         # Params / MACs / FPS / GPU peak memory benchmark
│   └── profile_apice.py      # Inference latency and thop MACs profiler
├── checkpoints/              # Place downloaded .pth checkpoints here (from GitHub Releases)
├── train.py                  # End-to-end training script (supports --method ablations)
├── test.py                   # Single- or multi-dataset inference script
├── CHECKPOINTS_SHA256.json   # SHA-256 verification manifest & exact benchmark table mapping
└── requirements.txt
```

---

## Requirements

- Python >= 3.8
- PyTorch >= 1.10.0 (`torchvision >= 0.11.0`; tested with `PyTorch 2.4.1+cu118`)
- Optional for complexity profiling: `thop` (`pip install thop`)
- For standardized quantitative evaluation (`MI`, `VIF`, `AG`, `Qabf`, `Nabf`, `SSIM`): MATLAB R2020b+ with Image Processing Toolbox using the unmodified `analysis_Reference.m` benchmark script.

```bash
pip install -r requirements.txt
```

---

## Training

1. Prepare the combined training split (`MSRS` + `LLVIP`) with paired `IR/` and `VIS/` subdirectories, and update `root_MSRS_train_dir` and `root_LLVIP_train_dir` in `train.py`.
2. Run training:

```bash
python train.py
```

Training uses `AdamW` (`lr = 3e-4`, `weight_decay = 1e-4`, `batch_size = 16`, gradient clipping `1.0`) for **15 epochs** under cosine annealing (`T_max = 15`, `eta_min = 1e-6`), with the physics-inspired consistency warm-up activated after epoch 2 and saturating at `0.5` from epoch 6 onward. Consistent with Section 4.1 of the manuscript, the training objective stabilizes by **epoch 10**, and the **epoch-10** checkpoint (`APICE_10.pth`, packaged as `checkpoints/APICE.pth`) is used for evaluation.

Leave-one-out ablation variants (`wo_ATM`, `wo_APCL`, `wo_Lrec`, `wo_MSGE`) can be trained directly in `train.py` by toggling `method`, `model_args`, `use_atm_loss`, and `use_apcl`.

---

## Pre-trained Models & Testing

### Download Pre-trained Checkpoints

Download the inference-only pretrained weights from **[GitHub Releases](../../releases)** and place them under `checkpoints/`:

- **Primary Model (Recommended — reproduces Tables 1, 2 & 3 `Full APICE`)**: `APICE.pth` (`13.6 MB`, SHA-256 prefix `a3ba574f...977d0`)
- **Optional Ablation Checkpoints (reproduces Table 3 `w/o ATM / APCL / L_rec / MSGE`)**: bundled in `APICE_checkpoints.zip` (`59.8 MB` total)

All released `.pth` files store inference-only weights (`{'net': state_dict}`) with optimizer, scheduler, and environment metadata stripped. Full SHA-256 hashes are tracked in `CHECKPOINTS_SHA256.json`.

### Inference (`test.py`)

Prepare test datasets with paired `ir/` and `vi/` subdirectories (matching filenames). Inputs are automatically reflection-padded to multiples of `16`, cropped back to original resolution `(H, W)`, and clamped to `[0, 1]`.

```bash
# Default Full APICE inference (Tables 1 & 2)
python test.py \
  --method APICE \
  --checkpoint checkpoints/APICE.pth \
  --data-root /path/to/Source-Image \
  --dataset M3FD_test \
  --output-dir Results/M3FD/APICE
```

To run all four datasets (`TNO_test`, `MSRS_test`, `M3FD_test`, `LLVIP_test`) at once, omit `--dataset` and `--output-dir` and pass `--data-root /path/to/Source-Image`.

<details>
<summary><b>Optional: Table 3 Ablation Variant Inference Commands</b></summary>

```bash
python test.py --method wo_ATM  --checkpoint checkpoints/wo_ATM.pth  --data-root <DATA_ROOT> --dataset M3FD_test --output-dir Results/M3FD/wo_ATM
python test.py --method wo_APCL --checkpoint checkpoints/wo_APCL.pth --data-root <DATA_ROOT> --dataset M3FD_test --output-dir Results/M3FD/wo_APCL
python test.py --method wo_Lrec --checkpoint checkpoints/wo_Lrec.pth --data-root <DATA_ROOT> --dataset M3FD_test --output-dir Results/M3FD/wo_Lrec
python test.py --method wo_MSGE --checkpoint checkpoints/wo_MSGE.pth --data-root <DATA_ROOT> --dataset M3FD_test --output-dir Results/M3FD/wo_MSGE
```

</details>

---

## Fusion Results

Pre-generated fusion images of **APICE** on all four benchmarks (`TNO: 42`, `MSRS: 361`, `M3FD: 300`, `LLVIP: 3,463`; `4,166` images in total) are provided in **[GitHub Releases](../../releases)** (`APICE_Results_{TNO,MSRS,M3FD,LLVIP}.zip`) for direct quantitative evaluation and visual comparison.

---

## Model Complexity & Architecture Summary

Measured directly from `models/backbone/APICE.py` via `thop` (`python Tests/complexity.py`, consistent with Table 6 in the manuscript where `FLOPs` follows the standard `thop`/`fvcore` MACs counting convention; multiply by `2` for arithmetic multiply-add FLOPs):

| Variant | `model_args` | Parameters | 256×256 MACs | 480×640 (MSRS) MACs | 768×1024 (M3FD) MACs |
|---|---|---:|---:|---:|---:|
| **Full APICE** | `{}` | 3,386,578 (3.387 M) | 10.182 G | 47.730 G | 122.189 G |
| **w/o ATM** | `{'use_ATM': False}` | 3,386,578 total (2,831,310 active; 555,268 ATM bypassed) | 9.273 G | 43.467 G | 111.275 G |
| **w/o MSGE** | `{'use_MSGE': False}` | 2,031,936 (2.032 M) | 7.962 G | 37.322 G | 95.544 G |

### Submodule & Data-Flow Overview (Input `(B, 1, H, W)`)

1. **Dual-Branch Feature Extraction (`DualBranchEncoder`)**: Four resolution stages `i ∈ {0, 1, 2, 3}` with channel widths `C ∈ {16, 32, 64, 128}` and spatial scales `{H×W, H/2×W/2, H/4×W/4, H/8×W/8}`. Levels `2` and `3` include CBAM attention, ATM calibration, and MSGE refinement.
2. **ATM (`SingleAtmDecomp`, levels `2, 3`)**: Predicts a spatial transmission-like map `t_ir = clamp(sigma(t_ir_net(F_ir_raw)), min=0.2) + eps` and channel-wise bias `L_ir = l_scale * tanh(l_ir_net(F_ir_raw))`, then outputs `F_ir_clean = clamp((F_ir_raw - L_ir) / t_ir, -5.0, 5.0)`. Both `t_ir` and `L_ir` are learned feature-space latent variables inspired by atmospheric attenuation rather than physical transmittance measurements.
3. **MSGE (`IRGuidedMSGE`, levels `2, 3`)**: Instantiated in `DualBranchEncoder` with `lp_k = 7`, `edge_sharpness = 2.0`, `noise_strength = 0.7`, and `inject_strength = 0.8` (matching Section 4.1), decomposing `F_ir` and `F_vis` into a 3-level Laplacian pyramid + low-frequency residual for edge-masked cross-modal detail injection and bounded low-frequency modulation.
4. **Decoder & Output**: Multi-scale `FuseBlock` outputs pass through three `DecoderBlock`s (`128→64→32→16`) and a `1×1` `final_conv` (`16→1`) clamped to `[0, 1]`.

---

## Evaluation Protocol & Verified Quantitative Results

All quantitative results in Tables 1–3 are computed as **unweighted all-image arithmetic means** over every test pair (`TNO: 42`, `MSRS: 361`, `M3FD: 300`, `LLVIP: 3,463`) using the identical, **unmodified** upstream native MATLAB `analysis_Reference.m` script:
- `SSIM` follows the standard dual-source sum convention: `SSIM(fused, IR) + SSIM(fused, VIS) ∈ [0, 2]`.
- `Nabf` follows the unmodified upstream `analysis_Reference.m` wrapper call (`analysis_nabf(IR, VIS, fused)` at line 69) identically across all 12 compared methods and all ablation variants.

| Dataset (Pairs) | Variant / Checkpoint | SHA-256 (prefix) | MI ↑ | VIF ↑ | AG ↑ | Qabf ↑ | Nabf ↓ | SSIM ↑ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **TNO** (`42`) | **Full APICE** (`APICE.pth`) | `a3ba574f...977d0` | **4.9506** | **0.9306** | 3.9802 | **0.6179** | 0.0210 | **1.0099** |
| **MSRS** (`361`) | **Full APICE** (`APICE.pth`) | `a3ba574f...977d0` | **5.6130** | **1.1257** | 3.6429 | **0.7280** | 0.0079 | **1.0035** |
| **M3FD** (`300`) | **Full APICE** (`APICE.pth`) | `a3ba574f...977d0` | **5.5623** | 0.9442 | 4.5422 | **0.6832** | 0.0122 | 0.9937 |
| **LLVIP** (`3,463`) | **Full APICE** (`APICE.pth`) | `a3ba574f...977d0` | **5.1755** | 1.0732 | 4.5003 | **0.7237** | 0.0060 | **0.9341** |
| **M3FD** (`300`) | `w/o ATM` (`wo_ATM.pth`) | `ed6922aa...4e348` | 4.0511 | 0.7796 | 4.7846 | 0.6144 | 0.0208 | 0.9446 |
| **M3FD** (`300`) | `w/o APCL` (`wo_APCL.pth`) | `c0775ef7...eff90` | 4.1319 | 0.7944 | 4.8063 | 0.6167 | 0.0200 | 0.9503 |
| **M3FD** (`300`) | `w/o L_rec` (`wo_Lrec.pth`) | `dbce3676...ee919` | 4.1365 | 0.7942 | 4.7996 | 0.6166 | 0.0201 | 0.9466 |
| **M3FD** (`300`) | `w/o MSGE` (`wo_MSGE.pth`) | `67346d96...9f001` | 4.3014 | 0.8417 | 4.7589 | 0.6420 | 0.0181 | 0.9476 |
| **LLVIP** (`3,463`) | `w/o ATM` (`wo_ATM.pth`) | `ed6922aa...4e348` | 3.8794 | 0.9402 | 4.7577 | 0.6871 | 0.0100 | 0.8882 |
| **LLVIP** (`3,463`) | `w/o APCL` (`wo_APCL.pth`) | `c0775ef7...eff90` | 3.8649 | 0.9461 | 4.7725 | 0.6888 | 0.0098 | 0.8868 |
| **LLVIP** (`3,463`) | `w/o L_rec` (`wo_Lrec.pth`) | `dbce3676...ee919` | 3.8906 | 0.9459 | 4.7730 | 0.6889 | 0.0099 | 0.8893 |
| **LLVIP** (`3,463`) | `w/o MSGE` (`wo_MSGE.pth`) | `67346d96...9f001` | 3.9808 | 0.9646 | 4.7640 | 0.6951 | 0.0100 | 0.8909 |

---

## Citation & Contact

If you find this repository helpful in your research, please consider citing our manuscript:

```bibtex
@article{apice2026,
  title   = {Atmospheric Physics-Inspired Cross-Modal Enhancement for Infrared-Visible Image Fusion},
  journal = {Expert Systems with Applications (Under Review)},
  year    = {2026}
}
```

For questions regarding the code or reproduction package, please open a GitHub issue or contact the corresponding author.
