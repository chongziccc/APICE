# APICE

Official PyTorch implementation of **APICE: Atmospheric Physics-Inspired Cross-Modal Enhancement for Infrared–Visible Image Fusion**.

---

## Network Architecture

![APICE Framework](assets/APICE_framework.png)

---

## Requirements

- Python >= 3.8
- PyTorch >= 1.10.0 (`torchvision >= 0.11.0`, tested with `PyTorch 2.4.1+cu118`)
- MATLAB R2020b+ (for quantitative evaluation via unmodified `analysis_Reference.m`)

```bash
pip install -r requirements.txt
```

---

## Training

Update `root_MSRS_train_dir` and `root_LLVIP_train_dir` in `train.py`, then run:

```bash
python train.py
```

Models are trained for 15 epochs with `AdamW` (`lr = 3e-4`, cosine annealing `T_max = 15`), and the stabilized **epoch-10** checkpoint (`checkpoints/APICE.pth`) is used for evaluation. Leave-one-out ablations (`wo_ATM`, `wo_APCL`, `wo_Lrec`, `wo_MSGE`) can be selected directly via the configuration flags at the top of `train.py`.

---

## Pre-trained Models & Testing

Download the inference-only weights from **[GitHub Releases (v1.0)](https://github.com/chongziccc/APICE/releases/tag/v1.0)** and place them in `checkpoints/`:

- **Primary Model (`APICE.pth`)**: reproduces Tables 1, 2, and 3 (`Full APICE`).
- **Ablation Bundle (`APICE_checkpoints.zip`)**: includes `wo_ATM.pth`, `wo_APCL.pth`, `wo_Lrec.pth`, and `wo_MSGE.pth` for reproducing Table 3.
- Full SHA-256 verification hashes and table mappings are recorded in [`CHECKPOINTS_SHA256.json`](CHECKPOINTS_SHA256.json).

Run inference with `test.py` (datasets organized as `<dataset>/ir/` and `<dataset>/vi/`):

```bash
python test.py \
  --method APICE \
  --checkpoint checkpoints/APICE.pth \
  --data-root /path/to/Source-Image \
  --dataset M3FD_test \
  --output-dir Results/M3FD/APICE
```

Omit `--dataset` and `--output-dir` to run all four benchmarks (`TNO_test`, `MSRS_test`, `M3FD_test`, `LLVIP_test`). Pass `--method wo_ATM | wo_APCL | wo_Lrec | wo_MSGE` to evaluate ablation checkpoints, and run `python Tests/complexity.py` to profile parameters (`3.387 M`) and `thop` MACs (`47.73 G` at `480×640`, `122.19 G` at `768×1024`).

---

## Fusion Results

Pre-generated fusion results for **TNO (42)**, **MSRS (361)**, **M3FD (300)**, and **LLVIP (3,463)** are available in **[GitHub Releases (v1.0)](https://github.com/chongziccc/APICE/releases/tag/v1.0)**.

All quantitative metrics are evaluated as unweighted full-set means using the unmodified native MATLAB `analysis_Reference.m` script (`SSIM = SSIM(F, IR) + SSIM(F, VIS)`). Verified per-checkpoint scores and SHA-256 hashes are listed in [`CHECKPOINTS_SHA256.json`](CHECKPOINTS_SHA256.json).

---

## Contact

If you have any questions, please open an issue on GitHub. Citation details will be updated upon publication.
