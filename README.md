# APICE

Official PyTorch implementation of **APICE: Atmospheric Physics-Inspired Cross-Modal Enhancement for Infrared–Visible Image Fusion**.

---

## Network Architecture

![APICE Framework](assets/APICE_framework.png)

---

## Requirements

- Python >= 3.8
- PyTorch >= 1.10.0 (`torchvision >= 0.11.0`, tested with `PyTorch 2.4.1+cu118`)
- MATLAB R2020b+ (for quantitative evaluation)

```bash
pip install -r requirements.txt
```

---

## Training

Update dataset paths (`root_MSRS_train_dir`, `root_LLVIP_train_dir`) in `train.py`, then run:

```bash
python train.py
```

---

## Pre-trained Models & Testing

Download pre-trained weights from **[GitHub Releases (v1.0)](https://github.com/chongziccc/APICE/releases/tag/v1.0)** into `checkpoints/` (`APICE.pth` for the main model; optional `APICE_checkpoints.zip` for the ablation variants), then run:

```bash
python test.py --data-root /path/to/Source-Image
```

---

## Fusion Results

Pre-generated fusion results for the **TNO**, **MSRS**, **M3FD**, and **LLVIP** datasets are available in **[GitHub Releases (v1.0)](https://github.com/chongziccc/APICE/releases/tag/v1.0)**.

---

## Contact

If you have any questions, please open an issue on GitHub. Citation details will be updated upon publication.
