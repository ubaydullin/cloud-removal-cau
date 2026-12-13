# Evaluation Results — Regional Model v4 vs Baseline v3

Shared protocol: `src_fine_tuning/evaluate.py`, identical held-out test corpus
(144 patches of 256×256, per-tile split — no leakage), identical normalization.

| Metric | v4 regional (ours) | v3 baseline | Improvement |
|---|---|---|---|
| SSIM ↑ | **0.8341** | 0.4679 | ×1.8 |
| PSNR ↑ (dB) | **29.34** | 10.46 | +18.9 dB |
| NDVI MAE ↓ | **0.0849** | 0.3048 | ×3.6 |
| SAM ↓ (°) | **5.28** | 29.02 | ×5.5 |

- **v4 regional**: Attention U-Net (34.88M params) fine-tuned on the 15-tile /
  5-country Central Asian corpus (752 patches, stride-128 + 8-fold geometric
  augmentation), warm start from v3.
- **v3 baseline**: same architecture trained only on the Uzbek subset.

Interpretation: the Uzbek-only baseline does not transfer to unseen Central
Asian regions (NDVI MAE 0.30 exceeds the seasonal NDVI amplitude itself).
Regional fine-tuning restores agronomically usable spectra
(NDVI MAE 0.085 < ±0.1 tolerance commonly required for crop-status
classification) with near-photometric spectral fidelity (SAM 5.3°).

Full-res demo renders (same input scene, both models):
`report_assets/v4_compare/` — cloudy input, v3 output, v4 output, ground truth.

Weights are distributed separately (139 MB each, not committed):
- `finetuned_uzbekistan_v3.pth` — Uzbek-subset baseline
- `finetuned_uzbekistan_v4.pth` — regional model (deployed in `backend/weights/`)
