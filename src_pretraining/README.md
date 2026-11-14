# SEN12MS-CR-TS Multi-Temporal Cloud Removal Pretraining

Pretraining pipeline for **Attention U-Net** on the global **SEN12MS-CR-TS** dataset (`asiaWest` and `asiaEast`).

The architecture matches `src_fine_tuning` layer naming and tensor shapes, enabling direct weight transfer (`best_pretrained_sen12ms_model.pth`) for downstream fine-tuning.

---

## Directory Structure

```text
src_pretraining/
├── setup.py               # Hardware configuration, paths, and hyperparameters
├── model.py               # Attention U-Net (15-channel input -> 13-channel output)
├── generate_patches.py    # Patch extraction, pair matching, and cloud mask computation
├── dataset.py             # Memory-mapped lazy dataset loader with augmentations
├── split_data.py          # Scene-level train/validation split
├── loss.py                # SafePretrainLoss (Charbonnier L1, MS-SSIM, SAM, gradient loss)
├── train.py               # Training loop with AMP and gradient clipping
├── evaluate.py            # Quantitative evaluation (PSNR, SAM, MAE, cloud opacity bins)
└── visualize.py           # Sample visualization script
```

---

## Usage Guide

### 1. Requirements
```bash
pip install torch torchvision rasterio numpy matplotlib pytorch-msssim
```

### 2. Patch Extraction
Extract and pair cloudy and clear scenes with aligned Sentinel-1 radar channels:
```bash
python generate_patches.py --west_dir "data/asiaWest" --east_dir "data/asiaEast" --output_dir "output/pretrain_patches"
```

### 3. Pretraining
Train the model with mixed precision:
```bash
python train.py --epochs 25 --batch_size 16 --lr 5e-5
```
To resume from the latest checkpoint:
```bash
python train.py --resume
```

### 4. Evaluation
Evaluate validation metrics across cloud opacity tiers:
```bash
python evaluate.py --model_path "output/models/best_pretrained_sen12ms_model.pth"
```

### 5. Visualization
Generate comparison plots (SAR, Cloudy, Mask, Ground Truth, Prediction, Error map):
```bash
python visualize.py --num_samples 4 --save_path "output/visualizations/pretrain_samples.png"
```
