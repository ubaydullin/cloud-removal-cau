"""
visualize.py - Natijalarni Vizual Tasvirlash (Publication-Ready Figures)

Chiqariladigan tasvirlar:
1. Sentinel-1 SAR (Radar)
2. Sentinel-2 Bulutli (Cloudy RGB)
3. Fizik Bulut Niqobi (Cloud Mask)
4. Ground Truth Haqiqiy Toza (Clear RGB)
5. Model Tiklagan Natija (Restored RGB)
6. Xatolik Xaritasi (Absolute Error Map)

Ishga tushirish:
  python visualize.py
  python visualize.py --num_samples 4 --output "output/visualizations/pretrain_visual.png"
"""

import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

from setup import device, BEST_MODEL_PATH, PATCH_SAVE_DIR, VIS_SAVE_DIR
from model import build_model, load_pretrained_weights
from split_data import get_dataloaders


def to_rgb(tensor_or_arr, r_idx=3, g_idx=2, b_idx=1):
    """13-bandli S2 tensoridan RGB tasvir yasash va [0, 1] ga normallash."""
    if isinstance(tensor_or_arr, torch.Tensor):
        arr = tensor_or_arr.detach().cpu().numpy()
    else:
        arr = tensor_or_arr

    # r_idx=3 (B4-Red), g_idx=2 (B3-Green), b_idx=1 (B2-Blue)
    rgb = np.stack([arr[r_idx], arr[g_idx], arr[b_idx]], axis=-1).astype(np.float32)
    rgb = np.clip(rgb * 2.5, 0.0, 1.0)  # Tabiiy vizual kontrast uchun yengil stretch
    return rgb


def sar_to_display(tensor_or_arr):
    """SAR (VV, VH) 2-kanalli tasvirni vizualizatsiya qilish."""
    if isinstance(tensor_or_arr, torch.Tensor):
        arr = tensor_or_arr.detach().cpu().numpy()
    else:
        arr = tensor_or_arr
    vv = arr[0]
    vh = arr[1] if arr.shape[0] > 1 else arr[0]
    ratio = np.clip(vv / (vh + 1e-6), 0.0, 1.0)
    rgb_sar = np.stack([vv, vh, ratio], axis=-1).astype(np.float32)
    return np.clip(rgb_sar, 0.0, 1.0)


def main():
    parser = argparse.ArgumentParser(description="Visualize Pretrained Cloud Removal Results")
    parser.add_argument("--model_path", type=str, default=BEST_MODEL_PATH, help="Vazn fayli yo'li")
    parser.add_argument("--patch_dir", type=str, default=PATCH_SAVE_DIR, help="Patchlar papkasi")
    parser.add_argument("--num_samples", type=int, default=3, help="Namoyish qilinadigan namunalar soni")
    parser.add_argument("--save_path", type=str, default=os.path.join(VIS_SAVE_DIR, "pretrain_restoration_samples.png"))
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    # Modelni yuklash
    model = build_model(target_device=device)
    model = load_pretrained_weights(model, args.model_path, target_device=device)
    model.eval()

    # Val loaderdan bitta batch olish
    _, val_loader = get_dataloaders(patch_dir=args.patch_dir, batch_size=args.num_samples)
    cloudy_b, clear_b, mask_b = next(iter(val_loader))

    with torch.no_grad():
        pred_b = model(cloudy_b.to(device)).cpu()

    n = min(args.num_samples, cloudy_b.size(0))
    fig, axes = plt.subplots(n, 6, figsize=(18, 3.2 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "1. Sentinel-1 SAR (Radar)",
        "2. Input Cloudy S2",
        "3. Cloud Mask",
        "4. Ground Truth Clear",
        "5. Pretrained Restored",
        "6. Error Difference Map"
    ]

    for i in range(n):
        # 1. SAR (VV, VH - birinchi 2 ta kanal)
        sar_img = sar_to_display(cloudy_b[i, :2])
        # 2. Cloudy S2 (2-kanaldan keyingi 13 ta kanal)
        cloudy_img = to_rgb(cloudy_b[i, 2:])
        # 3. Mask
        mask_img = mask_b[i, 0].numpy().astype(np.float32)
        # 4. Ground Truth
        clear_img = to_rgb(clear_b[i])
        # 5. Model Restored
        pred_img = to_rgb(pred_b[i])
        # 6. Error map (RGB bo'yicha mutlaq farq)
        error_map = np.mean(np.abs(pred_img - clear_img), axis=-1)

        axes[i, 0].imshow(sar_img)
        axes[i, 1].imshow(cloudy_img)
        axes[i, 2].imshow(mask_img, cmap='gray')
        axes[i, 3].imshow(clear_img)
        axes[i, 4].imshow(pred_img)
        im_err = axes[i, 5].imshow(error_map, cmap='magma', vmin=0, vmax=0.3)

        for j in range(6):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(col_titles[j], fontsize=11, fontweight='bold', pad=8)

    plt.tight_layout()
    plt.savefig(args.save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"[✓] Yuqori aniqlikdagi vizual taqqoslash saqlandi: {args.save_path}")


if __name__ == "__main__":
    main()
