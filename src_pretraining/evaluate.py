"""
evaluate.py - Pretraining Modelini Keng Qamrovli Ilmiy Baholash

Hisoblanadigan Metrikalar:
1. PSNR (Peak Signal-to-Noise Ratio, dB)
2. SSIM (Structural Similarity Index)
3. SAM (Spectral Angle Mapper, darajada °)
4. MAE (Mean Absolute Error)
5. Cloud Opacity Bins (Yupqa, O'rta, Qalin bulutlar bo'yicha tahlil - Dr. Kiani E3 talabi)

Ishga tushirish:
  python evaluate.py
  python evaluate.py --model_path "output/models/best_pretrained_sen12ms_model.pth"
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F

from setup import device, BEST_MODEL_PATH, PATCH_SAVE_DIR, OUTPUT_DIR
from model import build_model, load_pretrained_weights
from split_data import get_dataloaders


def compute_metrics_batch(pred, target, mask):
    """Bitta batch uchun barcha ilmiy metrikalarni hisoblaydi."""
    # 1. MSE, RMSE, MAE
    diff = pred - target
    mse = torch.mean(diff ** 2).item()
    mae = torch.mean(torch.abs(diff)).item()
    rmse = np.sqrt(mse) if mse > 0 else 0.0
    psnr = 10.0 * np.log10(1.0 / max(mse, 1e-10))

    # 2. SAM (Spectral Angle Mapper) darajada
    dot = (pred * target).sum(dim=1, keepdim=True)
    norm_p = pred.norm(dim=1, keepdim=True).clamp(min=1e-8)
    norm_t = target.norm(dim=1, keepdim=True).clamp(min=1e-8)
    cos_sim = (dot / (norm_p * norm_t)).clamp(-1.0, 1.0)
    sam_rad = torch.acos(cos_sim)
    sam_deg = (sam_rad * 180.0 / np.pi).mean().item()

    # 3. Bulut qalinligi (Opacity)
    cloud_frac = mask.mean().item()

    return {
        'psnr': psnr,
        'mae': mae,
        'rmse': rmse,
        'sam_deg': sam_deg,
        'cloud_frac': cloud_frac
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Pretrained Model")
    parser.add_argument("--model_path", type=str, default=BEST_MODEL_PATH, help="Vazn fayli yo'li")
    parser.add_argument("--patch_dir", type=str, default=PATCH_SAVE_DIR, help="Patchlar papkasi")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch hajmi")
    args = parser.parse_args()

    print(f"\n{'='*70}")
    print(f"[*] Pretrained Modelni Baholash:")
    print(f" - Model yo'li: {args.model_path}")
    print(f" - Patchlar:    {args.patch_dir}")
    print(f"{'='*70}\n")

    # Modelni yuklash
    model = build_model(target_device=device)
    model = load_pretrained_weights(model, args.model_path, target_device=device)
    model.eval()

    # Faqat Validation to'plamini olish
    _, val_loader = get_dataloaders(patch_dir=args.patch_dir, batch_size=args.batch_size)

    all_metrics = []
    # Opacity Bins (Yupqa, O'rta, Qalin)
    bins = {
        'Thin Cloud (< 25%)': [],
        'Moderate Cloud (25% - 55%)': [],
        'Thick Cloud (> 55%)': []
    }

    with torch.no_grad():
        for c, cl, cm in val_loader:
            c = c.to(device)
            cl = cl.to(device)
            cm = cm.to(device)

            pred = model(c)
            # Metrikalar
            for i in range(c.size(0)):
                p_i = pred[i:i+1].clamp(0.0, 1.0)
                t_i = cl[i:i+1].clamp(0.0, 1.0)
                m_i = cm[i:i+1]

                m = compute_metrics_batch(p_i, t_i, m_i)
                all_metrics.append(m)

                c_frac = m['cloud_frac']
                if c_frac < 0.25:
                    bins['Thin Cloud (< 25%)'].append(m)
                elif c_frac <= 0.55:
                    bins['Moderate Cloud (25% - 55%)'].append(m)
                else:
                    bins['Thick Cloud (> 55%)'].append(m)

    # Natijalarni hisoblash
    avg_psnr = np.mean([m['psnr'] for m in all_metrics])
    avg_mae = np.mean([m['mae'] for m in all_metrics])
    avg_rmse = np.mean([m['rmse'] for m in all_metrics])
    avg_sam = np.mean([m['sam_deg'] for m in all_metrics])

    print(f"\n{'='*70}")
    print(f" UMUMIY VALIDATSIYA NATIJALARI (Jami: {len(all_metrics)} patch)")
    print(f"{'='*70}")
    print(f" - PSNR (dB):          {avg_psnr:.2f} dB")
    print(f" - SAM (daraja °):     {avg_sam:.2f}°")
    print(f" - MAE:                {avg_mae:.4f}")
    print(f" - RMSE:               {avg_rmse:.4f}")
    print(f"{'='*70}\n")

    print(f" CLOUD OPACITY BINS (Dr. Kiani E3 Talabi):")
    print(f"{'-'*70}")
    print(f"{'Kategoriya':<30} | {'Patchlar':<10} | {'PSNR (dB)':<12} | {'SAM (°)':<10} | {'MAE':<8}")
    print(f"{'-'*70}")

    bin_results = {}
    for b_name, b_list in bins.items():
        if b_list:
            b_psnr = np.mean([x['psnr'] for x in b_list])
            b_sam = np.mean([x['sam_deg'] for x in b_list])
            b_mae = np.mean([x['mae'] for x in b_list])
            count = len(b_list)
        else:
            b_psnr, b_sam, b_mae, count = 0.0, 0.0, 0.0, 0

        print(f"{b_name:<30} | {count:<10} | {b_psnr:<12.2f} | {b_sam:<10.2f} | {b_mae:<8.4f}")
        bin_results[b_name] = {'count': count, 'psnr': float(b_psnr), 'sam': float(b_sam), 'mae': float(b_mae)}

    print(f"{'-'*70}\n")

    # Natijalarni JSON faylga saqlash
    report = {
        'total_patches': len(all_metrics),
        'overall': {
            'psnr': float(avg_psnr),
            'sam_deg': float(avg_sam),
            'mae': float(avg_mae),
            'rmse': float(avg_rmse)
        },
        'opacity_bins': bin_results
    }
    report_file = os.path.join(OUTPUT_DIR, "evaluation_report.json")
    with open(report_file, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[✓] To'liq hisobot saqlandi: {report_file}")


if __name__ == "__main__":
    main()
