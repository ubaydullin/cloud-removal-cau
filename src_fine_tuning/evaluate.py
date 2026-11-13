import numpy as np
import os
import torch
from skimage.metrics import structural_similarity as ssim_metric
from skimage.metrics import peak_signal_noise_ratio as psnr_metric

from setup import device
from model import model
from split_data import test_loader


CHECKPOINT_PATH = "output/finetuned_uzbekistan_gan.pth"
if not os.path.exists(CHECKPOINT_PATH):
    CHECKPOINT_PATH = "output/finetuned_uzbekistan_v2_fixed.pth"

def main():
    print(f"Baholash (Evaluate) uchun model yuklandi: {CHECKPOINT_PATH}")
    model.load_state_dict(
        torch.load(CHECKPOINT_PATH, map_location=device)
    )


    model.eval()

    ssim_scores, psnr_scores = [], []
    
    # Bulut foizlari bo'yicha guruhlar (bins):
    bins = {
        "Yengil (0% - 25%)": {"ssim": [], "psnr": []},
        "O'rtacha (25% - 50%)": {"ssim": [], "psnr": []},
        "Qalin (50% - 75%)": {"ssim": [], "psnr": []},
        "Juda qalin (75% - 100%)": {"ssim": [], "psnr": []},
    }

    with torch.no_grad():
        for c, cl, cm in test_loader:
            c = c.to(device)

            pred = model(c).cpu().numpy()
            cl_np = cl.numpy()
            cm_np = cm.numpy()

            for p, g, m in zip(pred, cl_np, cm_np):
                p_img = p.transpose(1, 2, 0)
                g_img = g.transpose(1, 2, 0)

                s = ssim_metric(
                    g_img,
                    p_img,
                    data_range=1.0,
                    channel_axis=2
                )

                ps = psnr_metric(
                    g_img,
                    p_img,
                    data_range=1.0
                )

                ssim_scores.append(s)
                psnr_scores.append(ps)

                # Patchdagi o'rtacha bulut foizi (0 dan 1 gacha)
                cloud_fraction = np.mean(m)

                if cloud_fraction < 0.25:
                    bins["Yengil (0% - 25%)"]["ssim"].append(s)
                    bins["Yengil (0% - 25%)"]["psnr"].append(ps)
                elif cloud_fraction < 0.50:
                    bins["O'rtacha (25% - 50%)"]["ssim"].append(s)
                    bins["O'rtacha (25% - 50%)"]["psnr"].append(ps)
                elif cloud_fraction < 0.75:
                    bins["Qalin (50% - 75%)"]["ssim"].append(s)
                    bins["Qalin (50% - 75%)"]["psnr"].append(ps)
                else:
                    bins["Juda qalin (75% - 100%)"]["ssim"].append(s)
                    bins["Juda qalin (75% - 100%)"]["psnr"].append(ps)

    print("\n" + "="*50)
    print("           UMUMIY TEST NATIJALARI")
    print("="*50)
    print(f"Jami SSIM : {np.mean(ssim_scores):.4f}")
    print(f"Jami PSNR : {np.mean(psnr_scores):.2f} dB")
    print("="*50)
    print("   BULUT FOIZLARI BO'YICHA TAHLIL:")
    print("="*50)
    for category, scores in bins.items():
        count = len(scores["ssim"])
        if count > 0:
            avg_s = np.mean(scores["ssim"])
            avg_p = np.mean(scores["psnr"])
            print(f"{category:<24} [{count:>4} patch] -> SSIM: {avg_s:.4f} | PSNR: {avg_p:.2f} dB")
        else:
            print(f"{category:<24} [   0 patch] -> Ma'lumot yo'q")
    print("="*50 + "\n")


if __name__ == "__main__":
    main()