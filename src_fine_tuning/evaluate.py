import numpy as np
import os
import torch
from skimage.metrics import structural_similarity as ssim_metric
from skimage.metrics import peak_signal_noise_ratio as psnr_metric

from setup import device
from model import model
from split_data import test_loader


CHECKPOINT_PATH = os.environ.get("CHECKPOINT_PATH", "output/finetuned_uzbekistan_gan.pth")
if not os.path.exists(CHECKPOINT_PATH):
    CHECKPOINT_PATH = "output/finetuned_uzbekistan_v2_fixed.pth"


def main():
    print(f"Loading checkpoint for evaluation: {CHECKPOINT_PATH}")
    model.load_state_dict(
        torch.load(CHECKPOINT_PATH, map_location=device)
    )
    model.eval()

    ssim_scores, psnr_scores = [], []
    ndvi_mae_scores, sam_scores = [], []

    bins = {
        "Thin (0% - 25%)": {"ssim": [], "psnr": []},
        "Moderate (25% - 50%)": {"ssim": [], "psnr": []},
        "Thick (50% - 75%)": {"ssim": [], "psnr": []},
        "Very Thick (75% - 100%)": {"ssim": [], "psnr": []},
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

                # Agronomic metrics: NDVI MAE (B8=idx7, B4=idx3) and
                # Spectral Angle Mapper in degrees.
                p_ndvi = (p[7] - p[3]) / np.clip(p[7] + p[3], 1e-4, None)
                g_ndvi = (g[7] - g[3]) / np.clip(g[7] + g[3], 1e-4, None)
                ndvi_mae_scores.append(float(np.mean(np.abs(p_ndvi - g_ndvi))))

                dot = np.sum(p * g, axis=0)
                norms = np.linalg.norm(p, axis=0) * np.linalg.norm(g, axis=0)
                cos = np.clip(dot / np.clip(norms, 1e-8, None), -1.0, 1.0)
                sam_scores.append(float(np.degrees(np.arccos(cos).mean())))

                ssim_scores.append(s)
                psnr_scores.append(ps)

                cloud_fraction = np.mean(m)

                metrics = {"ssim": s, "psnr": ps, "ndvi_mae": ndvi_mae_scores[-1], "sam": sam_scores[-1]}

                if cloud_fraction < 0.25:
                    bin_name = "Thin (0% - 25%)"
                elif cloud_fraction < 0.50:
                    bin_name = "Moderate (25% - 50%)"
                elif cloud_fraction < 0.75:
                    bin_name = "Thick (50% - 75%)"
                else:
                    bin_name = "Very Thick (75% - 100%)"
                for key in metrics:
                    bins[bin_name].setdefault(key, []).append(metrics[key])

    print("\n" + "="*50)
    print("           OVERALL EVALUATION RESULTS")
    print("="*50)
    print(f"Overall SSIM     : {np.mean(ssim_scores):.4f}")
    print(f"Overall PSNR     : {np.mean(psnr_scores):.2f} dB")
    print(f"Overall NDVI MAE : {np.mean(ndvi_mae_scores):.4f}")
    print(f"Overall SAM      : {np.mean(sam_scores):.2f} deg")
    print("="*50)
    print("   CLOUD FRACTION STRATIFICATION:")
    print("="*50)
    for category, scores in bins.items():
        count = len(scores["ssim"])
        if count > 0:
            avg_s = np.mean(scores["ssim"])
            avg_p = np.mean(scores["psnr"])
            extra = ""
            if scores.get("ndvi_mae"):
                extra += f" | NDVI MAE: {np.mean(scores['ndvi_mae']):.4f}"
            if scores.get("sam"):
                extra += f" | SAM: {np.mean(scores['sam']):.2f} deg"
            print(f"{category:<24} [{count:>4} patches] -> SSIM: {avg_s:.4f} | PSNR: {avg_p:.2f} dB{extra}")
        else:
            print(f"{category:<24} [   0 patches] -> No data")
    print("="*50 + "\n")


if __name__ == "__main__":
    main()