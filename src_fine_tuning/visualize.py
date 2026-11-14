import numpy as np
import torch
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim

from setup import device
from model import model
from split_data import test_dataset
import os

CHECKPOINT_PATH = "output/finetuned_uzbekistan_gan.pth"
if not os.path.exists(CHECKPOINT_PATH):
    CHECKPOINT_PATH = "output/finetuned_uzbekistan_v2_fixed.pth"
if os.path.exists(CHECKPOINT_PATH):
    print(f"Loading checkpoint for visualization: {CHECKPOINT_PATH}")
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))



def visualize_results(model, dataset, n=4, indices=None, save_path=None):
    model.eval()
    device = next(model.parameters()).device
    if indices is None:
        indices = np.random.choice(len(dataset), n, replace=False)
    else:
        n = len(indices)
    def to_rgb(arr, ref_min=None, ref_max=None):
        if isinstance(arr, torch.Tensor):
            arr = arr.numpy()
        r, g, b = arr[3], arr[2], arr[1]
        rgb = np.stack([r, g, b], axis=-1).astype(np.float32)
        mn = rgb.min() if ref_min is None else ref_min
        mx = rgb.max() if ref_max is None else ref_max
        rgb = (rgb - mn) / (mx - mn + 1e-8)
        return np.clip(np.power(np.clip(rgb, 0, 1), 0.5), 0, 1)


    def to_sar(arr):
        if isinstance(arr, torch.Tensor):
            arr = arr.numpy()
        vv = arr[0]
        mn, mx = np.percentile(vv, 2), np.percentile(vv, 98)
        return np.clip((vv - mn) / (mx - mn + 1e-8), 0, 1)
    fig, axes = plt.subplots(n, 4, figsize=(20, n * 4.5), squeeze=False)
    fig.patch.set_facecolor('white')
    scores = []
   
    with torch.no_grad():
        for i, idx in enumerate(indices):
           
            c, cl, cm = dataset[idx]
           
            pred = model(c.unsqueeze(0).to(device)).squeeze(0).cpu()

            gt_arr = cl.numpy()[[3, 2, 1]].transpose(1, 2, 0).astype(np.float32)
            ref_min, ref_max = gt_arr.min(), gt_arr.max()

            p_np = pred.numpy()[[3, 2, 1]].transpose(1, 2, 0).astype(np.float32)

            # Compute SSIM metric
            score = ssim(gt_arr, p_np, data_range=1.0, channel_axis=2)
            scores.append(score)

            c_s2 = c[2:]
            imgs = [
                to_sar(c),
                to_rgb(c_s2, ref_min, ref_max),
                to_rgb(pred, ref_min, ref_max),
                to_rgb(cl,   ref_min, ref_max),
            ]


            titles = [
                'SAR (Sentinel-1 VV)',
                'Input (Cloudy S2)',
                f'Predicted\nSSIM = {score:.3f}',
                'Ground Truth (Cloudless)',
            ]
            for j, (img, title) in enumerate(zip(imgs, titles)):
                ax = axes[i][j]
                if j == 0:
                    ax.imshow(img, cmap='gray', interpolation='bilinear')
                else:
                    ax.imshow(img, interpolation='bilinear')
                ax.set_title(title, fontsize=11, fontweight='bold', pad=8)
                ax.axis('off')
    mean_score = np.mean(scores)
    plt.suptitle(
        f'Cloud Removal — U-Net Attention + SAR (Sentinel-1+2, 15\u219213 bands)\n',
        fontsize=13, fontweight='bold', y=1.02
    )
    plt.tight_layout(pad=1.5)
    plt.show()
    return scores


if __name__ == "__main__":
    scores = visualize_results(model, test_dataset, n=4)