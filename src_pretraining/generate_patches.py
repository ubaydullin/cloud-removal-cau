import os
import sys
import json
import time
import argparse
import rasterio
import numpy as np
from glob import glob as glob_search

from setup import (
    PATCH_SAVE_DIR,
    BATCH_SIZE_PATCH,
    SAVE_DTYPE,
    PATCH_SIZE,
)


def get_fast_b10(tif_path: str) -> float:
    """Read Band 10 (Cirrus) reflectance value."""
    try:
        with rasterio.open(tif_path) as src:
            band_idx = 11 if src.count >= 11 else 1
            b10 = src.read(band_idx).astype(np.float32)
            if b10.max() > 10.0:
                b10 = np.clip(b10, 0.0, 10000.0) / 10000.0
            return float(b10.mean())
    except Exception:
        return 999.0


def load_tif(tif_path: str) -> np.ndarray:
    """Read GeoTIFF raster as float32 numpy array."""
    with rasterio.open(tif_path) as src:
        return src.read().astype(np.float32)


def normalize_s2(patch: np.ndarray) -> np.ndarray:
    """Normalize Sentinel-2 reflectance to [0.0, 1.0]."""
    if patch.max() > 10.0:
        patch = np.clip(patch, 0.0, 10000.0) / 10000.0
    return np.clip(patch, 0.0, 1.0)


def normalize_s1(patch: np.ndarray) -> np.ndarray:
    """Normalize Sentinel-1 SAR (VV, VH) channels to [0.0, 1.0]."""
    if patch.shape[0] > 2:
        patch = patch[:2]
    elif patch.shape[0] == 1:
        patch = np.repeat(patch, 2, axis=0)

    if patch.min() < -1.0:
        patch = np.clip(patch, -35.0, 5.0)
        patch = (patch + 35.0) / 40.0
    elif patch.max() > 10.0:
        patch = np.clip(patch / 1000.0, 0.0, 1.0)
    return np.clip(patch, 0.0, 1.0)


def is_valid_pair(s2_cloudy: np.ndarray, s2_clear: np.ndarray, s1_radar: np.ndarray) -> bool:
    """Validate data integrity: non-empty, finite, and valid dimensions."""
    for arr in [s2_cloudy, s2_clear, s1_radar]:
        if np.isnan(arr).any() or np.isinf(arr).any():
            return False

    for s2 in [s2_cloudy, s2_clear]:
        if s2.shape[0] < 4:
            return False
        rgb = s2[[3, 2, 1]]
        if rgb.mean() < 0.03:
            return False
        if (s2 == 0.0).mean() > 0.10:
            return False

    if (s1_radar == 0.0).mean() > 0.10:
        return False
    if s1_radar.std() < 0.01:
        return False

    if s2_cloudy.shape[1] != PATCH_SIZE or s2_cloudy.shape[2] != PATCH_SIZE:
        return False
    if s2_clear.shape[1] != PATCH_SIZE or s2_clear.shape[2] != PATCH_SIZE:
        return False
    if s1_radar.shape[1] != PATCH_SIZE or s1_radar.shape[2] != PATCH_SIZE:
        return False

    return True


def compute_accurate_cloud_mask(s2_cloudy: np.ndarray, s2_clear: np.ndarray) -> np.ndarray:
    """Derive binary cloud mask using Cirrus B10 and optical reflectance delta."""
    b10_cloudy = s2_cloudy[10]
    cirrus_mask = b10_cloudy > 0.012

    rgb_cloudy = s2_cloudy[[3, 2, 1]].mean(axis=0)
    rgb_clear = s2_clear[[3, 2, 1]].mean(axis=0)

    thick_cloud = (rgb_cloudy > 0.18) & ((rgb_cloudy - rgb_clear) > 0.07)
    cloud_mask = (cirrus_mask | thick_cloud).astype(np.float32)[np.newaxis, ...]
    return cloud_mask


def main():
    parser = argparse.ArgumentParser(description="SEN12MS-CR-TS Patch Extractor")
    parser.add_argument("--west_dir", type=str, default="data/asiaWest",
                        help="Path to asiaWest dataset directory")
    parser.add_argument("--east_dir", type=str, default="data/asiaEast",
                        help="Path to asiaEast dataset directory")
    parser.add_argument("--east_s1", type=str, default="data/asiaEast_s1",
                        help="Path to separate asiaEast S1 directory")
    parser.add_argument("--east_s2", type=str, default="data/asiaEast_s2",
                        help="Path to separate asiaEast S2 directory")
    parser.add_argument("--output_dir", type=str, default=PATCH_SAVE_DIR,
                        help="Output directory for generated batch files")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE_PATCH,
                        help="Number of patches per .npy batch")
    parser.add_argument("--max_batches", type=int, default=None,
                        help="Maximum batches to process")
    parser.add_argument("--clean", action="store_true",
                        help="Clean existing batches and restart")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    manifest_path = os.path.join(args.output_dir, "manifest.json")

    if args.clean:
        print("[!] Resetting output directory: removing existing batches...")
        for old_f in glob_search(os.path.join(args.output_dir, "*.npy")):
            os.remove(old_f)
        if os.path.exists(manifest_path):
            os.remove(manifest_path)
        manifest = {}
        batch_counter = 0
    else:
        if os.path.exists(manifest_path):
            with open(manifest_path, "r") as f:
                manifest = json.load(f)
            batch_counter = len(manifest)
            print(f"[*] Resuming from existing batches: {batch_counter}")
        else:
            manifest = {}
            batch_counter = 0

    print(f"\n{'='*75}")
    print(f"[*] Patch Extraction Initialized:")
    print(f" - Output dir:   {args.output_dir}")
    print(f" - Batch size:   {args.batch_size} patches")
    print(f" - Starting at:  batch {batch_counter:04d}")
    print(f"{'='*75}\n")

    total_patches = batch_counter * args.batch_size
    processed_scenes = set(manifest.values())
    np_dtype = np.float16 if SAVE_DTYPE == "float16" else np.float32

    def process_scene_dir(s2_scene_dir, s1_scene_dir, scene_id):
        nonlocal batch_counter, total_patches

        if scene_id in processed_scenes:
            return
        if args.max_batches and batch_counter >= args.max_batches:
            return

        time_folders = sorted([f for f in os.listdir(s2_scene_dir) if os.path.isdir(os.path.join(s2_scene_dir, f))])
        if len(time_folders) < 2:
            processed_scenes.add(scene_id)
            return

        time_s2_map = {tf: {} for tf in time_folders}
        time_s1_map = {tf: {} for tf in time_folders}

        for tf in time_folders:
            for p in glob_search(os.path.join(s2_scene_dir, tf, "*.tif")):
                if "patch_" in p:
                    pid = "patch_" + os.path.basename(p).split("patch_")[-1]
                    time_s2_map[tf][pid] = p

            s1_tf_dir = os.path.join(s1_scene_dir, tf)
            if os.path.exists(s1_tf_dir):
                for p in glob_search(os.path.join(s1_tf_dir, "*.tif")):
                    if "patch_" in p:
                        pid = "patch_" + os.path.basename(p).split("patch_")[-1]
                        time_s1_map[tf][pid] = p

        common_pids = set(time_s2_map[time_folders[0]].keys())
        for tf in time_folders[1:]:
            common_pids = common_pids.intersection(time_s2_map[tf].keys())

        if not common_pids:
            processed_scenes.add(scene_id)
            return

        scene_c = []
        scene_cl = []
        scene_cm = []

        def save_current_batch():
            nonlocal batch_counter, total_patches
            if not scene_c:
                return
            b_num_str = f"{batch_counter:04d}"
            cf = os.path.join(args.output_dir, f"cloudy_batch_{b_num_str}.npy")
            clf = os.path.join(args.output_dir, f"cloudless_batch_{b_num_str}.npy")
            cmf = os.path.join(args.output_dir, f"cloudmask_batch_{b_num_str}.npy")

            np.save(cf, np.stack(scene_c, axis=0))
            np.save(clf, np.stack(scene_cl, axis=0))
            np.save(cmf, np.stack(scene_cm, axis=0))

            manifest[b_num_str] = scene_id
            with open(manifest_path, "w") as mf:
                json.dump(manifest, mf, indent=2)

            count_saved = len(scene_c)
            total_patches += count_saved
            print(f"[✓] Saved: batch_{b_num_str} ({count_saved} patches) | Scene: {scene_id} | Total: {total_patches}")
            scene_c.clear()
            scene_cl.clear()
            scene_cm.clear()
            batch_counter += 1

        for pid in sorted(list(common_pids)):
            if args.max_batches and batch_counter >= args.max_batches:
                break

            b10_records = []
            for tf in time_folders:
                s2_f = time_s2_map[tf].get(pid)
                s1_f = time_s1_map[tf].get(pid)
                if s2_f and s1_f and os.path.exists(s2_f) and os.path.exists(s1_f):
                    b10_val = get_fast_b10(s2_f)
                    b10_records.append({'tf': tf, 'b10': b10_val, 's2_file': s2_f, 's1_file': s1_f})

            if len(b10_records) < 2:
                continue

            b10_records = sorted(b10_records, key=lambda x: x['b10'])
            clean_rec = b10_records[0]

            cloudy_recs = [r for r in b10_records[1:] if r['b10'] - clean_rec['b10'] > 0.005]
            if not cloudy_recs:
                continue

            s2_clear = normalize_s2(load_tif(clean_rec['s2_file']))

            for c_rec in cloudy_recs:
                s2_cloudy = normalize_s2(load_tif(c_rec['s2_file']))
                s1_radar = normalize_s1(load_tif(c_rec['s1_file']))

                if not is_valid_pair(s2_cloudy, s2_clear, s1_radar):
                    continue

                cloud_mask = compute_accurate_cloud_mask(s2_cloudy, s2_clear)
                cloud_frac = cloud_mask.mean()

                if cloud_frac < 0.05 or cloud_frac > 0.85:
                    continue

                input_15ch = np.concatenate([s1_radar, s2_cloudy], axis=0)
                scene_c.append(input_15ch.astype(np_dtype))
                scene_cl.append(s2_clear.astype(np_dtype))
                scene_cm.append(cloud_mask.astype(np_dtype))

                if len(scene_c) >= args.batch_size:
                    save_current_batch()
                    if args.max_batches and batch_counter >= args.max_batches:
                        break

        if scene_c and not (args.max_batches and batch_counter >= args.max_batches):
            save_current_batch()

        processed_scenes.add(scene_id)

    if os.path.exists(args.west_dir):
        print(f"[*] Scanning asiaWest: {args.west_dir}")
        for roi in sorted(os.listdir(args.west_dir)):
            if args.max_batches and batch_counter >= args.max_batches:
                break
            roi_p = os.path.join(args.west_dir, roi)
            if not os.path.isdir(roi_p):
                continue
            for sc in sorted(os.listdir(roi_p)):
                if args.max_batches and batch_counter >= args.max_batches:
                    break
                s2_p = os.path.join(roi_p, sc, 'S2')
                s1_p = os.path.join(roi_p, sc, 'S1')
                if os.path.exists(s2_p) and os.path.exists(s1_p):
                    process_scene_dir(s2_p, s1_p, f"west_{roi}_{sc}")

    east_s2_root = args.east_s2 if os.path.exists(args.east_s2) else args.east_dir
    east_s1_root = args.east_s1 if os.path.exists(args.east_s1) else args.east_dir

    if os.path.exists(east_s2_root) and os.path.exists(east_s1_root):
        print(f"[*] Scanning asiaEast: S2={east_s2_root} | S1={east_s1_root}")
        for roi in sorted(os.listdir(east_s2_root)):
            if args.max_batches and batch_counter >= args.max_batches:
                break
            roi_s2_p = os.path.join(east_s2_root, roi)
            roi_s1_p = os.path.join(east_s1_root, roi)
            if not (os.path.isdir(roi_s2_p) and os.path.exists(roi_s1_p)):
                continue
            for sc in sorted(os.listdir(roi_s2_p)):
                if args.max_batches and batch_counter >= args.max_batches:
                    break
                s2_p = os.path.join(roi_s2_p, sc, 'S2') if os.path.exists(os.path.join(roi_s2_p, sc, 'S2')) else os.path.join(roi_s2_p, sc)
                s1_p = os.path.join(roi_s1_p, sc, 'S1') if os.path.exists(os.path.join(roi_s1_p, sc, 'S1')) else os.path.join(roi_s1_p, sc)
                if os.path.exists(s2_p) and os.path.exists(s1_p):
                    process_scene_dir(s2_p, s1_p, f"east_{roi}_{sc}")

    print(f"\n{'='*75}")
    print(f"[✓] Extraction completed.")
    print(f" - Total batches: {batch_counter}")
    print(f" - Total patches: {total_patches}")
    print(f" - Manifest:      {manifest_path}")
    print(f"{'='*75}\n")


if __name__ == "__main__":
    main()
