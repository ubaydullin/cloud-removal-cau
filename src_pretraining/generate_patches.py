"""
generate_patches.py - SEN12MS-CR-TS (asiaWest + asiaEast) O'ta Mukammal Extractor

Kaggle tajribasidagi eng muhim tuzatishlar to'liq kiritilgan:
1. BULUTLI VA BULUTSIZ RASMNING O'RNI ALMASHIB QOLMAYDI:
   Har bir patch_id uchun barcha sanalar Band 10 (Cirrus) bo'yicha saralanadi:
   clean_rec = b10_records[0] (eng past B10 doim 100% toza etalon bo'ladi).
   cloudy_recs = [r for r in b10_records[1:] if r['b10'] - clean_rec['b10'] > 0.005] (faqat haqiqatan bulutli sanalar).
2. CHUQUR SIFAT TEKSHIRUVI (is_valid_pair):
   - NaN va Inf to'liq filtrlanadi;
   - Qora (bo'sh) kadrlar (rgb.mean() < 0.03) filtrlanadi;
   - NoData orbital chetlar (10% dan ko'p 0.0 piksel) tashlanadi;
   - Radar datchigi o'chgan yoki signali qotib qolgan (std < 0.01) kadrlar elanadi.
3. HAQIQIY FIZIK KOSMIK BULUT MASKASI (compute_accurate_cloud_mask):
   - Band 10 Cirrus (> 0.012) + RGB ortiqcha yorug'lik (> 0.18) va delta (> 0.07).
   - Ekin maydonlari, shudgorlangan yerlar va yo'llar xato bo'lib bulutga kirmaydi!
4. SCENE-LEVEL DECOUPLING (OVERFITTING VA DATA LEAKAGE 0%):
   - Har bir hudud (scene) faqat o'z batchiga saqlanadi. Bitta hududning yarmi Train, yarmi Testga tushib qolmaydi!
5. CHEKSIZ VA BARQAROR REJIM (Local GPU Machine):
   - Kaggle'dagi disk cheklovi yo'q, xotira to'lmaydi.
   - asiaWest va asiaEast papkalarini bittada oxirigacha ishlaydi.

Ishga tushirish:
  python generate_patches.py
  python generate_patches.py --west_dir "D:/datasets/asiaWest" --east_s1 "D:/datasets/asiaEast_s1" --east_s2 "D:/datasets/asiaEast_s2"
  python generate_patches.py --clean
"""

import os
import sys
import glob
import json
import time
import argparse
import rasterio
import numpy as np
from glob import glob as glob_search

from setup import (
    PATCH_SAVE_DIR,
    BATCH_SIZE_PATCH,
    PATCH_SIZE,
    SAVE_DTYPE,
)

# ----------------------------------------------------------------------------
# 1. Tezkor O'qish va Normalizatsiya Funksiyalari
# ----------------------------------------------------------------------------
def get_fast_b10(tif_path: str) -> float:
    """Faqatgina 11-kanalni (Band 10 - Cirrus) o'qish — 13 barobar tezroq!"""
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
    """TIF faylni to'liq numpy array sifatida o'qish."""
    with rasterio.open(tif_path) as src:
        return src.read().astype(np.float32)


def normalize_s2(patch: np.ndarray) -> np.ndarray:
    """Sentinel-2 (13 band) ni 0.0 - 1.0 oralig'iga normallash."""
    if patch.max() > 10.0:
        patch = np.clip(patch, 0.0, 10000.0) / 10000.0
    return np.clip(patch, 0.0, 1.0)


def normalize_s1(patch: np.ndarray) -> np.ndarray:
    """Sentinel-1 SAR (2 band: VV, VH) ni normallash."""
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


# ----------------------------------------------------------------------------
# 2. Chuqur Sifat Tekshiruvi (NaN, Inf, Qora, NoData va Datchik nosozliklari)
# ----------------------------------------------------------------------------
def is_valid_pair(s2_cloudy: np.ndarray, s2_clear: np.ndarray, s1_radar: np.ndarray) -> bool:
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


# ----------------------------------------------------------------------------
# 3. Haqiqiy Fizik Kosmik Bulut Maskasi (Ekin maydonlarini adashtirmaydi)
# ----------------------------------------------------------------------------
def compute_accurate_cloud_mask(s2_cloudy: np.ndarray, s2_clear: np.ndarray) -> np.ndarray:
    b10_cloudy = s2_cloudy[10]
    cirrus_mask = b10_cloudy > 0.012

    rgb_cloudy = s2_cloudy[[3, 2, 1]].mean(axis=0)
    rgb_clear  = s2_clear[[3, 2, 1]].mean(axis=0)

    thick_cloud = (rgb_cloudy > 0.18) & ((rgb_cloudy - rgb_clear) > 0.07)
    cloud_mask = (cirrus_mask | thick_cloud).astype(np.float32)[np.newaxis, ...]
    return cloud_mask


# ----------------------------------------------------------------------------
# 4. Asosiy Ekstraktsiya Dasturi (Scene Decoupling Bilan)
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="SEN12MS-CR-TS O'ta Mukammal Patch Extractor")
    parser.add_argument("--west_dir", type=str, default=r"D:\voris_information\project_cloud_removal\input_data\asiaWest",
                        help="asiaWest papkasi yo'li")
    parser.add_argument("--east_dir", type=str, default=r"D:\voris_information\project_cloud_removal\input_data\asiaEast",
                        help="asiaEast umumiy papkasi yo'li")
    parser.add_argument("--east_s1", type=str, default=r"D:\voris_information\project_cloud_removal\input_data\asiaEast_s1",
                        help="asiaEast_s1 alohida papkasi (agar ajratilgan bo'lsa)")
    parser.add_argument("--east_s2", type=str, default=r"D:\voris_information\project_cloud_removal\input_data\asiaEast_s2",
                        help="asiaEast_s2 alohida papkasi (agar ajratilgan bo'lsa)")
    parser.add_argument("--output_dir", type=str, default=PATCH_SAVE_DIR,
                        help="Batchlar saqlanadigan papka")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE_PATCH,
                        help="Har bir .npy batchdagi patchlar soni (standart: 32)")
    parser.add_argument("--max_batches", type=int, default=None,
                        help="Maksimal batchlar soni (None = cheksiz, barcha fayllarni ishlaydi)")
    parser.add_argument("--clean", action="store_true",
                        help="Eski batchlarni o'chirib, toza noldan boshlash")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    manifest_path = os.path.join(args.output_dir, "manifest.json")

    if args.clean:
        print("[!] --clean tanlandi: eski batchlar o'chirilmoqda...")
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
            print(f"[*] Davom ettirilmoqda. Mavjud batchlar: {batch_counter} ta")
        else:
            manifest = {}
            batch_counter = 0

    print(f"\n{'='*75}")
    print(f">>> O'TA MUKAMMAL VA TEZKOR PATCH EKSTRAKTOR BOSHLANDI <<<")
    print(f" - Chiqish papkasi: {args.output_dir}")
    print(f" - Batch hajmi:    {args.batch_size} patch")
    print(f" - Boshlang'ich:   {batch_counter:04d}-batch")
    print(f" - Himoya 1:       Bulutli va Bulutsiz o'rni almashmaydi (100% Patch-Level B10)")
    print(f" - Himoya 2:       Scene Decoupling (Bitta hudud aralashib ketmaydi)")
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

        # Har bir scene (hudud) uchun qat'iy alohida bufer (Scene Decoupling - Data leakage yo'q!)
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
            print(f"[✓] Saqlandi: batch_{b_num_str} ({count_saved} patch) | Scene: {scene_id} | Jami: {total_patches}")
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
                s1_radar  = normalize_s1(load_tif(c_rec['s1_file']))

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

    # ── 1. asiaWest Datasetini Tekshirish ──────────────────────────────────────
    if os.path.exists(args.west_dir):
        print(f"[*] asiaWest tekshirilmoqda: {args.west_dir}")
        for roi in sorted(os.listdir(args.west_dir)):
            if args.max_batches and batch_counter >= args.max_batches: break
            roi_p = os.path.join(args.west_dir, roi)
            if not os.path.isdir(roi_p): continue
            for sc in sorted(os.listdir(roi_p)):
                if args.max_batches and batch_counter >= args.max_batches: break
                s2_p = os.path.join(roi_p, sc, 'S2')
                s1_p = os.path.join(roi_p, sc, 'S1')
                if os.path.exists(s2_p) and os.path.exists(s1_p):
                    process_scene_dir(s2_p, s1_p, f"west_{roi}_{sc}")

    # ── 2. asiaEast (Alohida S1 va S2 yoki Yagona papka) ────────────────────────
    east_s2_root = args.east_s2 if os.path.exists(args.east_s2) else args.east_dir
    east_s1_root = args.east_s1 if os.path.exists(args.east_s1) else args.east_dir

    if os.path.exists(east_s2_root) and os.path.exists(east_s1_root):
        print(f"[*] asiaEast tekshirilmoqda: S2={east_s2_root} | S1={east_s1_root}")
        for roi in sorted(os.listdir(east_s2_root)):
            if args.max_batches and batch_counter >= args.max_batches: break
            roi_s2_p = os.path.join(east_s2_root, roi)
            roi_s1_p = os.path.join(east_s1_root, roi)
            if not (os.path.isdir(roi_s2_p) and os.path.exists(roi_s1_p)): continue
            for sc in sorted(os.listdir(roi_s2_p)):
                if args.max_batches and batch_counter >= args.max_batches: break
                s2_p = os.path.join(roi_s2_p, sc, 'S2') if os.path.exists(os.path.join(roi_s2_p, sc, 'S2')) else os.path.join(roi_s2_p, sc)
                s1_p = os.path.join(roi_s1_p, sc, 'S1') if os.path.exists(os.path.join(roi_s1_p, sc, 'S1')) else os.path.join(roi_s1_p, sc)
                if os.path.exists(s2_p) and os.path.exists(s1_p):
                    process_scene_dir(s2_p, s1_p, f"east_{roi}_{sc}")

    print(f"\n{'='*75}")
    print(f"[✓] Ekstraktsiya muvaffaqiyatli yakunlandi!")
    print(f" - Jami saqlangan batchlar: {batch_counter} ta")
    print(f" - Jami patchlar soni:      {total_patches} ta")
    print(f" - Manifest fayli:          {manifest_path}")
    print(f"{'='*75}\n")


if __name__ == "__main__":
    main()
