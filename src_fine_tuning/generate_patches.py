"""
generate_patches.py (tuzatilgan versiya)

Asosiy o'zgarishlar:
  * Takroriy fayllar (gap30d va h.k.) jimgina ustiga yozilmaydi, aniq xabar beriladi
  * Cloudy / cloudless / cloudmask o'lchami (H, W), band soni va georeference tekshiriladi
  * Cloudmask masshtabi (0-1, 0-100, 0-255) avtomatik aniqlanadi
  * Nodata: NaN, src.nodata va "barcha bandlar 0" piksellari yaroqsiz hisoblanadi
  * Chekkadagi patchlar ham olinadi (overlap bilan)
  * Xato bo'lsa, shu cell'ning saqlanmagan patchlari tozalanadi (keyingi cell'ga o'tmaydi)
  * Batch fayllar atomik yoziladi (yarim yozilgan juftliklar qolmaydi)
  * manifest.json har batch'dan keyin yoziladi
  * Qayta ishga tushirishda eski batch'lar ustiga yozilmaydi (--clean yoki davom ettirish)
  * Har cell uchun statistika chiqariladi

Ishga tushirish:
  python generate_patches.py
  python generate_patches.py --clean                # eski batch'larni o'chirib, noldan boshlash
  python generate_patches.py --dataset "D:/.../cloud_removal_fine_tuning_dataset"
"""

import os
import re
import glob
import json
import errno
import argparse
import traceback

import numpy as np
import rasterio

# ----------------------------------------------------------------------------
# Sozlamalar
# ----------------------------------------------------------------------------
SAVE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "output_data",
    "gee_fine_tuning_patches",
)

PATCH_SIZE = 256
STRIDE = 256
BATCH_SIZE = 32
INCLUDE_EDGES = True            # o'ng/pastki chekkadagi qoldiqni ham olish (overlap bilan)

MIN_VALID_RATIO = 0.95          # 0.80 dan oshirildi: yaroqsiz piksellar ulushi kam bo'lsin
MIN_PATCH_CLOUD_FRAC = 0.05
MAX_PATCH_CLOUD_FRAC = 0.85   # >85% bulut: model xira hallutsinatsiya qiladi, skip qilinadi
ZERO_ALL_BANDS_IS_NODATA = True  # GEE'da nodata ko'pincha 0 bo'ladi
SAVE_DTYPE = np.float16         # aniqlik muhim bo'lsa np.float32 qiling

# Band indekslari (B10 cirrus - ignor qilinadi, chunki L2A da mavjud emas / doim 0)
B10_INDEX_CLOUDY = 12           # 2 SAR + S2 ichida 10-indeks
B10_INDEX_CLOUDLESS_13 = 10     # 13 bandli S2
B10_INDEX_CLOUDLESS_15 = 12     # 15 bandli (SAR + S2)

VALID_CELL_IDS = [
    'Uzbekistan_cell35_high',
    'Uzbekistan_cell49_medium',
    'Uzbekistan_cell53_high',
    'Uzbekistan_cell57_high',
    'Uzbekistan_cell70_medium',
    'Uzbekistan_cell78_medium',
    'Uzbekistan_cell151_low',
    'Uzbekistan_cell159_high',
    'Uzbekistan_cell201_low',
    'Uzbekistan_cell203_high',
    'Uzbekistan_cell203_medium',
    'Uzbekistan_cell216_medium',
    'Uzbekistan_cell223_high',
    'Uzbekistan_cell234_medium',
    'Uzbekistan_cell238_medium',
    'Uzbekistan_cell240_low',
    'Uzbekistan_cell242_high',
    'Uzbekistan_cell249_low',
    'Uzbekistan_cell251_medium',
    'Uzbekistan_cell265_medium',
    'Uzbekistan_cell267_medium',
    'Uzbekistan_cell280_low',
    'Uzbekistan_cell289_medium',
    'Uzbekistan_cell291_high',
    'Uzbekistan_cell303_low',
    'Uzbekistan_cell306_high',
    'Uzbekistan_cell903_low',
    'Uzbekistan_cell905_medium',
    'Uzbekistan_cell909_low',
    'Uzbekistan_cell912_low',
    'Uzbekistan_cell913_high',
    'Uzbekistan_cell914_medium',
]

FILE_RE = re.compile(
    r"(cloudy|cloudless|cloudmask)_patch_Uzbekistan_cell(\d+)_(high|medium|low)"
    r"_(15|13|1)band(?:_gap30d)?\.tif$"
)


# ----------------------------------------------------------------------------
# Normalizatsiya
# ----------------------------------------------------------------------------
def normalize_s2_gee(patch):
    patch = np.nan_to_num(patch, nan=0.0)
    patch = np.clip(patch, 0, 10000)
    return patch / 10000.0


def normalize_s1_gee(patch):
    patch = np.nan_to_num(patch, nan=-35.0)
    patch = np.clip(patch, -35, 5)
    return (patch + 35) / 40.0


# ----------------------------------------------------------------------------
# Fayllarni topish va juftlash
# ----------------------------------------------------------------------------
def parse_cell_id(filename):
    m = FILE_RE.match(filename)
    if not m:
        return None, None
    cell_id = f"Uzbekistan_cell{m.group(2)}_{m.group(3)}"
    return cell_id, m.group(1)


def build_pairs(dataset_dir, valid_cell_ids):
    tif_files = sorted(glob.glob(os.path.join(dataset_dir, "*.tif")))
    pairs = {}

    for f in tif_files:
        name = os.path.basename(f)
        cell_id, kind = parse_cell_id(name)
        if cell_id is None or cell_id not in valid_cell_ids:
            continue
        if kind in pairs.get(cell_id, {}):
            print(f"  DUPLICATE: {cell_id}/{kind}: '{name}' skipped "
                  f"(already using '{os.path.basename(pairs[cell_id][kind])}')")
            continue
        pairs.setdefault(cell_id, {})[kind] = f

    complete = {}
    for cid, p in pairs.items():
        missing_kinds = [k for k in ("cloudy", "cloudless", "cloudmask") if k not in p]
        if missing_kinds:
            print(f"  INCOMPLETE: {cid} -> missing {missing_kinds}, skipped")
            continue
        complete[cid] = p

    never_found = sorted(set(valid_cell_ids) - set(pairs))
    if never_found:
        print(f"  MISSING (no files at all): {never_found}")

    return complete


# ----------------------------------------------------------------------------
# Rasterni o'qish va maskalar
# ----------------------------------------------------------------------------
def load_tif(path):
    with rasterio.open(path) as src:
        data = src.read().astype(np.float32)
        meta = {
            "nodata": src.nodata,
            "crs": src.crs,
            "transform": src.transform,
        }
    return data, meta


def compute_valid_mask_raw(raw, nodata_val, ignore_band_index=None):
    """True = yaroqli piksel. NaN, nodata va (ixtiyoriy) 'barcha bandlar 0' yaroqsiz."""
    keep = [i for i in range(raw.shape[0]) if i != ignore_band_index]
    data = raw[keep]

    invalid = np.isnan(data)
    if nodata_val is not None:
        invalid |= (data == nodata_val)
    invalid_any = invalid.any(axis=0)

    if ZERO_ALL_BANDS_IS_NODATA:
        invalid_any |= np.all(data == 0, axis=0)

    return ~invalid_any


def load_cloud_frac_map(path):
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        meta = {"crs": src.crs, "transform": src.transform}

    arr = np.nan_to_num(arr, nan=0.0)
    vmin, vmax = float(arr.min()), float(arr.max())
    print(f"   cloudmask raw range: {vmin:.3f} .. {vmax:.3f}")

    if vmax > 1.0 + 1e-6:
        if vmax <= 100.0:
            print("   WARNING: cloudmask looks like percent (0-100) -> dividing by 100")
            arr = arr / 100.0
        elif vmax <= 255.0:
            print("   WARNING: cloudmask looks like 0-255 -> dividing by 255")
            arr = arr / 255.0
        else:
            raise ValueError(f"Unexpected cloudmask range: {vmin}..{vmax}")

    return np.clip(arr, 0.0, 1.0), meta


def check_alignment(meta_a, meta_b, name_a, name_b, tol=1e-6):
    if meta_a["crs"] != meta_b["crs"]:
        raise ValueError(f"CRS mismatch: {name_a}={meta_a['crs']} vs {name_b}={meta_b['crs']}")
    ta, tb = meta_a["transform"], meta_b["transform"]
    if any(abs(a - b) > tol * max(1.0, abs(a)) for a, b in zip(tuple(ta)[:6], tuple(tb)[:6])):
        raise ValueError(f"Transform mismatch: {name_a}={ta} vs {name_b}={tb}")


# ----------------------------------------------------------------------------
# Patch pozitsiyalari
# ----------------------------------------------------------------------------
def patch_positions(length, size, stride):
    if length < size:
        return []
    pos = list(range(0, length - size + 1, stride))
    if INCLUDE_EDGES and pos[-1] + size < length:
        pos.append(length - size)
    return pos


# ----------------------------------------------------------------------------
# Saqlash
# ----------------------------------------------------------------------------
def save_batch_safe(batch_c, batch_cl, batch_cm, batch_num, save_path):
    """Uchala faylni atomik yozadi. Xato bo'lsa hammasini o'chiradi.
    Qaytaradi: (success, disk_full)"""
    names = ("cloudy", "cloudless", "cloudmask")
    finals = [os.path.join(save_path, f"{n}_batch_{batch_num:03d}.npy") for n in names]
    tmps = [p[:-4] + ".tmp.npy" for p in finals]
    arrays = (batch_c, batch_cl, batch_cm)

    try:
        for tmp, arr in zip(tmps, arrays):
            np.save(tmp, np.stack(arr).astype(SAVE_DTYPE))
        for tmp, fin in zip(tmps, finals):
            os.replace(tmp, fin)
        return True, False
    except OSError as e:
        disk_full = (e.errno == errno.ENOSPC)
        print(f"  Save error ({'DISK FULL' if disk_full else 'OSError'}): {e}")
        for p in tmps + finals:
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
        return False, disk_full


def write_manifest(manifest, manifest_path):
    tmp = manifest_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp, manifest_path)


def existing_batch_numbers(save_path):
    nums = []
    for p in glob.glob(os.path.join(save_path, "cloudy_batch_*.npy")):
        m = re.search(r"cloudy_batch_(\d+)\.npy$", os.path.basename(p))
        if m:
            nums.append(int(m.group(1)))
    return sorted(nums)


def clean_output(save_path):
    removed = 0
    for p in glob.glob(os.path.join(save_path, "*_batch_*.npy")):
        os.remove(p)
        removed += 1
    mp = os.path.join(save_path, "manifest.json")
    if os.path.exists(mp):
        os.remove(mp)
    print(f"Cleaned {removed} old batch files (+ manifest).")


# ----------------------------------------------------------------------------
# Asosiy ish
# ----------------------------------------------------------------------------
def process_cell(cell_id, files):
    """Cell'ni o'qib, patchlar generatori sifatida (patch, cl_patch, cm_patch) qaytaradi
    va statistikani lug'atda beradi. Xato bo'lsa exception ko'tariladi."""
    cloudy_raw, cloudy_meta = load_tif(files['cloudy'])
    cloudless_raw, clear_meta = load_tif(files['cloudless'])
    print(f"   cloudy shape: {cloudy_raw.shape}, cloudless shape: {cloudless_raw.shape}")

    if cloudy_raw.shape[0] != 15:
        raise ValueError(f"cloudy must have 15 bands, got {cloudy_raw.shape[0]}")
    if cloudless_raw.shape[0] not in (13, 15):
        raise ValueError(f"cloudless must have 13 or 15 bands, got {cloudless_raw.shape[0]}")

    cloud_frac_map, mask_meta = load_cloud_frac_map(files['cloudmask'])

    if not (cloudy_raw.shape[1:] == cloudless_raw.shape[1:] == cloud_frac_map.shape):
        raise ValueError(
            f"Spatial shape mismatch: cloudy={cloudy_raw.shape[1:]}, "
            f"cloudless={cloudless_raw.shape[1:]}, cloudmask={cloud_frac_map.shape}"
        )
    check_alignment(cloudy_meta, clear_meta, "cloudy", "cloudless")
    check_alignment(cloudy_meta, mask_meta, "cloudy", "cloudmask")

    clear_b10_idx = (B10_INDEX_CLOUDLESS_13 if cloudless_raw.shape[0] == 13
                     else B10_INDEX_CLOUDLESS_15)
    cloudy_valid = compute_valid_mask_raw(cloudy_raw, cloudy_meta["nodata"],
                                          ignore_band_index=B10_INDEX_CLOUDY)
    clear_valid = compute_valid_mask_raw(cloudless_raw, clear_meta["nodata"],
                                         ignore_band_index=clear_b10_idx)

    sar = normalize_s1_gee(cloudy_raw[0:2])
    s2_cloudy = normalize_s2_gee(cloudy_raw[2:15])
    cloudy_combined = np.vstack([sar, s2_cloudy])

    if cloudless_raw.shape[0] == 15:
        s2_cloudless = normalize_s2_gee(cloudless_raw[2:15])
    else:
        s2_cloudless = normalize_s2_gee(cloudless_raw)

    del cloudy_raw, cloudless_raw

    h, w = cloudy_combined.shape[1], cloudy_combined.shape[2]
    stats = {"skipped_invalid": 0, "skipped_cloud": 0}

    def generator():
        for y in patch_positions(h, PATCH_SIZE, STRIDE):
            for x in patch_positions(w, PATCH_SIZE, STRIDE):
                sl = (slice(y, y + PATCH_SIZE), slice(x, x + PATCH_SIZE))

                if (cloudy_valid[sl].mean() < MIN_VALID_RATIO
                        or clear_valid[sl].mean() < MIN_VALID_RATIO):
                    stats["skipped_invalid"] += 1
                    continue

                frac = float(cloud_frac_map[sl].mean())
                if frac < MIN_PATCH_CLOUD_FRAC or frac > MAX_PATCH_CLOUD_FRAC:
                    stats["skipped_cloud"] += 1
                    continue

                yield (cloudy_combined[:, sl[0], sl[1]],
                       s2_cloudless[:, sl[0], sl[1]],
                       cloud_frac_map[sl][np.newaxis, :, :])

    return generator(), stats


def process_all_cells(dataset_path_fine_tuning, start_batch_num=0):
    os.makedirs(SAVE_PATH, exist_ok=True)
    manifest_path = os.path.join(SAVE_PATH, "manifest.json")

    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)

    pairs = build_pairs(dataset_path_fine_tuning, VALID_CELL_IDS)
    print(f"The number of working cells: {len(pairs)}")
    print(f"Found: {sorted(pairs.keys())}")

    batch_num = start_batch_num
    total = 0
    total_skipped_invalid = 0
    total_skipped_cloud = 0
    failed_cells = []
    stopped_early = False

    for cell_id, files in sorted(pairs.items()):
        if stopped_early:
            break
        print(f"\n-> {cell_id} working...")

        # Har cell uchun alohida buferlar: xato bo'lsa keyingi cell'ga o'tmaydi
        batch_c, batch_cl, batch_cm = [], [], []
        cell_patch_count = 0
        cell_saved_batches = []

        def flush():
            nonlocal batch_num, stopped_early
            ok, disk_full = save_batch_safe(batch_c, batch_cl, batch_cm, batch_num, SAVE_PATH)
            if ok:
                manifest[str(batch_num)] = cell_id
                write_manifest(manifest, manifest_path)
                cell_saved_batches.append(batch_num)
                print(f"  Batch {batch_num} saved ({len(batch_c)} patches). Total: {total}")
                batch_num += 1
                batch_c.clear(); batch_cl.clear(); batch_cm.clear()
            else:
                print("  Stopped - could not save batch" + (" (disk full)" if disk_full else ""))
                stopped_early = True

        try:
            gen, stats = process_cell(cell_id, files)

            for patch, cl_patch, cm_patch in gen:
                batch_c.append(patch.astype(SAVE_DTYPE))
                batch_cl.append(cl_patch.astype(SAVE_DTYPE))
                batch_cm.append(cm_patch.astype(SAVE_DTYPE))
                total += 1
                cell_patch_count += 1

                if len(batch_c) >= BATCH_SIZE:
                    flush()
                    if stopped_early:
                        break

            if batch_c and not stopped_early:
                flush()

            total_skipped_invalid += stats["skipped_invalid"]
            total_skipped_cloud += stats["skipped_cloud"]
            print(f"  {cell_id}: {cell_patch_count} patches added | "
                  f"skipped invalid: {stats['skipped_invalid']}, "
                  f"skipped cloud_frac: {stats['skipped_cloud']}")

        except Exception as e:
            print(f"  Error ({cell_id}): {e}")
            traceback.print_exc()
            failed_cells.append(cell_id)
            # Saqlanmagan patchlar tashlanadi; total'dan ham ayiramiz
            unsaved = len(batch_c)
            total -= unsaved
            batch_c.clear(); batch_cl.clear(); batch_cm.clear()
            if cell_saved_batches:
                print(f"  NOTE: {cell_id} partially saved in batches {cell_saved_batches}")

    status = "STOPPED EARLY" if stopped_early else "Finished"
    print(f"\n{status}. Total: {total} patches, next batch_num: {batch_num}")
    print(f"Skipped (invalid/nodata): {total_skipped_invalid}")
    print(f"Skipped (cloud_frac out of [{MIN_PATCH_CLOUD_FRAC}, {MAX_PATCH_CLOUD_FRAC}]): "
          f"{total_skipped_cloud}")
    if failed_cells:
        print(f"Failed cells: {failed_cells}")
    print(f"Manifest: {manifest_path} ({len(manifest)} batches)")

    return total, batch_num


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None, help="Dataset papkasi (setup.py o'rniga)")
    parser.add_argument("--clean", action="store_true",
                        help="Eski batch fayllarni o'chirib, 0 dan boshlash")
    args = parser.parse_args()

    if args.dataset:
        dataset_path = args.dataset
    else:
        from setup import dataset_path_fine_tuning
        dataset_path = dataset_path_fine_tuning

    if not os.path.isdir(dataset_path):
        raise SystemExit(f"Dataset folder not found: {dataset_path}")

    os.makedirs(SAVE_PATH, exist_ok=True)
    if args.clean:
        clean_output(SAVE_PATH)
        start = 0
    else:
        nums = existing_batch_numbers(SAVE_PATH)
        start = (nums[-1] + 1) if nums else 0
        if nums:
            print(f"Existing batches found (0..{nums[-1]}). Continuing from batch {start}. "
                  f"Use --clean to start over.")

    process_all_cells(dataset_path, start_batch_num=start)


if __name__ == "__main__":
    main()