"""
split_data.py - Scene-Level Spatial Decoupling (Leakage-Free Train/Val Split)

Afzalliklari:
1. Data Leakage (ma'lumot sizishi) xavfini 0 ga tushiradi:
   Bitta ROI (scene) dan olingan patchlar faqat Train yoki faqat Val'ga tushadi.
2. Har bir batch uchun cloudy, cloudless, cloudmask fayllarini avtomatik ulaydi.
3. DataLoader'larni qaytaruvchi qulay get_dataloaders() funksiyasini taqdim etadi.
"""

import os
import json
import random
from torch.utils.data import DataLoader
from setup import PATCH_SAVE_DIR, TRAIN_BATCH_SIZE, VAL_SPLIT_RATIO
from dataset import LazyPretrainDataset


def batch_num_to_paths(patch_dir, batch_num_str):
    """Batch raqamidan to'liq fayl yo'llarini yasaydi."""
    cf = os.path.join(patch_dir, f"cloudy_batch_{batch_num_str}.npy")
    clf = os.path.join(patch_dir, f"cloudless_batch_{batch_num_str}.npy")
    cmf = os.path.join(patch_dir, f"cloudmask_batch_{batch_num_str}.npy")
    return cf, clf, cmf


def get_dataloaders(patch_dir=PATCH_SAVE_DIR, batch_size=TRAIN_BATCH_SIZE, num_workers=4, split_ratio=VAL_SPLIT_RATIO):
    """
    manifest.json asosida Train va Validation DataLoader'larni yaratadi.
    """
    manifest_path = os.path.join(patch_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(
            f"Manifest fayl topilmadi: {manifest_path}!\n"
            f"Oldin 'python generate_patches.py' ni ishga tushirib batchlarni chiqaring."
        )

    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    if not manifest:
        raise ValueError("manifest.json bo'sh! Patchlar mavjud emas.")

    # Unikal scenelarni ajratish
    unique_scenes = sorted(list(set(manifest.values())))
    random.seed(42)
    random.shuffle(unique_scenes)

    n_val = max(1, round(len(unique_scenes) * split_ratio))
    val_scenes = set(unique_scenes[:n_val])
    train_scenes = set(unique_scenes[n_val:])

    print(f"\n[*] Scene-Level Split:")
    print(f" - Jami Scene (ROI):      {len(unique_scenes)} ta")
    print(f" - Train Scene:           {len(train_scenes)} ta")
    print(f" - Validation Scene:      {len(val_scenes)} ta")

    X_train, y_train, m_train = [], [], []
    X_val, y_val, m_val = [], [], []

    for b_str, scene_id in sorted(manifest.items()):
        cf, clf, cmf = batch_num_to_paths(patch_dir, b_str)
        if not (os.path.exists(cf) and os.path.exists(clf) and os.path.exists(cmf)):
            continue

        if scene_id in val_scenes:
            X_val.append(cf)
            y_val.append(clf)
            m_val.append(cmf)
        else:
            X_train.append(cf)
            y_train.append(clf)
            m_train.append(cmf)

    train_dataset = LazyPretrainDataset(X_train, y_train, m_train, augment=True, modality_dropout_prob=0.10)
    val_dataset = LazyPretrainDataset(X_val, y_val, m_val, augment=False)

    print(f" - Train Patches:         {len(train_dataset)} ta ({len(X_train)} batch)")
    print(f" - Validation Patches:    {len(val_dataset)} ta ({len(X_val)} batch)\n")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    return train_loader, val_loader


if __name__ == "__main__":
    try:
        t_loader, v_loader = get_dataloaders()
        print(f"[✓] DataLoaders muvaffaqiyatli yuklandi: {len(t_loader)} train batches, {len(v_loader)} val batches")
    except Exception as e:
        print(f"[!] Manifest yuklanmadi: {e}")
