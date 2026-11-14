import os
import json
import random
from torch.utils.data import DataLoader
from setup import PATCH_SAVE_DIR, TRAIN_BATCH_SIZE, VAL_SPLIT_RATIO
from dataset import LazyPretrainDataset


def batch_num_to_paths(patch_dir, batch_num_str):
    """Resolve full paths for cloudy, cloudless, and cloudmask files."""
    cf = os.path.join(patch_dir, f"cloudy_batch_{batch_num_str}.npy")
    clf = os.path.join(patch_dir, f"cloudless_batch_{batch_num_str}.npy")
    cmf = os.path.join(patch_dir, f"cloudmask_batch_{batch_num_str}.npy")
    return cf, clf, cmf


def get_dataloaders(patch_dir=PATCH_SAVE_DIR, batch_size=TRAIN_BATCH_SIZE, num_workers=4, split_ratio=VAL_SPLIT_RATIO):
    """Construct train and validation DataLoaders using scene-level partitioning."""
    manifest_path = os.path.join(patch_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(
            f"Manifest file not found: {manifest_path}. Run generate_patches.py first."
        )

    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    if not manifest:
        raise ValueError("manifest.json is empty.")

    unique_scenes = sorted(list(set(manifest.values())))
    random.seed(42)
    random.shuffle(unique_scenes)

    n_val = max(1, round(len(unique_scenes) * split_ratio))
    val_scenes = set(unique_scenes[:n_val])
    train_scenes = set(unique_scenes[n_val:])

    print(f"\n[*] Scene-Level Split:")
    print(f" - Total scenes (ROI):   {len(unique_scenes)}")
    print(f" - Train scenes:         {len(train_scenes)}")
    print(f" - Validation scenes:    {len(val_scenes)}")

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

    print(f" - Train patches:        {len(train_dataset)} ({len(X_train)} batches)")
    print(f" - Validation patches:   {len(val_dataset)} ({len(X_val)} batches)\n")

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
        print(f"[✓] DataLoaders initialized: {len(t_loader)} train batches, {len(v_loader)} val batches")
    except Exception as e:
        print(f"[!] Manifest loading failed: {e}")
