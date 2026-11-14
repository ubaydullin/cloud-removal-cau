import numpy as np
import torch
from torch.utils.data import Dataset


class LazyPretrainDataset(Dataset):
    """Memory-mapped dataset reader for pretraining patches."""

    def __init__(self, cloudy_files, cloudless_files, cloudmask_files,
                 augment=True, modality_dropout_prob=0.10):
        super().__init__()
        assert len(cloudy_files) == len(cloudless_files) == len(cloudmask_files), \
            "File lists for cloudy, cloudless, and cloudmask must have identical lengths."

        self.augment = augment
        self.modality_dropout_prob = modality_dropout_prob
        self.index = []

        for cf, clf, cmf in zip(cloudy_files, cloudless_files, cloudmask_files):
            n = len(np.load(cf, mmap_mode='r'))
            for i in range(n):
                self.index.append((cf, clf, cmf, i))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        cf, clf, cmf, i = self.index[idx]

        c = np.load(cf, mmap_mode='r')[i].copy()
        cl = np.load(clf, mmap_mode='r')[i].copy()
        cm = np.load(cmf, mmap_mode='r')[i].copy()

        c = torch.tensor(c, dtype=torch.float32)
        cl = torch.tensor(cl, dtype=torch.float32)
        cm = torch.tensor(cm, dtype=torch.float32)

        if self.augment:
            if torch.rand(1) > 0.5:
                c = torch.flip(c, [2])
                cl = torch.flip(cl, [2])
                cm = torch.flip(cm, [2])

            if torch.rand(1) > 0.5:
                c = torch.flip(c, [1])
                cl = torch.flip(cl, [1])
                cm = torch.flip(cm, [1])

            k = torch.randint(0, 4, (1,)).item()
            if k > 0:
                c = torch.rot90(c, k, [1, 2])
                cl = torch.rot90(cl, k, [1, 2])
                cm = torch.rot90(cm, k, [1, 2])

            # Random brightness and contrast jitter on optical bands
            if torch.rand(1).item() < 0.25:
                brightness = 0.94 + torch.rand(1).item() * 0.12
                contrast = 0.94 + torch.rand(1).item() * 0.12

                s2_mean = c[2:].mean()
                c[2:] = ((c[2:] - s2_mean) * contrast + s2_mean) * brightness
                c[2:] = c[2:].clamp(0.0, 1.0)

                cl_mean = cl.mean()
                cl = ((cl - cl_mean) * contrast + cl_mean) * brightness
                cl = cl.clamp(0.0, 1.0)

            # Modality dropout: zero optical bands to force SAR guidance
            if torch.rand(1).item() < self.modality_dropout_prob:
                c[2:] = 0.0
                cm = torch.ones_like(cm)

        return c, cl, cm
