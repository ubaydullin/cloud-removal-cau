"""What the cloud-free patch says about the field: vegetation level from NDVI, new water from radar."""
from typing import Optional

import numpy as np
from PIL import Image

# NDVI class limits: below 0.2 there is little or no green vegetation.
CLASSES = (('bare', -1.0, 0.2, (176, 152, 118)), ('sparse', 0.2, 0.4, (205, 226, 148)),
           ('moderate', 0.4, 0.6, (104, 186, 92)), ('dense', 0.6, 1.01, (22, 112, 58)))
DECLINE = 0.1           # NDVI drop since the last clear image; twice the model's test error
WATER_DB = -17.0        # smooth open water reflects the radar away: very low VV
NEW_WATER_DROP = 3.0    # dB below the usual level of the same place seen from the same orbit
WATER, NEW_WATER = (64, 140, 255), (255, 84, 54)


def ndvi(s2_13: np.ndarray) -> np.ndarray:
    b8, b4 = s2_13[7], s2_13[3]
    return (b8 - b4) / np.clip(b8 + b4, 1e-4, None)


def _percent(mask: np.ndarray) -> float:
    return round(float(mask.mean() * 100), 1)


def vegetation(clear: np.ndarray, prior: Optional[np.ndarray]) -> tuple[Image.Image, dict]:
    """Vegetation map of the restored image, plus the share that lost NDVI since the last clear image."""
    now = ndvi(clear)
    image = np.zeros((*now.shape, 3), np.uint8)
    report = {'mean_ndvi': round(float(now.mean()), 2), 'declined': None}
    for name, low, high, colour in CLASSES:
        mask = (now >= low) & (now < high)
        image[mask] = colour
        report[name] = _percent(mask)
    if prior is not None:
        before = ndvi(np.nan_to_num(prior))
        report['declined'] = _percent((before >= 0.2) & (before - now > DECLINE))
    return Image.fromarray(image), report


def water(radar: Optional[np.ndarray], backdrop: Image.Image) -> tuple[Optional[Image.Image], Optional[dict]]:
    """Open water now and new water. radar = smoothed VV in dB, (today, usual level before). Clouds do not matter."""
    if radar is None:
        return None, None
    now, before = radar
    valid = (now < 0) & (before < 0)                # 0 dB = outside the swath
    if valid.mean() < 0.9:
        return None, None
    wet = valid & (now < WATER_DB)
    new = wet & (before - now >= NEW_WATER_DROP)
    grey = np.asarray(backdrop.convert('L').resize(now.shape[::-1]), np.float32)
    image = np.repeat((grey * 0.6)[..., None], 3, axis=2)
    image[wet & ~new], image[new] = WATER, NEW_WATER
    return Image.fromarray(image.astype(np.uint8)), {'new': _percent(new), 'usual': _percent(wet & ~new)}
