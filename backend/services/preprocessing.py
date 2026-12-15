"""Shared model-input preprocessing for Earth Engine and uploaded imagery."""
import logging

import numpy as np

from config import settings

logger = logging.getLogger(__name__)

S1_BANDS = ["VV", "VH"]
S2_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]
S2_SOURCE_BANDS = [band for band in S2_BANDS if band != "B10"]


def insert_zero_b10(s2_12band: np.ndarray) -> np.ndarray:
    """Insert the SR_HARMONIZED B10 placeholder at model channel index 10."""
    if s2_12band.ndim != 3 or s2_12band.shape[0] != len(S2_SOURCE_BANDS):
        got = s2_12band.shape[0] if s2_12band.ndim else "invalid"
        raise ValueError(
            f"Expected {len(S2_SOURCE_BANDS)} S2 bands before B10 insertion, got {got}."
        )
    zero_b10 = np.zeros_like(s2_12band[:1], dtype=np.float32)
    return np.concatenate([s2_12band[:10], zero_b10, s2_12band[10:]], axis=0)


def mask_s1_border_noise(arr: np.ndarray) -> np.ndarray:
    """Match training's VV > -30 dB and VH > -35 dB border-noise mask."""
    if arr.ndim != 3 or arr.shape[0] != len(S1_BANDS):
        raise ValueError(f"Expected a 2-band S1 array, got shape {arr.shape}.")
    valid = (arr[0] > -30) & (arr[1] > -35)
    valid &= (arr[0] != 0) | (arr[1] != 0)      # Earth Engine returns 0 dB outside the swath
    masked = np.where(valid[np.newaxis, :, :], arr, np.nan)
    logger.info("S1 border-noise mask: masked_fraction=%s", float((~valid).mean()))
    return masked


def normalize_s2(arr: np.ndarray) -> np.ndarray:
    """Clip raw S2 DN/reflectance to [0, 10000] and scale to [0, 1]."""
    return np.clip(arr, settings.s2_clip_min, settings.s2_clip_max) / settings.s2_clip_max


def normalize_s1(arr: np.ndarray) -> np.ndarray:
    """Replace masked S1 pixels with -35 dB, then scale [-35, 5] to [0, 1]."""
    arr = np.nan_to_num(arr, nan=settings.s1_clip_min)
    clipped = np.clip(arr, settings.s1_clip_min, settings.s1_clip_max)
    return (clipped - settings.s1_clip_min) / (settings.s1_clip_max - settings.s1_clip_min)


def channel_stats(arr: np.ndarray, band_names: list[str]) -> list[dict]:
    """Serializable min/max/mean diagnostics for each channel."""
    stats = []
    for band, channel in zip(band_names, arr):
        finite = channel[np.isfinite(channel)]
        stats.append({
            "band": band,
            "min": float(finite.min()) if finite.size else None,
            "max": float(finite.max()) if finite.size else None,
            "mean": float(finite.mean()) if finite.size else None,
        })
    return stats


def s2_clip_fractions(raw_s2: np.ndarray) -> dict[str, float]:
    return {
        band: float((channel >= settings.s2_clip_max).mean())
        for band, channel in zip(S2_BANDS, raw_s2)
    }


def preprocess_model_input(s1_raw: np.ndarray, s2_raw: np.ndarray) -> tuple[np.ndarray, dict]:
    """Apply the exact shared S1/S2 processing and return input plus diagnostics."""
    if s1_raw.ndim != 3 or s1_raw.shape[0] != len(S1_BANDS):
        raise ValueError(f"Expected 2 SAR bands [VV, VH], got shape {s1_raw.shape}.")
    if s2_raw.ndim != 3 or s2_raw.shape[0] != len(S2_BANDS):
        raise ValueError(f"Expected 13 S2 bands, got shape {s2_raw.shape}.")
    if s1_raw.shape[1:] != s2_raw.shape[1:]:
        raise ValueError(f"SAR and S2 spatial shapes differ: {s1_raw.shape[1:]} vs {s2_raw.shape[1:]}")

    raw_s1 = s1_raw.astype(np.float32, copy=False)
    raw_s2 = s2_raw.astype(np.float32, copy=False)
    masked_s1 = mask_s1_border_noise(raw_s1)
    normalized_s1 = normalize_s1(masked_s1)
    normalized_s2 = normalize_s2(raw_s2)
    combined = np.concatenate([normalized_s1, normalized_s2], axis=0)
    diagnostics = {
        "raw_s1": channel_stats(raw_s1, S1_BANDS),
        "raw_s1_after_border_mask": channel_stats(masked_s1, S1_BANDS),
        "raw_s2": channel_stats(raw_s2, S2_BANDS),
        "normalized_s1": channel_stats(normalized_s1, S1_BANDS),
        "normalized_s2": channel_stats(normalized_s2, S2_BANDS),
        "combined": channel_stats(combined, S1_BANDS + S2_BANDS),
        "s1_border_noise_masked_fraction": float(np.isnan(masked_s1[0]).mean()),
        "s2_fraction_at_or_above_clip_max": s2_clip_fractions(raw_s2),
    }
    logger.info("Raw S2 shape=%s; per-channel min/max/mean=%s", raw_s2.shape, diagnostics["raw_s2"])
    logger.info("Raw S1 after border-noise mask shape=%s; per-channel min/max/mean=%s", masked_s1.shape, diagnostics["raw_s1_after_border_mask"])
    logger.info("Raw S2 fraction at/above %s (becomes normalized 1.0): %s", settings.s2_clip_max, diagnostics["s2_fraction_at_or_above_clip_max"])
    logger.info("Normalized S2 shape=%s; per-channel min/max/mean=%s", normalized_s2.shape, diagnostics["normalized_s2"])
    logger.info("Normalized S1 shape=%s; per-channel min/max/mean=%s", normalized_s1.shape, diagnostics["normalized_s1"])
    logger.info("Combined model input shape=%s; per-channel min/max/mean=%s", combined.shape, diagnostics["combined"])
    return combined, diagnostics
