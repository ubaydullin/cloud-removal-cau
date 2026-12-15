"""Decoding and validation for model-input uploads, independent of Earth Engine."""
import io
import logging
from typing import Any, Optional

import numpy as np
from PIL import Image

from config import settings
from services.preprocessing import S1_BANDS, S2_BANDS, insert_zero_b10, normalize_s2, preprocess_model_input

logger = logging.getLogger(__name__)


def _as_channel_first(arr: np.ndarray, filename: str) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim != 3:
        raise ValueError(f"{filename}: expected a 3-D band raster, got shape {arr.shape}.")
    # GeoTIFF readers return (bands, height, width). Accept NPY HWC only when
    # its final axis is unambiguously a supported band count.
    if arr.shape[0] not in (2, 12, 13, 15) and arr.shape[-1] in (2, 12, 13, 15):
        arr = np.moveaxis(arr, -1, 0)
    return arr.astype(np.float32, copy=False)


def read_raster_upload(contents: bytes, filename: Optional[str]) -> np.ndarray:
    """Read a .npy or GeoTIFF upload into a (bands, height, width) array."""
    display_name = filename or "upload"
    suffix = display_name.lower().rsplit(".", 1)[-1] if "." in display_name else ""
    try:
        if suffix == "npy":
            return _as_channel_first(np.load(io.BytesIO(contents), allow_pickle=False), display_name)
        if suffix in {"tif", "tiff"}:
            try:
                from rasterio.io import MemoryFile
            except ImportError as exc:  # installation issue, not a client error
                raise RuntimeError("GeoTIFF support requires the rasterio package.") from exc
            with MemoryFile(contents) as memfile:
                with memfile.open() as dataset:
                    return _as_channel_first(dataset.read(), display_name)
    except RuntimeError:
        raise
    except Exception as exc:
        raise ValueError(f"{display_name}: could not read a valid .npy or GeoTIFF file ({exc}).") from exc
    raise ValueError(f"{display_name}: unsupported format; upload a .npy, .tif, or .tiff file.")


def _resize(arr: np.ndarray, source_name: str) -> np.ndarray:
    expected = settings.patch_size
    if arr.shape[1:] == (expected, expected):
        return arr
    logger.info("Resizing %s from %sx%s to %sx%s for model input", source_name, arr.shape[2], arr.shape[1], expected, expected)
    # One floating point image per band avoids applying display scaling to data.
    return np.stack(
        [np.asarray(Image.fromarray(band).resize((expected, expected), Image.Resampling.BILINEAR)) for band in arr],
        axis=0,
    ).astype(np.float32)


def _range_warnings(s1: np.ndarray, s2: np.ndarray) -> list[str]:
    warnings: list[str] = []
    s1_finite = s1[np.isfinite(s1)]
    s2_finite = s2[np.isfinite(s2)]
    if s1_finite.size and s1_finite.min() >= 0 and s1_finite.max() <= 1:
        warnings.append("SAR values are all within [0, 1]; they may already be normalized instead of raw dB.")
    if s2_finite.size and s2_finite.min() >= 0 and s2_finite.max() <= 1:
        warnings.append("S2 values are all within [0, 1]; they may be reflectance fractions instead of raw DN (0-10000).")
    for message in warnings:
        logger.warning("Upload input range: %s", message)
    return warnings


def prepare_prior(s2: np.ndarray) -> np.ndarray:
    """Last clear S2 image (12 or 13 raw bands) -> normalized 13-band temporal input."""
    if s2.shape[0] == 12:
        s2 = insert_zero_b10(s2)
    if s2.shape[0] != len(S2_BANDS):
        raise ValueError(f"Last clear image must have 12 or 13 bands; got {s2.shape[0]}.")
    return normalize_s2(np.nan_to_num(_resize(s2, "last clear image")))


def prepare_upload_input(
    *,
    combined: Optional[np.ndarray] = None,
    sar: Optional[np.ndarray] = None,
    s2: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Validate either upload mode and produce the shared normalized 15-band tensor."""
    if combined is not None:
        if sar is not None or s2 is not None:
            raise ValueError("Provide either combined_file or both sar_file and s2_file, not both modes.")
        if combined.shape[0] != settings.model_in_ch:
            raise ValueError(f"Combined upload must have {settings.model_in_ch} bands [VV, VH, B1...B12]; got {combined.shape[0]}.")
        combined = _resize(combined, "combined upload")
        raw_s1, raw_s2 = combined[:2], combined[2:]
        mode = "combined"
        b10_inserted = False
    else:
        if sar is None or s2 is None:
            raise ValueError("Provide one combined_file, or both sar_file and s2_file.")
        if sar.shape[0] != len(S1_BANDS):
            raise ValueError(f"SAR upload must have 2 bands [VV, VH]; got {sar.shape[0]}.")
        if s2.shape[0] == 12:
            s2 = insert_zero_b10(s2)
            b10_inserted = True
            logger.info("Upload S2 has 12 bands; inserted zero-filled B10 at channel index 10")
        elif s2.shape[0] == 13:
            b10_inserted = False
        else:
            raise ValueError(f"S2 upload must have 12 bands (without B10) or 13 bands; got {s2.shape[0]}.")
        raw_s1 = _resize(sar, "SAR upload")
        raw_s2 = _resize(s2, "S2 upload")
        mode = "separate"

    warnings = _range_warnings(raw_s1, raw_s2)
    model_input, diagnostics = preprocess_model_input(raw_s1, raw_s2)
    diagnostics.update({
        "input_mode": mode,
        "b10_zero_inserted": b10_inserted,
        "warnings": warnings,
        "model_input_shape": list(model_input.shape),
    })
    return model_input, diagnostics
