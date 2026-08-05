import numpy as np
from PIL import Image
import base64
import io

S2_RGB_REFLECTANCE_MAX = 0.3


def to_rgb(arr_13band: np.ndarray) -> np.ndarray:
    r = arr_13band[3] # this one is red B4
    g = arr_13band[2] # this one is green B3
    b = arr_13band[1] # this one is blue B2

    rgb = np.stack([r, g, b], axis=-1).astype(np.float32)

    # Sentinel-2 inputs are already normalized to reflectance. A fixed
    # clear-sky ceiling keeps cloudy, cleaned, and reference RGB panels
    # directly comparable instead of stretching each image independently.
    rgb = np.clip(rgb / S2_RGB_REFLECTANCE_MAX, 0, 1)
    rgb = np.power(np.clip(rgb, 0, 1), 0.5)

    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def to_sar_rgb(arr_2band: np.ndarray) -> np.ndarray:
    """Render normalized Sentinel-1 VV/VH channels as a grayscale image."""
    vv, vh = arr_2band
    # VV usually carries the clearest structural information; VH adds useful
    # vegetation/roughness detail. This blend is display-only: the model still
    # receives both original channels independently.
    intensity = (0.75 * vv + 0.25 * vh).astype(np.float32)

    # A percentile stretch prevents a few strong radar returns from making the
    # rest of the SAR image look black.
    low = np.percentile(intensity, 2)
    high = np.percentile(intensity, 98)
    intensity = (intensity - low) / (high - low + 1e-8)
    rgb = np.repeat(np.clip(intensity, 0, 1)[..., None], 3, axis=-1)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)

def numpy_to_base64(arr_uint8: np.ndarray) -> str:
    img = Image.fromarray(arr_uint8)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode("utf-8")
