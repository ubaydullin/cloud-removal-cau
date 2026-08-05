import numpy as np
from PIL import Image
import base64
import io

S2_RGB_REFLECTANCE_MAX = 0.3


def to_rgb(arr_13band: np.ndarray) -> np.ndarray:
    # Sentinel-2 RGB uses B4, B3, B2.
    r = arr_13band[3]
    g = arr_13band[2]
    b = arr_13band[1]

    rgb = np.stack([r, g, b], axis=-1).astype(np.float32)

    # Keep cloudy, cleaned, and reference panels comparable.
    rgb = np.clip(rgb / S2_RGB_REFLECTANCE_MAX, 0, 1)
    rgb = np.power(np.clip(rgb, 0, 1), 0.5)

    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def to_sar_rgb(arr_2band: np.ndarray) -> np.ndarray:
    """Render normalized Sentinel-1 VV/VH channels as a grayscale image."""
    vv, vh = arr_2band
    # Display-only VV/VH blend; model inputs retain both channels.
    intensity = (0.75 * vv + 0.25 * vh).astype(np.float32)

    # Limit the effect of strong radar returns.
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
