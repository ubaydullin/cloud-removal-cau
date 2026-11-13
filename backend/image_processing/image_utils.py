import numpy as np
from PIL import Image
import base64
import io


def to_rgb(arr_13band: np.ndarray) -> np.ndarray:
    """Render B4/B3/B2 using fixed Sentinel-2 scaling for sharp visual clarity."""
    # B4 (Red), B3 (Green), B2 (Blue) lentalarini tanlaymiz
    rgb = np.stack(
        [arr_13band[3], arr_13band[2], arr_13band[1]], axis=-1
    ).astype(np.float32)

    # Agar massiv [0, 1] oralig'ida bo'lsa (model output), uni Sentinel-2 diapazoniga [0, 10000] o'tkazamiz
    if rgb.max() <= 1.0:
        rgb = rgb * 10000.0

    # Sentinel-2 optik rasmlari uchun optimal vizual diapazon (0 - 3000 yorug'lik chegarasi)
    # Bu qirralarning tiniq chiqishini ta'minlaydi va xiralikni yo'qotadi
    vmin, vmax = 0.0, 3000.0
    rgb = np.clip((rgb - vmin) / (vmax - vmin), 0, 1)

    # Gamma korreksiya (ranglarni boy va aniq qilish uchun)
    rgb = np.power(rgb, 0.45)

    return (rgb * 255).astype(np.uint8)


def to_sar_rgb(arr_2band: np.ndarray) -> np.ndarray:
    """Render normalized Sentinel-1 VV/VH channels as a grayscale image."""
    vv, vh = arr_2band
    intensity = (0.75 * vv + 0.25 * vh).astype(np.float32)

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