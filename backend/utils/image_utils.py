import numpy as np
from PIL import Image
import base64
import io

def to_rgb(arr_13band: np.ndarray) -> np.ndarray:
    r = arr_13band[3] # this one is red B4
    g = arr_13band[2] # this one is green B3
    b = arr_13band[1] # this one is blue B2

    rgb = np.stack([r, g, b], axis=-1).astype(np.float32)

    minimum = rgb.min()
    maximum = rgb.max()
    rgb = (rgb - minimum) / (maximum - minimum + 1e-8)
    rgb = np.power(np.clip(rgb, 0, 1), 0.5)

    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)

def numpy_to_base64(arr_uint8: np.ndarray) -> str:
    img = Image.fromarray(arr_uint8)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode("utf-8")