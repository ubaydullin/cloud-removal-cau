import base64
import hashlib
import io
import logging
import threading
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image, ImageFilter

from config import settings
from services.field_analysis import vegetation, water
from models.unet import TemporalUNet, UNetAttention
from image_processing.image_utils import to_sar_rgb, numpy_to_base64

logger = logging.getLogger(__name__)

_device = torch.device(
    'cuda' if torch.cuda.is_available()
    else 'mps' if torch.backends.mps.is_available() else 'cpu'
)
# 15 = SAR + cloudy S2; 28 = the same plus the last clear S2 image (v5 temporal model).
_model_in_ch = settings.model_in_ch
_model = None
_model_lock = threading.Lock()      # requests run in threads; the device runs one batch at a time

# Demo mode: when the trained checkpoint is unavailable the pipeline still runs
# end-to-end using the classical temporal-interpolation baseline
# (proposal Table 5.1, baseline row "Linear temporal interpolation").
MODEL_AVAILABLE = False


# ───────────────────────── Model yuklash ─────────────────────────

def _extract_state_dict(checkpoint: object) -> Mapping[str, torch.Tensor]:
    """Return a state dict from either a raw or a wrapped checkpoint."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError(
            "Checkpoint must be a state_dict or a dictionary containing one; "
            f"got {type(checkpoint).__name__}."
        )

    for key in ("model_state_dict", "state_dict"):
        candidate = checkpoint.get(key)
        if isinstance(candidate, Mapping):
            logger.info("Using checkpoint field '%s'", key)
            checkpoint = candidate
            break

    if not checkpoint:
        raise ValueError("Checkpoint state_dict is empty.")

    invalid_keys = [key for key in checkpoint if not isinstance(key, str)]
    non_tensors = [key for key, value in checkpoint.items()
                   if not isinstance(value, (torch.Tensor, torch.nn.Parameter))]
    if invalid_keys or non_tensors:
        raise ValueError(
            "Could not find a valid model state_dict in the checkpoint. "
            "Expected string parameter names mapped to tensors."
        )

    state_dict = dict(checkpoint)
    for prefix in ("module.", "_orig_mod."):
        if state_dict and all(key.startswith(prefix) for key in state_dict):
            state_dict = {
                key[len(prefix):]: value for key, value in state_dict.items()
            }
            logger.info("Removed '%s' prefix from checkpoint keys", prefix)

    return state_dict


def _load_model_weights() -> None:
    global _model, _model_in_ch
    try:
        checkpoint_path = Path(settings.model_weights_path)
        checkpoint_stat = checkpoint_path.stat()
        checkpoint_md5 = hashlib.md5(checkpoint_path.read_bytes()).hexdigest()
        logger.info(
            "Checkpoint diagnostics: path=%s; md5=%s; modified=%s",
            checkpoint_path.resolve(),
            checkpoint_md5,
            datetime.fromtimestamp(checkpoint_stat.st_mtime, tz=timezone.utc).isoformat(),
        )
        checkpoint = torch.load(
            settings.model_weights_path,
            map_location=_device,
            weights_only=True,
        )
        state_dict = _extract_state_dict(checkpoint)

        if "change.weight" in state_dict:
            _model_in_ch = settings.model_in_ch + settings.model_out_ch
            _model = TemporalUNet(settings.model_out_ch).to(_device)
        else:
            _model = UNetAttention(settings.model_in_ch, settings.model_out_ch).to(_device)
        model_state_dict = _model.state_dict()
        compatible_state_dict = {}
        for k, v in state_dict.items():
            if k in model_state_dict and model_state_dict[k].shape == v.shape:
                compatible_state_dict[k] = v

        _model.load_state_dict(compatible_state_dict, strict=False)
        matched_ratio = len(compatible_state_dict) / max(1, len(model_state_dict))
        skipped_checkpoint_keys = [k for k in state_dict if k not in compatible_state_dict]
        logger.info(
            f"Checkpoint yuklandi: {len(compatible_state_dict)}/{len(model_state_dict)} ta layer moslashtirildi"
        )
        if matched_ratio < 0.9:
            # A partially-matched checkpoint silently produces garbage predictions
            # while still being reported as "neural" — treat as load failure.
            logger.error(
                "Only %.0f%% of layers matched checkpoint (%d skipped checkpoint keys, e.g. %s)",
                matched_ratio * 100, len(skipped_checkpoint_keys),
                skipped_checkpoint_keys[:3],
            )
            raise RuntimeError(
                f"Checkpoint incompatible: only {len(compatible_state_dict)}/{len(model_state_dict)} "
                "layers matched the model architecture."
            )

    except FileNotFoundError as exc:
        logger.warning(
            "Checkpoint not found at '%s' — starting in DEMO mode "
            "(classical temporal-interpolation baseline). "
            "Drop the trained .pth into this path and restart to enable the neural model.",
            settings.model_weights_path,
        )
        raise FileNotFoundError from exc
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load a compatible {_model_in_ch}→"
            f"{settings.model_out_ch} model checkpoint from "
            f"'{settings.model_weights_path}': {exc}"
        ) from exc


try:
    _load_model_weights()
    MODEL_AVAILABLE = True
except FileNotFoundError:
    MODEL_AVAILABLE = False
except Exception:
    logger.exception("Checkpoint loading failed — falling back to DEMO baseline")
    MODEL_AVAILABLE = False

if MODEL_AVAILABLE:
    _model.eval()

logger.info(
    "Inference mode: %s | checkpoint=%s → device: %s, channels: %s→%s",
    f"neural ({type(_model).__name__})" if MODEL_AVAILABLE else "DEMO baseline",
    settings.model_weights_path,
    _device,
    _model_in_ch,
    settings.model_out_ch,
)


def _infer(combined_15ch: np.ndarray, prior: Optional[np.ndarray]) -> np.ndarray:
    """Model forward pass -> (13, H, W). A missing prior is fed as zeros, as in training."""
    x = np.nan_to_num(combined_15ch, nan=0.0).astype(np.float32)
    if _model_in_ch > settings.model_in_ch:
        if prior is None:
            prior = np.zeros((_model_in_ch - settings.model_in_ch, *x.shape[1:]), np.float32)
        x = np.concatenate([x, np.nan_to_num(prior, nan=0.0).astype(np.float32)])
    with _model_lock, torch.inference_mode():
        return _model(torch.from_numpy(x)[None].to(_device))[0].cpu().numpy()


# ───────────────────────── Tiniqlashtirish sozlamalari ─────────────────────────
# Xohlasangiz config.py (settings) ichiga shu nomlar bilan qo'shib o'zgartirishingiz mumkin.

def _opt(name: str, default):
    return getattr(settings, name, default)


UPSCALE = int(_opt("output_upscale", 4))                       # 256px -> 1024px
SHARPEN_PERCENT = int(_opt("output_sharpen_percent", 90))
KEEP_CLEAR_PIXELS = bool(_opt("keep_clear_pixels", True))      # bulutsiz joyni asl inputdan olish
CALIBRATE_COLORS = bool(_opt("calibrate_colors", True))        # ranglarni input bilan moslash
MATCH_REFERENCE = bool(_opt("match_reference_colors", False))  # reference bilan rang moslash
RGB_MAX = float(_opt("rgb_display_max", 0.30))                 # 0.30 = GEE thumbnail (0..3000) bilan bir xil
DISPLAY_GAMMA = float(_opt("rgb_display_gamma", 1.0))

_RGB_IDX = [3, 2, 1]  # B4, B3, B2


def _detect_prefix() -> str:
    """numpy_to_base64 'data:' prefiksi bilan qaytaradimi, shuni aniqlaydi."""
    for probe in (np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2, 3), np.float32)):
        try:
            out = numpy_to_base64(probe)
            if isinstance(out, str):
                return "data:image/png;base64," if out.startswith("data:") else ""
        except Exception:
            continue
    return ""


_B64_PREFIX = _detect_prefix()


# ───────────────────────── Yordamchi funksiyalar ─────────────────────────

def _ramp(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def _gaussian_blur(a: np.ndarray, sigma: float) -> np.ndarray:
    r = max(1, int(3 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    k /= k.sum()
    h, w = a.shape
    tmp = np.pad(a, ((0, 0), (r, r)), mode="reflect")
    out = np.zeros_like(a, dtype=np.float32)
    for i, wt in enumerate(k):
        out += wt * tmp[:, i:i + w]
    tmp = np.pad(out, ((r, r), (0, 0)), mode="reflect")
    res = np.zeros_like(a, dtype=np.float32)
    for i, wt in enumerate(k):
        res += wt * tmp[i:i + h, :]
    return res


def _estimate_cloud_mask(s2: np.ndarray) -> np.ndarray:
    """
    Oddiy (taxminiy) bulut maskasi: yorqin va spektral jihatdan 'oq' pikseller.
    s2: (13, H, W) reflectance [0..1]. Qaytaradi: (H, W) yumshoq maska [0..1].
    """
    vis = s2[_RGB_IDX]
    bright = vis.mean(axis=0)
    spread = (vis.max(axis=0) - vis.min(axis=0)) / (bright + 1e-6)
    score = _ramp(bright, 0.12, 0.28) * (1.0 - _ramp(spread, 0.25, 0.60))
    score = _gaussian_blur(score.astype(np.float32), sigma=4.0)
    return np.clip(score * 1.5, 0.0, 1.0)


def _prepare_cloud_mask(binary: np.ndarray, dilate_px: int = 5, feather: float = 2.0) -> np.ndarray:
    """Dilate and feather the binary cloud mask to cover cloud edges and shadows."""
    img = Image.fromarray((np.clip(binary, 0, 1) * 255).astype(np.uint8))
    img = img.filter(ImageFilter.MaxFilter(2 * dilate_px + 1))
    m = np.asarray(img, dtype=np.float32) / 255.0
    return np.clip(_gaussian_blur(m, feather), 0.0, 1.0)


def _calibrate_to_input(pred: np.ndarray, inp: np.ndarray, cloud: np.ndarray) -> np.ndarray:
    """Calibrate prediction color distribution using clear-sky reference pixels."""
    clear = cloud < 0.1
    if clear.mean() < 0.05:
        return pred
    out = pred.copy()
    for c in range(3):
        p, r = pred[c][clear], inp[c][clear]
        gain = float(np.clip(r.std() / (p.std() + 1e-6), 0.8, 1.5))
        shift = float(r.mean() - gain * p.mean())
        out[c] = pred[c] * gain + shift
    return np.clip(out, 0.0, 1.0)


def _match_histogram(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Kanal bo'yicha quantile moslash (3, H, W)."""
    out = np.empty_like(src)
    for c in range(src.shape[0]):
        s = src[c].ravel()
        r = np.sort(ref[c].ravel())
        order = np.argsort(s)
        q = np.empty_like(s)
        q[order] = np.interp(
            np.linspace(0, 1, s.size), np.linspace(0, 1, r.size), r
        )
        out[c] = q.reshape(src[c].shape)
    return out


def _render(rgb_refl: np.ndarray, sharpen: bool) -> Image.Image:
    """(3, H, W) reflectance -> kattalashtirilgan, tiniq RGB PIL rasm."""
    img = np.clip(rgb_refl / RGB_MAX, 0.0, 1.0)
    if DISPLAY_GAMMA != 1.0:
        img = img ** (1.0 / DISPLAY_GAMMA)
    _, h, w = img.shape
    size = (w * UPSCALE, h * UPSCALE)
    chans = [
        np.asarray(
            Image.fromarray(np.ascontiguousarray(img[c], dtype=np.float32)).resize(
                size, Image.Resampling.LANCZOS
            )
        )
        for c in range(3)
    ]
    up = np.clip(np.stack(chans, axis=-1), 0.0, 1.0)
    pil = Image.fromarray((up * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    if sharpen:
        pil = pil.filter(
            ImageFilter.UnsharpMask(radius=0.6 * UPSCALE, percent=SHARPEN_PERCENT, threshold=2)
        )
    return pil


def _to_b64(pil: Image.Image) -> str:
    buf = io.BytesIO()
    pil.save(buf, format="PNG", compress_level=1)   # 10x faster than optimize=True, ~same size
    return _B64_PREFIX + base64.b64encode(buf.getvalue()).decode("ascii")


# ───────────────────────── DEMO baseline (без весов) ─────────────────────────

def _inpaint_fill(img: np.ndarray, mask: np.ndarray, iterations: int = 40) -> np.ndarray:
    """Iterative masked diffusion fill for (3, H, W) RGB — fallback when no
    reference image exists (upload path). Cloudy pixels are filled by repeated
    neighbourhood averaging, a crude but dependency-free inpainting baseline."""
    filled = img.copy()
    hole = mask > 0.5
    if not hole.any():
        return filled
    for it in range(iterations):
        known = ~hole
        acc = np.zeros_like(filled)
        cnt = np.zeros((1, filled.shape[1], filled.shape[2]), dtype=np.float32)
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            shifted = np.roll(filled, (dy, dx), axis=(1, 2))
            valid = np.roll(known.astype(np.float32), (dy, dx), axis=(1, 2))
            acc += shifted * valid
            cnt += valid
        fill_now = hole & (cnt[0] > 0)
        if not fill_now.any():
            break
        for c in range(3):
            filled[c][fill_now] = (acc[c][fill_now] / cnt[0][fill_now])
        hole = ~(np.isfinite(filled[0]) & known)
        if it % 10 == 9:  # light smoothing pass to stabilise
            filled[:, 1:-1, :] = 0.5 * filled[:, 1:-1, :] + 0.25 * (
                filled[:, :-2, :] + filled[:, 2:, :])
    return np.clip(filled, 0.0, 1.0)


def _baseline_reconstruct(
    cloudy_s2: np.ndarray,
    prior: Optional[np.ndarray],
    cloud: np.ndarray,
) -> np.ndarray:
    """Classical temporal baseline: fill cloudy pixels from the last clear
    acquisition (never the displayed reference); inpaint spatially without one."""
    inp = cloudy_s2[_RGB_IDX].astype(np.float32)
    if prior is not None:
        ref = prior[_RGB_IDX].astype(np.float32)
        m = np.clip(cloud, 0.0, 1.0)[None, :, :]
        return m * ref + (1.0 - m) * inp
    return _inpaint_fill(inp, cloud)


# ───────────────────────── 13-band predict (NDVI series) ─────────────────────────

def predict_reflectance(
    combined_15ch: np.ndarray,
    prior: Optional[np.ndarray] = None,
    cloud_mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, str]:
    """Return a full 13-band cloud-free reflectance estimate and the mode used.

    Neural mode when weights are loaded; otherwise the temporal-interpolation
    baseline extended to all 13 bands (last-clear fill + spatial inpainting).
    """
    cloudy_s2 = np.nan_to_num(combined_15ch[2:], nan=0.0)
    if cloud_mask is not None and cloud_mask.shape == cloudy_s2.shape[1:]:
        cloud = _prepare_cloud_mask(cloud_mask)
    else:
        cloud = _estimate_cloud_mask(cloudy_s2)

    if MODEL_AVAILABLE:
        return _infer(combined_15ch, prior), "neural"

    if prior is not None:
        m = np.clip(cloud, 0.0, 1.0)[None, :, :]
        pred = m * prior.astype(np.float32) + (1.0 - m) * cloudy_s2.astype(np.float32)
        return pred, "demo_baseline"
    # No prior image: inpaint each band independently.
    pred = np.empty_like(cloudy_s2, dtype=np.float32)
    for c in range(cloudy_s2.shape[0]):
        pred[c] = _inpaint_fill(cloudy_s2[c:c + 1].astype(np.float32), cloud)[0]
    return pred, "demo_baseline"


def mean_ndvi(reflectance_13: np.ndarray, cloud: Optional[np.ndarray] = None) -> float:
    """Scene-mean NDVI from bands B8 (idx 7) and B4 (idx 3)."""
    b8, b4 = reflectance_13[7], reflectance_13[3]
    denom = (b8 + b4)
    ndvi = np.where(denom > 1e-4, (b8 - b4) / np.where(denom > 1e-4, denom, 1.0), np.nan)
    if cloud is not None:
        clear = cloud < 0.6
        vals = ndvi[clear]
    else:
        vals = ndvi.ravel()
    vals = vals[np.isfinite(vals)]
    return round(float(vals.mean()), 4) if vals.size else None

def run_cloud_removal(
    combined_15ch: np.ndarray,
    reference: Optional[np.ndarray] = None,
    cloud_mask: Optional[np.ndarray] = None,
    prior: Optional[np.ndarray] = None,
    radar: Optional[np.ndarray] = None,
) -> dict:
    # Tiles at scene edges can contain NaN from masked GEE pixels; the model
    # and the PNG renderer both choke on them.
    combined_15ch = np.nan_to_num(combined_15ch, nan=0.0)
    cloudy_s2 = combined_15ch[2:]                               # (13, H, W)
    inp_rgb = cloudy_s2[_RGB_IDX].astype(np.float32)            # (3, H, W)

    if cloud_mask is not None and cloud_mask.shape == inp_rgb.shape[1:]:
        cloud = _prepare_cloud_mask(cloud_mask)
        logger.info("Using GEE cloud mask, fraction: %.3f", float(cloud.mean()))
    else:
        cloud = _estimate_cloud_mask(cloudy_s2)
        logger.info("Using estimated cloud mask, fraction: %.3f", float(cloud.mean()))

    if MODEL_AVAILABLE:
        clear = _infer(combined_15ch, prior)
        out_rgb = clear[_RGB_IDX].astype(np.float32)
        mode = "neural"
    else:
        out_rgb = _baseline_reconstruct(cloudy_s2, prior, cloud)
        mode = "demo_baseline"

    # v5 was evaluated on its raw output: show exactly that.
    # The steps below only repair the older single-date model, and leak cloud edges back in.
    raw_output = MODEL_AVAILABLE and prior is not None and _model_in_ch > settings.model_in_ch

    # 1) Ranglarni bulutsiz joylardagi asl ranglarga moslash (xira/bej tusni yo'qotadi)
    if CALIBRATE_COLORS and not raw_output:
        out_rgb = _calibrate_to_input(out_rgb, inp_rgb, cloud)

    # 2) Ixtiyoriy: bulutsiz reference bilan rang moslash
    if MATCH_REFERENCE and not raw_output and reference is not None:
        out_rgb = np.clip(_match_histogram(out_rgb, reference[_RGB_IDX]), 0.0, 1.0)

    # 3) Bulutsiz piksellarni asl inputdan qaytarish (eng katta tiniqlik shu yerdan)
    if KEEP_CLEAR_PIXELS and not raw_output:
        m = cloud[None, :, :]
        out_rgb = m * out_rgb + (1.0 - m) * inp_rgb

    result = {
        'cloudy_b64':  _to_b64(_render(inp_rgb, sharpen=False)),
        'cleaned_b64': _to_b64(_render(out_rgb, sharpen=not raw_output)),
        'sar_rgb':     to_sar_rgb(combined_15ch[:2]),
        'reference_b64': None,
        'prior_b64': None if prior is None else _to_b64(_render(np.nan_to_num(prior)[_RGB_IDX], sharpen=False)),
        'mode': mode,
        'vegetation_b64': None, 'vegetation': None, 'water_b64': None, 'water': None,
    }
    if MODEL_AVAILABLE:     # the fallback baseline restores colours only, not the bands NDVI needs
        # The network stays close to the last clear image even under a clear sky, so the plant map takes
        # today's pixels wherever they are safely away from cloud.
        near_cloud = _prepare_cloud_mask(cloud, dilate_px=25)[None]
        image, result['vegetation'] = vegetation(near_cloud * clear + (1 - near_cloud) * cloudy_s2, prior)
        result['vegetation_b64'] = _to_b64(image)
    image, result['water'] = water(radar, _render(out_rgb, sharpen=False))
    if image is not None:
        result['water_b64'] = _to_b64(image)
    if reference is not None:
        result['reference_b64'] = _to_b64(_render(reference[_RGB_IDX], sharpen=False))
    return result