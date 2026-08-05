import logging
from collections.abc import Mapping

import numpy as np
import torch
from config import settings
from models.unet import UNetAttention
from image_processing.image_utils import to_rgb, to_sar_rgb

logger = logging.getLogger(__name__)

_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
_model  = UNetAttention(
    in_ch  = settings.model_in_ch,
    out_ch = settings.model_out_ch
).to(_device)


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

    # DataParallel and torch.compile commonly add these prefixes.
    state_dict = dict(checkpoint)
    for prefix in ("module.", "_orig_mod."):
        if state_dict and all(key.startswith(prefix) for key in state_dict):
            state_dict = {
                key[len(prefix):]: value for key, value in state_dict.items()
            }
            logger.info("Removed '%s' prefix from checkpoint keys", prefix)

    return state_dict


def _load_model_weights() -> None:
    try:
        checkpoint = torch.load(
            settings.model_weights_path,
            map_location=_device,
            weights_only=True,
        )
        state_dict = _extract_state_dict(checkpoint)
        # Strict loading is intentional: a partly loaded model must never serve
        # predictions with random weights.
        _model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load a compatible {settings.model_in_ch}→"
            f"{settings.model_out_ch} model checkpoint from "
            f"'{settings.model_weights_path}': {exc}"
        ) from exc


_load_model_weights()
_model.eval()

logger.info(
    "Model loaded from %s → device: %s, channels: %s→%s",
    settings.model_weights_path,
    _device,
    settings.model_in_ch,
    settings.model_out_ch,
)


def run_cloud_removal(combined_15ch: np.ndarray) -> dict:
    tensor = (
        torch.tensor(combined_15ch, dtype=torch.float32)
             .unsqueeze(0)
             .to(_device)
    )

    with torch.no_grad():
        pred = _model(tensor).squeeze(0).cpu().numpy()

    cloudy_s2 = combined_15ch[2:]

    return {
        'cloudy_rgb':  to_rgb(cloudy_s2),
        'cleaned_rgb': to_rgb(pred),
        'sar_rgb':     to_sar_rgb(combined_15ch[:2]),
    }
