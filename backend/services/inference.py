import logging
import numpy as np
import torch
from config import settings
from models.unet import UNetAttention
from utils.image_utils import to_rgb

logger = logging.getLogger(__name__)

_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
_model  = UNetAttention(
    in_ch  = settings.model_in_ch,
    out_ch = settings.model_out_ch
).to(_device)

_model.load_state_dict(
    torch.load(settings.model_weights_path, map_location=_device),
    strict=False
)
_model.eval()

logger.info(f"Model loaded → device: {_device}")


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
        'cleaned_rgb': to_rgb(pred)
    }