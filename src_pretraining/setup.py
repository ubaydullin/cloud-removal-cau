import os
import torch

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    print(f"[*] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[*] VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
else:
    print(f"[*] Device: {device}")

# Project directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

OUTPUT_DIR = os.path.join(BASE_DIR, "output")
PATCH_SAVE_DIR = os.path.join(OUTPUT_DIR, "pretrain_patches")
MODEL_SAVE_DIR = os.path.join(OUTPUT_DIR, "models")
VIS_SAVE_DIR = os.path.join(OUTPUT_DIR, "visualizations")

for p in [OUTPUT_DIR, PATCH_SAVE_DIR, MODEL_SAVE_DIR, VIS_SAVE_DIR]:
    os.makedirs(p, exist_ok=True)

# Default dataset search directories
DEFAULT_DATASET_DIRS = [
    os.getenv("ASIA_WEST_DIR", "data/asiaWest"),
    os.getenv("ASIA_EAST_DIR", "data/asiaEast"),
]

# Patch extraction parameters
PATCH_SIZE = 256
BATCH_SIZE_PATCH = 32
MIN_CLOUD_FRAC = 0.05
MAX_CLOUD_FRAC = 0.85
MIN_VALID_PIXEL_RATIO = 0.95
SAVE_DTYPE = 'float16'

CIRRUS_THRESHOLD = 0.012
OPTICAL_DELTA_THRESHOLD = 0.07

# Training hyperparameters
IN_CHANNELS = 15
OUT_CHANNELS = 13
TRAIN_BATCH_SIZE = 8
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 1e-4
EPOCHS = 25
GRAD_CLIP = 0.5
VAL_SPLIT_RATIO = 0.15

BEST_MODEL_NAME = "best_pretrained_sen12ms_model.pth"
CHECKPOINT_NAME = "pretrain_checkpoint.pth"

BEST_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, BEST_MODEL_NAME)
CHECKPOINT_PATH = os.path.join(MODEL_SAVE_DIR, CHECKPOINT_NAME)
