"""
setup.py - Pretraining Konfiguratsiyasi va Global Sozlamalar
SEN12MS-CR-TS (asiaWest + asiaEast) datasetlari uchun pretraining muhiti.
"""

import os
import torch

# ── 1. Device (GPU / CPU) ───────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[*] Pretraining Qurilmasi (Device): {device}")
if torch.cuda.is_available():
    print(f"[*] GPU Model: {torch.cuda.get_device_name(0)}")
    print(f"[*] Mavjud GPU VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")

# ── 2. Loyiha papkalari ─────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

# Natijalar va batchlar saqlanadigan joylar
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
PATCH_SAVE_DIR = os.path.join(OUTPUT_DIR, "pretrain_patches")
MODEL_SAVE_DIR = os.path.join(OUTPUT_DIR, "models")
VIS_SAVE_DIR = os.path.join(OUTPUT_DIR, "visualizations")

for p in [OUTPUT_DIR, PATCH_SAVE_DIR, MODEL_SAVE_DIR, VIS_SAVE_DIR]:
    os.makedirs(p, exist_ok=True)

# ── 3. SEN12MS-CR-TS Dataset Manzillari ─────────────────────────────────────
# GPU kompyuteringizdagi asiaWest va asiaEast papkalari manzillarini kiriting.
# Agar Windows bo'lsa: r"D:\dataset\SEN12MS-CR-TS\asiaWest", r"D:\dataset\SEN12MS-CR-TS\asiaEast"
# Agar Linux/Mac bo'lsa: "/path/to/asiaWest", "/path/to/asiaEast"
DEFAULT_DATASET_DIRS = [
    r"D:\voris_information\project_cloud_removal\input_data\asiaWest",
    r"D:\voris_information\project_cloud_removal\input_data\asiaEast",
    # Agar bitta umumiy papkada bo'lsa:
    # r"D:\voris_information\project_cloud_removal\input_data\SEN12MS-CR-TS",
]

# ── 4. Patch Ekstraktsiya Giperparametrlari ──────────────────────────────────
PATCH_SIZE = 256
BATCH_SIZE_PATCH = 32           # Har bir .npy batch faylidagi patchlar soni
MIN_CLOUD_FRAC = 0.05           # Kamida 5% bulut bo'lsin (o'rganish uchun foydali)
MAX_CLOUD_FRAC = 0.85           # 85% dan ortiq qalin bulutlar tashlab yuboriladi
MIN_VALID_PIXEL_RATIO = 0.95    # Kamida 95% piksel to'g'ri qiymatga ega bo'lishi kerak
SAVE_DTYPE = 'float16'          # 'float16' xotirani 2x tejaydi (yoki 'float32')

# Sentinel-2 Band 10 (Cirrus) chegara qiymatlari (0-1 normalizatsiya qilingan holatda)
CIRRUS_THRESHOLD = 0.012        # Band 10 cirrus reflektans chegarasi
OPTICAL_DELTA_THRESHOLD = 0.07  # Cloudy va Clear orasidagi RGB yorqinlik farqi

# ── 5. Model va O'qitish (Pretraining) Giperparametrlari ────────────────────
IN_CHANNELS = 15                # 2 SAR (VV, VH) + 13 Sentinel-2 optik bandlar
OUT_CHANNELS = 13               # 13 Sentinel-2 toza optik bandlar
TRAIN_BATCH_SIZE = 8            # GPU xotirasiga qarab 8, 16 yoki 32 qilsa bo'ladi
LEARNING_RATE = 5e-5            # Barqaror konvergentsiya uchun (5e-5 tavsiya etiladi)
WEIGHT_DECAY = 1e-4
EPOCHS = 25
GRAD_CLIP = 0.5                 # Gradient portlashini oldini olish uchun clip
VAL_SPLIT_RATIO = 0.15          # 15% validatsiya, 85% o'qitish (scene darajasida)

# Checkpoint nomlari
BEST_MODEL_NAME = "best_pretrained_sen12ms_model.pth"
CHECKPOINT_NAME = "pretrain_checkpoint.pth"

BEST_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, BEST_MODEL_NAME)
CHECKPOINT_PATH = os.path.join(MODEL_SAVE_DIR, CHECKPOINT_NAME)
