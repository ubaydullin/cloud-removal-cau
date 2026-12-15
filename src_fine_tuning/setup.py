import os
import torch

device = torch.device('cuda' if torch.cuda.is_available() else
                      'mps' if torch.backends.mps.is_available() else 'cpu')
print(f"Device: {device}")

dataset_path_fine_tuning = os.getenv(
    "DATASET_PATH_FINE_TUNING",
    "data/cloud_removal_fine_tuning_dataset"
)

if os.path.exists(dataset_path_fine_tuning):
    files = sorted(os.listdir(dataset_path_fine_tuning))
    print(f"Total dataset files: {len(files)}")
