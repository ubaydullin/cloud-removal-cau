# all necessary libraries
import os
import torch


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# load dataset for fine-tuning
dataset_path_fine_tuning = r"D:\voris_information\project_cloud_removal\input_data\cloud_removal_fine_tuning_dataset"
files = sorted(os.listdir(dataset_path_fine_tuning))
print(f"All files: {len(files)}")
for f in files:
  print(f" {f}")
