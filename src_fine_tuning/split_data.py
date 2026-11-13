import json
import random
from torch.utils.data import DataLoader
from generate_patches import SAVE_PATH
from dataset import LazyCloudDataset


# let's split data like train/test
with open(f'{SAVE_PATH}/manifest.json') as f:
    manifest = json.load(f)
 
unique_cells = sorted(set(manifest.values()))
random.seed(42)
random.shuffle(unique_cells)
 
n_test = max(1, round(len(unique_cells) * 0.2))
test_cells = set(unique_cells[:n_test])
train_cells = set(unique_cells[n_test:])
 
print(f"The number of cell: {len(unique_cells)}")
print(f"Train cell's ({len(train_cells)}): {sorted(train_cells)}")
print(f"Test cell's  ({len(test_cells)}): {sorted(test_cells)}")
 
 
def batch_num_to_paths(batch_num_str):
    n = int(batch_num_str)
    cf = f'{SAVE_PATH}/cloudy_batch_{n:03d}.npy'
    clf = f'{SAVE_PATH}/cloudless_batch_{n:03d}.npy'
    cmf = f'{SAVE_PATH}/cloudmask_batch_{n:03d}.npy'
    return cf, clf, cmf
 
 
X_train, y_train, m_train = [], [], []
X_test, y_test, m_test = [], [], []
 
for batch_num_str, cell_id in manifest.items():
    cf, clf, cmf = batch_num_to_paths(batch_num_str)
    if cell_id in test_cells:
        X_test.append(cf); y_test.append(clf); m_test.append(cmf)
    else:
        X_train.append(cf); y_train.append(clf); m_train.append(cmf)
def sort_together(a, b, c):
    if not a:
        return [], [], []
    triples = sorted(zip(a, b, c))
    a2, b2, c2 = zip(*triples)
    return list(a2), list(b2), list(c2)
 
X_train, y_train, m_train = sort_together(X_train, y_train, m_train)
X_test, y_test, m_test = sort_together(X_test, y_test, m_test)
 
train_dataset = LazyCloudDataset(X_train, y_train, m_train, augment=True, modality_dropout_prob=0.12)
test_dataset = LazyCloudDataset(X_test, y_test, m_test, augment=False)
 
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)
 
print(f"Train: {len(train_dataset)} patch")
print(f"Test: {len(test_dataset)} patch")