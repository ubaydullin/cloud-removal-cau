# -*- coding: utf-8 -*-
"""LOCAL TRAINING — Attention U-Net, 150 epochs (early stopping 25) on this machine.

Ожидает патчи в:  <repo>/output_data/gee_fine_tuning_patches/
  (cloudy_batch_NNN.npy, cloudless_batch_NNN.npy, cloudmask_batch_NNN.npy, manifest.json)
Веса v3:          <repo>/backend/weights/finetuned_uzbekistan_v_final_changed_loss.pth
Результат:        <repo>/src_fine_tuning/output/best_local.pth  (best по val loss)
"""
import os
import sys
import time
import shutil
import glob

REPO = os.path.dirname(os.path.abspath(__file__))
PATCHES = os.path.join(REPO, 'output_data', 'gee_fine_tuning_patches')
WEIGHTS_V3 = os.path.join(REPO, 'backend', 'weights', 'finetuned_uzbekistan_v_final_changed_loss.pth')
BEST_OUT = os.path.join(REPO, 'src_fine_tuning', 'output', 'best_local.pth')
EXPORT_DIR = os.path.join(REPO, 'local_export')

EPOCHS = 150
PATIENCE = 25

# --- 0. проверки ---
sys.path.insert(0, os.path.join(REPO, 'src_fine_tuning'))

import torch

print('torch', torch.__version__, '| threads:', torch.get_num_threads())

if not os.path.exists(PATCHES + '/manifest.json'):
    raise SystemExit(
        'Патчи не найдены: ' + PATCHES + '\n'
        'Скачайте папку patches из Drive (cloud_removal_ca/patches) и положите по этому пути.'
    )
n_batches = len(glob.glob(PATCHES + '/cloudy_batch_*.npy'))
print(f'patches: {n_batches} batches OK')

# --- 1. модель + веса v3 ---
from model import model  # noqa: E402
from setup import device  # noqa: E402
from loss import criterion, optimizer, scheduler  # noqa: E402
from split_data import train_loader, test_loader  # noqa: E402

sd = torch.load(WEIGHTS_V3, map_location=device)
missing, unexpected = model.load_state_dict(sd, strict=False)
print(f'v3 weights loaded: missing={len(missing)} unexpected={len(unexpected)}')
if len(missing) > 0:
    raise SystemExit('Чекпойнт не совпадает с архитектурой!')

# --- 2. тренировочный цикл (best по val loss, early stopping 25) ---
EPOCHS = 150
PATIENCE = 25
best_val = float('inf')
wait = 0
T_START = time.time()

os.makedirs(os.path.dirname(BEST_OUT), exist_ok=True)
os.makedirs(EXPORT_DIR, exist_ok=True)

for epoch in range(1, EPOCHS + 1):
    e_t0 = time.time()

    model.train()
    tr = 0.0
    for c, cl, cm in train_loader:
        c, cl, cm = c.to(device), cl.to(device), cm.to(device)
        optimizer.zero_grad()
        loss = criterion(model(c), cl, cm, c)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        tr += loss.item()
    tr /= max(1, len(train_loader))

    model.eval()
    va = 0.0
    with torch.no_grad():
        for c, cl, cm in test_loader:
            c, cl, cm = c.to(device), cl.to(device), cm.to(device)
            va += criterion(model(c), cl, cm, c).item()
    va /= max(1, len(test_loader))

    if va < best_val:
        best_val = va
        wait = 0
        torch.save(model.state_dict(), BEST_OUT)
    else:
        wait += 1

    elapsed = time.time() - T_START
    print(f'Epoch [{epoch:03d}/{EPOCHS}] Train: {tr:.4f} | Val: {va:.4f} | '
          f'Best: {best_val:.4f} | wait {wait} | epoch {time.time()-e_t0:.0f}s | '
          f'total {elapsed:.0f}s', flush=True)

    if wait >= PATIENCE:
        print('Early stopping — плато val loss', flush=True)
        break

# --- 3. результат: локально + копия для ручной загрузки куда нужно ---
shutil.copy(BEST_OUT, EXPORT_DIR + '/best_local.pth')
print('\nTRAINING DONE')
print('best val loss:', round(best_val, 4))
print('best weights :', BEST_OUT)
print('копия для переноса:', EXPORT_DIR + '/best_local.pth')
