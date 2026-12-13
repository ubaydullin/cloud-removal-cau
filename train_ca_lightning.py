# -*- coding: utf-8 -*-
"""END-TO-END CA training for Lightning AI / any GPU box.

Phases (each resumable — rerun the script, completed work is skipped):
  1. Earth Engine auth (one-time: open printed URL, paste the code)
  2. Export 15 CA tiles (cloudy 15-band / cloudless 13-band / cloudmask)
  3. Patches: stride-128, float16 batches of 8, grouped by tile + manifest
  4. Train Attention U-Net 15->13, 150 epochs, early stopping 25, best by val

Usage:  python -u train_ca_lightning.py
"""
import os
import sys
import time
import glob
import json
import io
import random
import shutil

REPO = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(REPO, 'output_data', 'gee_fine_tuning_data')
PATCH_DIR = os.path.join(REPO, 'output_data', 'gee_fine_tuning_patches')
BEST_OUT = os.path.join(REPO, 'src_fine_tuning', 'output', 'best_lightning.pth')
EE_PROJECT = 'eighth-epsilon-425604-s4'

EPOCHS, PATIENCE = int(os.environ.get('CA_EPOCHS', 150)), int(os.environ.get('CA_PATIENCE', 25))

CELLS = [
    ('UZ_fergana_high',    70.95, 40.45, ('2025-03-01', '2025-05-31')),
    ('UZ_syrdarya_medium', 68.60, 40.90, ('2025-03-01', '2025-05-31')),
    ('UZ_khorezm_low',     60.35, 41.90, ('2025-04-01', '2025-06-30')),
    ('UZ_bukhara_medium',  64.42, 39.77, ('2025-03-01', '2025-05-31')),
    ('UZ_samarkand_high',  66.95, 39.65, ('2025-04-01', '2025-06-30')),
    ('UZ_karshi_low',      65.85, 38.86, ('2025-03-15', '2025-05-31')),
    ('KZ_turkestan_medium', 68.25, 43.60, ('2025-04-01', '2025-06-30')),
    ('KZ_taraz_high',       71.30, 43.15, ('2025-03-15', '2025-05-31')),
    ('KZ_almaty_low',       76.85, 43.98, ('2025-04-01', '2025-06-30')),
    ('KG_osh_high',        72.80, 40.55, ('2025-03-15', '2025-05-31')),
    ('KG_chuy_medium',     74.60, 42.90, ('2025-04-01', '2025-06-30')),
    ('TJ_khujand_high',    69.60, 40.28, ('2025-03-15', '2025-05-31')),
    ('TJ_bokhtar_medium',  68.30, 37.50, ('2025-03-01', '2025-05-15')),
    ('TM_dashoguz_medium', 59.65, 41.85, ('2025-04-01', '2025-06-15')),
    ('TM_mary_low',        61.85, 37.55, ('2025-03-15', '2025-05-31')),
]


# ────────────────────────── phase 1: EE auth ──────────────────────────
def ee_init():
    import ee
    try:
        ee.Initialize(project=EE_PROJECT)
        print('EE ready (existing credentials)', flush=True)
        return
    except Exception:
        pass
    print('\n' + '=' * 70)
    print('НУЖНА АВТОРИЗАЦИЯ EARTH ENGINE. Сейчас откроется ссылка —')
    print('открой её в браузере, войди под ' + 'ubayakbar760@gmail.com' + ',')
    print('и вставь код обратно в терминал (CLI сделает всё сам).')
    print('=' * 70, flush=True)
    import subprocess
    subprocess.call(['earthengine', 'authenticate'])
    ee.Initialize(project=EE_PROJECT)
    print('EE ready', flush=True)


# ────────────────────────── phase 2: export ──────────────────────────
SIDE_KM, MAX_CLOUD, REF_MAX_CLOUD = 5, 85, 10
S2_BANDS = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B10', 'B11', 'B12']
S2_SOURCE = [b for b in S2_BANDS if b != 'B10']


def export_tiles():
    import ee
    import requests
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    os.makedirs(DATA_DIR, exist_ok=True)

    def region(lon, lat):
        return ee.Geometry.Point([lon, lat]).buffer(SIDE_KM * 500).bounds()

    def utm(lon, lat):
        return 'EPSG:%d' % ((32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1)

    def download(image, reg, path, attempts=5):
        for attempt in range(attempts):
            try:
                url = image.getDownloadURL({'region': reg, 'format': 'NPY', 'dimensions': '500x500'})
                resp = requests.get(url, timeout=300)
                if resp.status_code in (429, 500, 503):
                    print('  HTTP', resp.status_code, '- wait 30s (attempt', attempt + 1, ')', flush=True)
                    time.sleep(30)
                    continue
                resp.raise_for_status()
                arr = np.load(io.BytesIO(resp.content), allow_pickle=True)
                bands = [np.nan_to_num(arr[n], nan=0.0).astype(np.float32) for n in arr.dtype.names]
                stack = np.stack(bands)
                h, w = stack.shape[1:]
                with rasterio.open(path, 'w', driver='GTiff', height=h, width=w, count=stack.shape[0],
                                   dtype='float32', crs='EPSG:4326', transform=from_origin(0, h * 10, 10, 10)) as dst:
                    dst.write(stack)
                print('  saved', os.path.basename(path), stack.shape, flush=True)
                return
            except Exception as e:
                print('  attempt', attempt + 1, 'failed:', str(e)[:100], flush=True)
                time.sleep(30)
        raise RuntimeError('download failed: ' + path)

    def cloud_fraction(image, reg):
        idx = image.get('system:index')
        prob = ee.Image(ee.ImageCollection('COPERNICUS/S2_CLOUD_PROBABILITY')
                        .filter(ee.Filter.eq('system:index', idx)).first()).select('probability')
        mask = prob.gte(60)
        return mask.reduceNeighborhood(ee.Reducer.mean(), ee.Kernel.square(25)).rename('cloud_fraction')

    for name, lon, lat, (d0, d1) in CELLS:
        missing = [s for s in ('cloudy_patch_' + name + '_15band.tif',
                               'cloudless_patch_' + name + '_13band.tif',
                               'cloudmask_patch_' + name + '_1band.tif')
                   if not os.path.exists(os.path.join(DATA_DIR, s))]
        if not missing:
            print(name, '- complete, skipping', flush=True)
            continue
        print(name, '- missing', len(missing), flush=True)
        reg, crs = region(lon, lat), utm(lon, lat)
        s2col = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(reg).filterDate(d0, d1)
                 .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', MAX_CLOUD))
                 .filter(ee.Filter.gte('CLOUDY_PIXEL_PERCENTAGE', 30))
                 .sort('CLOUDY_PIXEL_PERCENTAGE', False))
        cloudy = ee.Image(s2col.first())
        cdate = ee.Date(cloudy.get('system:time_start'))
        ref = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(reg)
               .filterDate(cdate.advance(-20, 'day'), cdate.advance(20, 'day'))
               .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', REF_MAX_CLOUD))
               .sort('CLOUDY_PIXEL_PERCENTAGE').first())
        win = 3
        s1col = (ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(reg)
                 .filterDate(cdate.advance(-win, 'day'), cdate.advance(win, 'day'))
                 .filter(ee.Filter.eq('instrumentMode', 'IW'))
                 .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
                 .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH')))
        s1 = s1col.first().select(['VV', 'VH']).resample('bilinear')
        cloudy15 = (s1.addBands(cloudy.select(S2_SOURCE[:10]))
                    .addBands(ee.Image.constant(0).rename('B10'))
                    .addBands(cloudy.select(S2_SOURCE[10:])).reproject(crs=crs, scale=10))
        ref13 = (ref.select(S2_SOURCE[:10]).addBands(ee.Image.constant(0).rename('B10'))
                 .addBands(ref.select(S2_SOURCE[10:])).reproject(crs=crs, scale=10))
        cf = cloud_fraction(cloudy, reg).reproject(crs=crs, scale=10)
        for img, fn in ((cloudy15, 'cloudy_patch_' + name + '_15band.tif'),
                        (ref13, 'cloudless_patch_' + name + '_13band.tif'),
                        (cf, 'cloudmask_patch_' + name + '_1band.tif')):
            if fn in missing:
                download(img, reg, os.path.join(DATA_DIR, fn))
    print('EXPORT DONE', flush=True)


# ────────────────────────── phase 3: patches ──────────────────────────
def make_patches():
    import numpy as np
    import rasterio
    from collections import defaultdict

    os.makedirs(PATCH_DIR, exist_ok=True)
    tifs = glob.glob(os.path.join(DATA_DIR, 'cloudy_patch_*_15band.tif'))
    print('cloudy tifs found:', len(tifs), flush=True)
    assert tifs, 'no tiles exported'

    tiles = {}
    for cp in sorted(tifs):
        name = os.path.basename(cp).replace('cloudy_patch_', '').replace('_15band.tif', '')
        lp = cp.replace('cloudy_patch_', 'cloudless_patch_').replace('_15band.tif', '_13band.tif')
        mp = cp.replace('cloudy_patch_', 'cloudmask_patch_').replace('_15band.tif', '_1band.tif')
        if not (os.path.exists(lp) and os.path.exists(mp)):
            print('  skip (incomplete triplet):', name)
            continue
        with rasterio.open(cp) as src:
            cloudy = src.read().astype(np.float32)
        with rasterio.open(lp) as src:
            cloudless = src.read().astype(np.float32)
        with rasterio.open(mp) as src:
            cm = src.read()[0]
        s1 = np.clip(np.nan_to_num(cloudy[:2], nan=-35.0), -35, 5)
        s1 = (s1 + 35.0) / 40.0
        s2 = np.clip(np.nan_to_num(cloudy[2:], nan=0.0), 0, 10000) / 10000.0
        tiles[name] = {'cloudy': np.vstack([s1, s2]).astype(np.float32),
                       'cloudless': np.clip(np.nan_to_num(cloudless, nan=0.0), 0, 10000) / 10000.0,
                       'cloudmask': np.clip(np.nan_to_num(cm, nan=0.0), 0, 1).astype(np.float32)}
    print('tiles with full triplet:', len(tiles), flush=True)

    allp = []
    for name, d in tiles.items():
        cm = d['cloudmask']
        h, w = cm.shape
        made = 0
        positions = sorted(set(list(range(0, h - 256 + 1, 128)) + [max(0, h - 256)]))
        for y in positions:
            for x in positions:
                cc = d['cloudy'][:, y:y + 256, x:x + 256]
                cl = d['cloudless'][:, y:y + 256, x:x + 256]
                mk = d['cloudmask'][y:y + 256, x:x + 256][None]
                if cc.shape[1] != 256 or cc.shape[2] != 256:
                    continue
                if np.isnan(cc).any() or np.isnan(cl).any():
                    continue
                frac = float(mk.mean())
                if frac < 0.03 or frac > 0.97:
                    continue
                if np.all(cc == 0):
                    continue
                allp.append((name, cc, cl, mk))
                made += 1
        print(f'  {name}: {made} patches', flush=True)
    print('TOTAL BASE PATCHES:', len(allp), flush=True)

    # 8x geometric augmentation (rot90 k + flips) like the local inflated set
    random.seed(42)
    np.random.seed(42)
    final = []
    for nm, cc, cl, mk in allp:
        for k in range(4):
            a = np.rot90(cc, k, axes=(1, 2))
            b = np.rot90(cl, k, axes=(1, 2))
            m = np.rot90(mk, k, axes=(1, 2))
            final.append((nm, np.ascontiguousarray(a), np.ascontiguousarray(b), np.ascontiguousarray(m)))
            a2 = a[:, :, ::-1]
            b2 = b[:, :, ::-1]
            m2 = m[:, :, ::-1]
            final.append((nm, np.ascontiguousarray(a2), np.ascontiguousarray(b2), np.ascontiguousarray(m2)))
    random.shuffle(final)
    print('TOTAL PATCHES (with 8x augmentation):', len(final), flush=True)
    allp = final

    batch_num = 0
    buf_c, buf_l, buf_m = [], [], []
    manifest = {}

    def flush(cell_name):
        nonlocal batch_num, buf_c, buf_l, buf_m
        if not buf_c:
            return
        for suffix, arr in (('cloudy', np.stack(buf_c)), ('cloudless', np.stack(buf_l)), ('cloudmask', np.stack(buf_m))):
            np.save(os.path.join(PATCH_DIR, f'{suffix}_batch_{batch_num:03d}.npy'), arr.astype(np.float16))
        manifest[str(batch_num)] = cell_name
        batch_num += 1
        buf_c, buf_l, buf_m = [], [], []

    by_tile = defaultdict(list)
    for nm, cc, cl, mk in allp:
        by_tile[nm].append((cc, cl, mk))
    for nm in sorted(by_tile):
        for cc, cl, mk in by_tile[nm]:
            buf_c.append(cc)
            buf_l.append(cl)
            buf_m.append(mk)
            if len(buf_c) >= 8:
                flush(nm)
        flush(nm)
    json.dump(manifest, open(os.path.join(PATCH_DIR, 'manifest.json'), 'w'))
    print('BATCHES SAVED:', batch_num, flush=True)


# ────────────────────────── phase 4: train ──────────────────────────
def train():
    import torch
    sys.path.insert(0, os.path.join(REPO, 'src_fine_tuning'))

    import generate_patches
    generate_patches.SAVE_PATH = PATCH_DIR
    from model import model          # noqa: E402  (Attention U-Net on setup.device)
    from setup import device         # noqa: E402
    from loss import criterion, optimizer, scheduler  # noqa: E402
    import split_data                # noqa: E402
    train_loader, test_loader = split_data.train_loader, split_data.test_loader
    print(f'Device: {device} | Train batches: {len(train_loader)} | Val batches: {len(test_loader)}', flush=True)

    v3 = os.path.join(REPO, 'backend', 'weights', 'finetuned_uzbekistan_v_final_changed_loss.pth')
    resume = os.path.join(REPO, 'output_data', 'best_lightning_resume.pth')
    # continue from previous run's best if it was backed up to Drive (Colab VMs are ephemeral)
    DRIVE_BEST = '/content/drive/MyDrive/cloud_removal_ca/checkpoints/best_lightning.pth'
    src = None
    if os.path.exists(DRIVE_BEST):
        src = DRIVE_BEST
        tag = 'resume from Drive best_lightning'
    elif os.path.exists(v3):
        src = v3
        tag = 'v3'
    if src:
        miss, unexp = model.load_state_dict(torch.load(src, map_location=device), strict=False)
        print(f'{tag} loaded: missing={len(miss)} unexpected={len(unexp)}', flush=True)
    else:
        print('!! no weights found — training from scratch', flush=True)

    os.makedirs(os.path.dirname(BEST_OUT), exist_ok=True)
    best_val, wait, T0 = float('inf'), 0, time.time()
    for epoch in range(1, EPOCHS + 1):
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

        try:
            scheduler.step()
        except TypeError:
            scheduler.step(va)

        if va < best_val:
            best_val, wait = va, 0
            torch.save(model.state_dict(), BEST_OUT)
            # keep a copy on Drive when running on Colab (VM is ephemeral)
            DRIVE_CKPT = '/content/drive/MyDrive/cloud_removal_ca/checkpoints'
            if os.path.isdir(DRIVE_CKPT):
                try:
                    shutil.copy(BEST_OUT, os.path.join(DRIVE_CKPT, 'best_lightning.pth'))
                    print('  copied to Drive', flush=True)
                except Exception as e:
                    print('  drive copy failed:', str(e)[:80], flush=True)
        else:
            wait += 1
        print(f'Epoch [{epoch:03d}/{EPOCHS}] Train: {tr:.4f} | Val: {va:.4f} | '
              f'Best: {best_val:.4f} | wait {wait} | total {(time.time() - T0) / 60:.0f}min', flush=True)
        if wait >= PATIENCE:
            print('Early stopping', flush=True)
            break

    print('TRAINING DONE — best val:', round(best_val, 4), flush=True)
    print('best weights:', BEST_OUT, flush=True)


if __name__ == '__main__':
    ee_init()
    export_tiles()
    make_patches()
    train()
