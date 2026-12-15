# -*- coding: utf-8 -*-
"""Central Asia corpus: Earth Engine export -> one .npz of 256x256 patches per scene.

    python src_fine_tuning/ca_data.py          # resumable: finished scenes are skipped

Scene  = one location, one cloudy date. `<location>__<season>` are the base scenes (2025) used by
every test table; `__<season>_b`, `_24a`, `_24b` are extra dates for train/validation only.
Arrays = cloudy (15: VV,VH,B1..B12) | prior (13, last clear S2 BEFORE the cloudy date)
         | target (13, clear S2 within +-20 days) | mask (1, local cloud fraction).
"""
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, 'output_data', 'ca_scenes')
KEY_PATH = os.environ.get('GEE_KEY_PATH', os.path.join(REPO, 'backend', 'credentials', 'service-account.json'))

# The 15 locations (and spring dates) of the v4 corpus.
LOCATIONS = {
    'UZ_fergana':   (70.95, 40.45, '2025-03-01', '2025-05-31'),
    'UZ_syrdarya':  (68.60, 40.90, '2025-03-01', '2025-05-31'),
    'UZ_khorezm':   (60.35, 41.90, '2025-04-01', '2025-06-30'),
    'UZ_bukhara':   (64.42, 39.77, '2025-03-01', '2025-05-31'),
    'UZ_samarkand': (66.95, 39.65, '2025-04-01', '2025-06-30'),
    'UZ_karshi':    (65.85, 38.86, '2025-03-15', '2025-05-31'),
    'KZ_turkestan': (68.25, 43.60, '2025-04-01', '2025-06-30'),
    'KZ_taraz':     (71.30, 43.15, '2025-03-15', '2025-05-31'),
    'KZ_almaty':    (76.85, 43.98, '2025-04-01', '2025-06-30'),
    'KG_osh':       (72.80, 40.55, '2025-03-15', '2025-05-31'),
    'KG_chuy':      (74.60, 42.90, '2025-04-01', '2025-06-30'),
    'TJ_khujand':   (69.60, 40.28, '2025-03-15', '2025-05-31'),
    'TJ_bokhtar':   (68.30, 37.50, '2025-03-01', '2025-05-15'),
    'TM_dashoguz':  (59.65, 41.85, '2025-04-01', '2025-06-15'),
    'TM_mary':      (61.85, 37.55, '2025-03-15', '2025-05-31'),
}
# Never used for training or model selection of ANY version: the external test set.
EXTERNAL = {
    'UZ_namangan':    (71.55, 41.02, '2025-03-01', '2025-05-31'),
    'UZ_termez':      (67.20, 37.35, '2025-03-01', '2025-05-31'),
    'KZ_shymkent':    (69.45, 42.40, '2025-03-15', '2025-05-31'),
    'KZ_kyzylorda':   (65.40, 44.90, '2025-04-01', '2025-06-30'),
    'KG_talas':       (72.20, 42.52, '2025-04-01', '2025-06-30'),
    'TJ_kulob':       (69.75, 37.85, '2025-03-01', '2025-05-15'),
    'TM_turkmenabat': (63.60, 39.05, '2025-03-15', '2025-05-31'),
}
AUTUMN = ('2025-09-01', '2025-11-30')
S2_SOURCE = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B11', 'B12']
PATCH, STARTS = 256, (0, 128, 244)      # 500 px scene -> 3x3 overlapping patches


def scenes():
    """(scene, lon, lat, start, end, rank): rank = position in the cloudiest-first list of dates."""
    for name, (lon, lat, d0, d1) in {**LOCATIONS, **EXTERNAL}.items():
        yield f'{name}__spring', lon, lat, d0, d1, 0
        yield f'{name}__autumn', lon, lat, *AUTUMN, 0
    for name, (lon, lat, d0, d1) in LOCATIONS.items():
        for season, dates in (('spring', (d0, d1)), ('autumn', AUTUMN)):
            last_year = [d.replace('2025', '2024') for d in dates]
            yield f'{name}__{season}_b', lon, lat, *dates, 2
            yield f'{name}__{season}_24a', lon, lat, *last_year, 0
            yield f'{name}__{season}_24b', lon, lat, *last_year, 2


def location(scene):
    return scene.split('__')[0]


def is_base(scene):
    return scene.endswith(('__spring', '__autumn'))


def ee_init():
    import ee
    if os.path.exists(KEY_PATH):
        ee.Initialize(ee.ServiceAccountCredentials(None, key_file=KEY_PATH))
    else:
        ee.Initialize(project=os.environ.get('GEE_PROJECT_ID'))


def _fetch(image, region, attempts=4):
    import requests
    for attempt in range(attempts):
        try:
            url = image.getDownloadURL({'region': region, 'format': 'NPY', 'dimensions': '500x500'})
            resp = requests.get(url, timeout=300)
            resp.raise_for_status()
            arr = np.load(io.BytesIO(resp.content), allow_pickle=False)
            return np.stack([np.nan_to_num(arr[n]).astype(np.float32) for n in arr.dtype.names])
        except Exception as exc:
            if attempt == attempts - 1:
                raise
            print('   retry:', str(exc)[:120], flush=True)
            time.sleep(10 * (attempt + 1))


def _s2(raw12):
    s2 = np.clip(raw12, 0, 10000) / 10000.0
    return np.insert(s2, 10, 0.0, axis=0)      # B10 does not exist in L2A


def export_scene(scene, lon, lat, d0, d1, rank):
    import ee
    region = ee.Geometry.Point([lon, lat]).buffer(2500).bounds()
    crs = 'EPSG:%d' % (32600 + int((lon + 180) // 6) + 1)
    day = 86400e3

    def s2_clear(start, end):
        return (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region)
                .filter(ee.Filter.contains('.geo', region)).filterDate(start, end)
                .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', 10)))

    def prob(img):
        return (ee.Image(ee.ImageCollection('COPERNICUS/S2_CLOUD_PROBABILITY')
                         .filter(ee.Filter.eq('system:index', img.get('system:index'))).first())
                .select('probability').gte(60))

    cloudy = ee.Image(ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region)
                      .filter(ee.Filter.contains('.geo', region)).filterDate(d0, d1)
                      .filter(ee.Filter.rangeContains('CLOUDY_PIXEL_PERCENTAGE', 30, 85))
                      .sort('CLOUDY_PIXEL_PERCENTAGE', False).toList(1, rank).get(0))
    t = cloudy.get('system:time_start').getInfo()
    near = s2_clear(t - 20 * day, t + 20 * day).filter(
        ee.Filter.Or(ee.Filter.lt('system:time_start', t - day), ee.Filter.gt('system:time_start', t + day)))
    target = ee.Image(near.sort('CLOUDY_PIXEL_PERCENTAGE').first())
    t_target = target.get('system:time_start').getInfo()
    # Causal prior: before the cloudy date, and not the target's own overpass
    # (neighbouring MGRS tiles repeat the same acquisition -> would leak the target).
    prior = ee.Image(s2_clear(t - 60 * day, t - day).filter(
        ee.Filter.Or(ee.Filter.lt('system:time_start', t_target - day),
                     ee.Filter.gt('system:time_start', t_target + day)))
        .sort('system:time_start', False).first())
    t_prior = prior.get('system:time_start').getInfo()

    def s1(window):
        return (ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(region)
                .filterDate(t - window * day, t + window * day)
                .filter(ee.Filter.eq('instrumentMode', 'IW'))
                .filter(ee.Filter.contains('.geo', region))
                .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
                .map(lambda i: i.set('gap', ee.Number(i.get('system:time_start')).subtract(t).abs())).sort('gap'))
    sar = ee.Image(ee.Algorithms.If(s1(6).size(), s1(6).first(), s1(12).first()))
    t_sar = sar.get('system:time_start').getInfo()

    grid = dict(crs=crs, scale=10)
    sar_a = _fetch(sar.select(['VV', 'VH']).resample('bilinear').reproject(**grid), region)
    opt = {k: _fetch(i.select(S2_SOURCE).reproject(**grid), region)
           for k, i in (('cloudy', cloudy), ('target', target), ('prior', prior))}
    mask = _fetch(prob(cloudy).reduceNeighborhood(ee.Reducer.mean(), ee.Kernel.square(25))
                  .rename('m').reproject(**grid), region)
    bad = _fetch(prob(target).rename('m').reproject(**grid), region)

    # Masked pixels come back as 0: keep only patches with valid data and a clear target.
    nodata = (sar_a == 0).any(0) | np.any([(a == 0).all(0) for a in opt.values()], axis=0)
    x15 = np.concatenate([(np.clip(sar_a, -35, 5) + 35) / 40, _s2(opt['cloudy'])])
    full = {'cloudy': x15, 'prior': _s2(opt['prior']), 'target': _s2(opt['target']), 'mask': np.clip(mask, 0, 1)}
    keep = []
    starts = STARTS if is_base(scene) else STARTS[::2]     # extra scenes: 4 patches, no overlap
    for y in starts:
        for x in starts:
            w = np.s_[y:y + PATCH, x:x + PATCH]
            if nodata[w].mean() < 0.02 and bad[0][w].mean() < 0.02 and mask[0][w].mean() >= 0.03:
                keep.append((y, x))
    date = lambda ms: time.strftime('%Y-%m-%d', time.gmtime(ms / 1000))
    meta = dict(scene=scene, lon=lon, lat=lat, cloudy=date(t), target=date(t_target), prior=date(t_prior),
                sar=date(t_sar), patches=len(keep), cloud=round(float(mask.mean()), 3),
                cloudy_id=cloudy.get('system:index').getInfo(), target_id=target.get('system:index').getInfo(),
                prior_id=prior.get('system:index').getInfo())
    arrays = {k: np.stack([v[:, y:y + PATCH, x:x + PATCH] for y, x in keep]).astype(np.float16)
              for k, v in full.items()} if keep else {}
    np.savez(os.path.join(OUT_DIR, scene + '.npz'), **arrays)
    json.dump(meta, open(os.path.join(OUT_DIR, scene + '.json'), 'w'), indent=1)
    print(meta, flush=True)


def load(scene):
    with np.load(os.path.join(OUT_DIR, scene + '.npz')) as z:
        return {k: z[k] for k in z.files}


def manifest():
    """{scene: metadata} for every exported scene with at least one usable patch."""
    out = {}
    for scene, *_ in scenes():
        p = os.path.join(OUT_DIR, scene + '.json')
        if os.path.exists(p):
            meta = json.load(open(p))
            if meta['patches']:
                out[scene] = meta
    return out


def main():
    ee_init()
    os.makedirs(OUT_DIR, exist_ok=True)
    todo = [s for s in scenes() if not os.path.exists(os.path.join(OUT_DIR, s[0] + '.json'))]

    def run(s):
        try:
            export_scene(*s)
        except Exception as exc:
            print('FAILED', s[0], str(exc)[:200], flush=True)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(run, todo))
    m = manifest()
    print(f"{len(m)} scenes, {sum(v['patches'] for v in m.values())} patches")


if __name__ == '__main__':
    sys.exit(main())
