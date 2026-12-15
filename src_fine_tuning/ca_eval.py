# -*- coding: utf-8 -*-
"""Evaluates every method on the same patches and writes results/metrics.json.

Metrics use the 12 real bands: B10 is a constant zero in L2A and would inflate every score.
`cloud_*` metrics use only pixels whose local cloud fraction is above 0.5.
"""
import json
import os
import sys

import numpy as np
import torch
from skimage.metrics import structural_similarity

import ca_data
import ca_experiment as ex

BANDS = [b for b in range(13) if b != 10]
BINS = [(0, .25, '0-25'), (.25, .5, '25-50'), (.5, .75, '50-75'), (.75, .97, '75-97'), (.97, 1.01, '97-100')]


def ndvi(s2):
    return (s2[7] - s2[3]) / np.clip(s2[7] + s2[3], 1e-4, None)


def patch_metrics(pred, target, mask):
    p, t = pred[BANDS].astype(np.float32), target[BANDS].astype(np.float32)
    cos = (p * t).sum(0) / np.clip(np.linalg.norm(p, axis=0) * np.linalg.norm(t, axis=0), 1e-8, None)
    err, nd = np.abs(p - t).mean(0), np.abs(ndvi(pred.astype(np.float32)) - ndvi(target.astype(np.float32)))
    cloud = mask[0] > 0.5
    return dict(
        mae=float(err.mean()),
        psnr=float(-10 * np.log10(max(float(((p - t) ** 2).mean()), 1e-10))),
        ssim=float(structural_similarity(t, p, data_range=1.0, channel_axis=0)),
        sam=float(np.degrees(np.arccos(np.clip(cos, -1, 1))).mean()),
        ndvi_mae=float(nd.mean()),
        cloud_mae=float(err[cloud].mean()) if cloud.any() else None,
        cloud_ndvi_mae=float(nd[cloud].mean()) if cloud.any() else None,
    )


def rows(pred, data, method, config_fold):
    return [dict(method=method, fold=config_fold, scene=str(data['scene'][i]),
                 cloud=float(data['mask'][i].mean()), **patch_metrics(pred[i], data['target'][i], data['mask'][i]))
            for i in range(len(pred))]


def summarise(rs):
    """Patch means plus a 95 % bootstrap CI over locations (patches of one place are not independent)."""
    out = {'n_patches': len(rs), 'n_locations': len({ca_data.location(r['scene']) for r in rs})}
    rng = np.random.default_rng(0)
    for k in ('mae', 'psnr', 'ssim', 'sam', 'ndvi_mae', 'cloud_mae', 'cloud_ndvi_mae'):
        groups = {}
        for r in rs:
            if r[k] is not None:
                groups.setdefault(ca_data.location(r['scene']), []).append(r[k])
        if not groups:
            continue
        g = [(sum(v), len(v)) for v in groups.values()]
        boot = []
        for _ in range(2000):
            s = [g[j] for j in rng.integers(len(g), size=len(g))]
            boot.append(sum(a for a, _ in s) / sum(b for _, b in s))
        out[k] = round(sum(a for a, _ in g) / sum(b for _, b in g), 5)
        out[k + '_ci'] = [round(float(q), 5) for q in np.percentile(boot, [2.5, 97.5])]
    return out


def temporal_fill(d):
    """Classical baseline: cloudy pixels <- last clear image, clear pixels untouched."""
    m = np.clip(d['mask'].astype(np.float32) * 2, 0, 1)
    return m * d['prior'] + (1 - m) * d['cloudy'][:, 2:]


def uncrtaints(d):
    """Public UnCRtainTS weights (no licence -> not redistributed). UNCRTAINTS_DIR = folder with its adapter."""
    root = os.environ.get('UNCRTAINTS_DIR')
    if not root:
        return None
    sys.path.insert(0, root)
    from models.uncrtaints_adapter import load_uncrtaints
    net = load_uncrtaints(os.path.join(root, 'weights/uncrtaints_monotemporalL2.pth.tar'),
                          torch.device('cpu'), -35.0, 5.0)
    with torch.no_grad():
        return np.concatenate([net(torch.from_numpy(d['cloudy'][i:i + 4].astype(np.float32))).numpy()
                               for i in range(0, len(d['mask']), 4)])


def evaluate(locations, fold, weights_of):
    d = ex.load_split(locations, base_only=True)
    out = []
    preds = {'cloudy_input': lambda: d['cloudy'][:, 2:], 'last_clear_copy': lambda: d['prior'],
             'temporal_fill': lambda: temporal_fill(d), 'uncrtaints': lambda: uncrtaints(d),
             'v3': lambda: ex.predict(ex.build('single', ex.WARM_START), 'single', d)}
    for name, (config, path) in weights_of.items():
        if os.path.exists(path):
            preds[name] = lambda c=config, w=path: ex.predict(ex.build(c, w), c, d)
            if config == 'temporal':
                preds[name + '_prior_off'] = lambda c=config, w=path: ex.predict(ex.build(c, w), c, d, drop_prior=True)
    for name, fn in preds.items():
        p = fn()
        if p is not None:
            out += rows(p, d, name, fold)
            print(fold, name, flush=True)
    return out


def tables(rs):
    res = {}
    for m in dict.fromkeys(r['method'] for r in rs):
        mine = [r for r in rs if r['method'] == m]
        res[m] = {'all': summarise(mine), 'by_cloud': {
            lab: summarise([r for r in mine if lo <= r['cloud'] < hi]) for lo, hi, lab in BINS
            if any(lo <= r['cloud'] < hi for r in mine)}}
    return res


def uz(rs):
    """Tables for Uzbekistan only, plus the mean per scene."""
    rs = [r for r in rs if r['scene'].startswith('UZ')]
    res = tables(rs)
    for m, t in res.items():
        t['by_scene'] = {}
        for s in dict.fromkeys(r['scene'] for r in rs):
            g = [r for r in rs if r['method'] == m and r['scene'] == s]
            t['by_scene'][s] = {'n': len(g), **{k: float(np.mean([r[k] for r in g])) for k in ('cloud', 'psnr', 'ssim', 'ndvi_mae')}}
    return res


def main():
    os.makedirs(ex.RESULTS, exist_ok=True)
    cv = []
    for k in range(3):
        cv += evaluate(ex.split(k)[2], k, {c: (c, f'{ex.RUNS}/{c}_{k}.pth') for c in ex.CONFIGS})
    v4 = os.path.join(ex.REPO, 'backend', 'weights', 'finetuned_uzbekistan_v4.pth')
    ext = evaluate(sorted(ca_data.EXTERNAL), 'external', {
        'v4': ('single', v4), 'single': ('single', f'{ex.RUNS}/single_all.pth'),
        'temporal': ('temporal', f'{ex.RUNS}/temporal_all.pth')})
    json.dump({'cross_validation': tables(cv), 'external': tables(ext),
               'uzbekistan': {'cross_validation': uz(cv), 'external': uz(ext)}},
              open(os.path.join(ex.RESULTS, 'metrics.json'), 'w'), indent=1)
    json.dump(cv + ext, open(os.path.join(ex.RESULTS, 'per_patch.json'), 'w'))
    for title, t in (('UZBEKISTAN, CROSS-VALIDATION', uz(cv)), ('UZBEKISTAN, EXTERNAL', uz(ext)),
                     ('CROSS-VALIDATION', tables(cv)), ('EXTERNAL', tables(ext))):
        print('\n' + title)
        for m, v in t.items():
            a = v['all']
            print(f"{m:22s} n={a['n_patches']:3d} SSIM {a['ssim']:.4f} PSNR {a['psnr']:.2f} SAM {a['sam']:.2f} "
                  f"NDVI {a['ndvi_mae']:.4f} cloudNDVI {a.get('cloud_ndvi_mae')}")


def selfcheck():
    t = np.random.default_rng(0).random((13, 64, 64)).astype(np.float32) * .5
    m = np.ones((1, 64, 64), np.float32)
    same = patch_metrics(t, t, m)
    assert same['mae'] == 0 and same['ssim'] > .999 and same['sam'] < .1
    assert abs(patch_metrics(t + .1, t, m)['mae'] - .1) < 1e-4
    tr, va, te = ex.split(0)
    assert not set(tr) & set(te) and not set(va) & set(te) and not set(tr) & set(va)
    assert sorted(sum((ex.split(k)[2] for k in range(3)), [])) == sorted(ca_data.LOCATIONS)
    net = ex.build('temporal').eval()      # an untrained change head must be close to the copy baseline
    x = torch.rand(1, 28, 64, 64, device=ex.device)
    with torch.no_grad():
        assert torch.allclose(net(x), x[:, 15:], atol=0.06)
    assert not set(ca_data.EXTERNAL) & set(ca_data.LOCATIONS)
    print('ok')


if __name__ == '__main__':
    selfcheck()
