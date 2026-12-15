# -*- coding: utf-8 -*-
"""Location-disjoint cross-validation, ablations and baselines on the Central Asia corpus.

    python ca_experiment.py train --config temporal --fold 0     # one CV run
    python ca_experiment.py train --config temporal --fold all   # final model, all 15 locations
    python ca_experiment.py eval                                 # every table -> results/*.json

Split: 15 locations -> 3 folds (5 test / 2 validation / 8 train). Both seasons of a
location always stay together. Validation picks the epoch; test is read once, by `eval`.
"""
import argparse
import copy
import json
import os
import random
import time

import numpy as np
import torch

import ca_data
from setup import device

REPO = ca_data.REPO
RUNS = os.path.join(REPO, 'output_data', 'ca_runs')
RESULTS = os.path.join(REPO, 'results')
WARM_START = os.path.join(REPO, 'backend', 'weights', 'finetuned_uzbekistan_v3.pth')
EPOCHS = int(os.environ.get('CA_EPOCHS', 15))
STEPS = int(os.environ.get('CA_STEPS', 40))     # per epoch; equal for every config
BATCH, CROP = 16, 128       # training uses random crops; validation and test use full 256x256 patches

# prior: extra input = last clear image | aug: size of the flip/rotation group | one change per row
CONFIGS = {
    'temporal':        dict(prior=True,  aug=8),
    'single':          dict(prior=False, aug=8),            # v4 recipe, honest split
    'single_long':     dict(prior=False, aug=8, epochs=4 * EPOCHS),   # 'single' is still improving at the shared budget
    'temporal_concat': dict(prior=True,  aug=8, concat=True),  # plain 28-channel U-Net, no gate/change heads
    'temporal_aug4':   dict(prior=True,  aug=4),
    'temporal_aug1':   dict(prior=True,  aug=1),
    'temporal_spring': dict(prior=True,  aug=8, spring_only=True),
    'temporal_nosar':  dict(prior=True,  aug=8, nosar=True),
}


def split(fold):
    """(train, val, test) location lists."""
    locs = sorted(ca_data.LOCATIONS)
    random.Random(42).shuffle(locs)
    if fold == 'all':
        return locs, [], sorted(ca_data.EXTERNAL)
    test = locs[int(fold)::3]
    rest = [x for x in locs if x not in test]
    return rest[2:], rest[:2], test


def load_split(locations, spring_only=False, base_only=False):
    parts = []
    for scene, meta in ca_data.manifest().items():
        if ca_data.location(scene) in locations:
            if not (spring_only and '__autumn' in scene) and (ca_data.is_base(scene) or not base_only):
                d = ca_data.load(scene)
                d['scene'] = np.array([scene] * len(d['mask']))
                parts.append(d)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def build(config, weights=None):
    from model import TemporalUNet, UNetAttention
    prior = CONFIGS[config]['prior']
    residual = prior and not CONFIGS[config].get('concat')
    net = TemporalUNet() if residual else UNetAttention(in_ch=28 if prior else 15, out_ch=13)
    state = torch.load(weights or WARM_START, map_location='cpu', weights_only=True)
    key = 'enc1.block.0.weight'
    if state[key].shape[1] == 15 and prior:     # new input channels start at zero = same function as v3
        state[key] = torch.cat([state[key], torch.zeros(64, 13, 3, 3)], 1)
    missing, unexpected = net.load_state_dict(state, strict=False)
    assert not unexpected and all(k.startswith(('change', 'gate')) for k in missing), (missing, unexpected)
    return net.to(device)


def make_input(config, cloudy, prior):
    c = CONFIGS[config]
    if c.get('nosar'):
        cloudy = cloudy.clone()
        cloudy[:, :2] = 0
    return torch.cat([cloudy, prior], 1) if c['prior'] else cloudy


def sample(data, config, rng):
    """One augmented batch. Optical dropout 12 % and prior dropout 15 % keep every input optional."""
    n = len(data['mask'])
    idx = rng.choice(n, BATCH, replace=n < BATCH)
    at = rng.integers(0, ca_data.PATCH - CROP + 1, (BATCH, 2))
    x, p, y, m = (torch.from_numpy(np.stack([data[k][i, :, a:a + CROP, b:b + CROP] for i, (a, b) in zip(idx, at)])
                                   .astype(np.float32)) for k in ('cloudy', 'prior', 'target', 'mask'))
    group = CONFIGS[config]['aug']
    for i in range(BATCH):
        g = int(rng.integers(group))            # 0-3 rotations, 4-7 the same mirrored
        f = lambda t: torch.rot90(t.flip(-1) if g >= 4 else t, g % 4, (-2, -1))
        x[i], p[i], y[i], m[i] = f(x[i]), f(p[i]), f(y[i]), f(m[i])
        if rng.random() < 0.12:
            x[i, 2:], m[i] = 0, 1
        elif rng.random() < 0.15:
            p[i] = 0
    return x.to(device), p.to(device), y.to(device), m.to(device)


@torch.no_grad()
def predict(net, config, data, batch=8, drop_prior=False):
    net.eval()
    out = []
    for i in range(0, len(data['mask']), batch):
        x, p = (torch.from_numpy(data[k][i:i + batch].astype(np.float32)).to(device) for k in ('cloudy', 'prior'))
        out.append(net(make_input(config, x, p * 0 if drop_prior else p)).clamp(0, 1).cpu().numpy())
    return np.concatenate(out)


def train(config, fold):
    from loss import criterion
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    tr, va, _ = split(fold)
    data = load_split(tr, CONFIGS[config].get('spring_only', False))
    val = load_split(va) if va else None
    net = build(config)
    first = [p for n, p in net.named_parameters() if n.startswith(('enc1', 'change', 'gate'))]   # new weights
    ids = {id(p) for p in first}
    opt = torch.optim.AdamW([{'params': [p for p in net.parameters() if id(p) not in ids], 'lr': 1e-4},
                             {'params': first, 'lr': 5e-4}], weight_decay=1e-4)
    # Averaged weights are what gets validated and saved: far less noisy on a small corpus.
    ema = copy.deepcopy(net).requires_grad_(False)
    epochs = planned = CONFIGS[config].get('epochs', EPOCHS)
    if fold == 'all':       # no validation left: use the median best epoch of the CV runs
        best = [json.load(open(f'{RUNS}/{config}_{k}.json'))['best_epoch'] for k in range(3)]
        epochs = int(np.median(best))
        print('epochs from CV:', best, '->', epochs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [1e-4, 5e-4], total_steps=planned * STEPS, pct_start=0.1)
    os.makedirs(RUNS, exist_ok=True)
    path = f'{RUNS}/{config}_{fold}'
    log, best, t0 = [], float('inf'), time.time()
    print(config, fold, '| train', len(data['mask']), '| val', len(val['mask']) if val else 0, '|', device, flush=True)
    for epoch in range(1, epochs + 1):
        net.train()
        total = 0.0
        for _ in range(STEPS):
            x, p, y, m = sample(data, config, rng)
            opt.zero_grad()
            loss = criterion(net(make_input(config, x, p)), y, m, x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():       # by hand: swa_utils needs an operator the MPS backend lacks
                for a, b in zip(ema.state_dict().values(), net.state_dict().values()):
                    a.lerp_(b, 0.02) if a.is_floating_point() else a.copy_(b)
            total += loss.item()
        v = None
        if val:
            v = float(np.abs(predict(ema, config, val) - val['target']).mean())
            if v < best:
                best = v
                torch.save(ema.state_dict(), path + '.pth')
                best_epoch = epoch
        log.append(dict(epoch=epoch, train=total / STEPS, val_mae=v))
        print(f'{epoch:02d}/{epochs} loss {total / STEPS:.4f} val MAE {v if v is None else round(v, 5)} '
              f'{(time.time() - t0) / 60:.1f} min', flush=True)
    if not val:
        torch.save(ema.state_dict(), path + '.pth')
        best_epoch = epochs
    json.dump(dict(config=config, fold=fold, best_epoch=best_epoch, best_val_mae=best if val else None,
                   train_locations=tr, val_locations=va, log=log), open(path + '.json', 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train', 'eval'])
    ap.add_argument('--config', default='temporal', choices=CONFIGS)
    ap.add_argument('--fold', default='0', choices=['0', '1', '2', 'all'])
    a = ap.parse_args()
    if a.cmd == 'train':
        train(a.config, a.fold)
    else:
        from ca_eval import main
        main()
