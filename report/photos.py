"""Project photos from the external test scenes in Uzbekistan: python report/photos.py <v5 weights> <out dir>"""
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'src_fine_tuning'))
import numpy as np
from PIL import Image

import ca_data
import ca_eval as ev
import ca_experiment as ex

V4 = os.path.join(REPO, 'backend', 'weights', 'finetuned_uzbekistan_v4.pth')


def rgb(s2, top=0.30, size=1024):
    img = np.clip(s2[[3, 2, 1]].astype(np.float32).transpose(1, 2, 0) / top, 0, 1)
    return Image.fromarray((img * 255).astype(np.uint8)).resize((size, size), Image.Resampling.LANCZOS)


def sar(vv, size=1024):
    lo, hi = np.percentile(vv, [2, 98])
    return Image.fromarray((np.clip((vv.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)).resize((size, size), Image.Resampling.LANCZOS)


def main(weights, out):
    os.makedirs(out, exist_ok=True)
    d = ex.load_split(sorted(x for x in ca_data.EXTERNAL if x.startswith('UZ')), base_only=True)
    v5 = ex.predict(ex.build('temporal', weights), 'temporal', d)
    v4 = ex.predict(ex.build('single', V4), 'single', d)
    m5, mc = (ev.rows(p, d, n, 'external') for p, n in ((v5, 'v5'), (d['prior'], 'copy')))
    gain = np.array([a['psnr'] - b['psnr'] for a, b in zip(m5, mc)])
    cloud = d['mask'].mean((1, 2, 3))
    part = (cloud > .3) & (cloud < .95)
    pick = {'example_partial_cloud': int(np.argmax(np.where(part, gain, -99))),
            'example_typical': int(np.argsort(np.where(part, gain, np.nan))[part.sum() // 2]),
            'failure_case': int(np.argmin(gain)),
            'example_full_cloud': int(np.argsort(np.where(cloud > .97, gain, np.nan))[(cloud > .97).sum() // 2])}
    info = {}
    for name, i in pick.items():
        scene = str(d['scene'][i])
        for k, img in (('1_cloudy_input', rgb(d['cloudy'][i, 2:])), ('2_radar_input', sar(d['cloudy'][i, 0])),
                       ('3_last_clear_input', rgb(d['prior'][i])), ('4_old_model_v4', rgb(v4[i])),
                       ('5_our_model_v5', rgb(v5[i])), ('6_truth', rgb(d['target'][i]))):
            img.save(os.path.join(out, f'{name}__{k}.png'))
        meta = ca_data.manifest()[scene]
        info[name] = dict(scene=scene, cloud=round(float(cloud[i]), 2), dates={k: meta[k] for k in ('cloudy', 'prior', 'target', 'sar')},
                          psnr_v5=round(m5[i]['psnr'], 2), psnr_copy=round(mc[i]['psnr'], 2),
                          ndvi_v5=round(m5[i]['ndvi_mae'], 4), ndvi_copy=round(mc[i]['ndvi_mae'], 4))
    json.dump(info, open(os.path.join(out, 'captions.json'), 'w'), indent=1)
    print(json.dumps(info, indent=1), 'patches where v5 beats copy:', int((gain > 0).sum()), '/', len(gain))


if __name__ == '__main__':
    main(*sys.argv[1:])
