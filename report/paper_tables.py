"""LaTeX tables of the paper from results/metrics.json. python report/paper_tables.py > report/tables.tex"""
import json
import os

M = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'results', 'metrics.json')))
UZ, CV, EXT = M['uzbekistan'], M['cross_validation'], M['external']
NAMES = [('cloudy_input', 'Cloudy input'), ('uncrtaints', 'UnCRtainTS, public weights'), ('v4', 'Single-date v4'),
         ('last_clear_copy', 'Copy of last clear image'), ('temporal_fill', 'Cloud-mask fill'), ('temporal', 'Temporal v5 (ours)')]
ABLATIONS = [('last_clear_copy', 'Copy of last clear image'), ('temporal', 'v5, full'), ('temporal_prior_off', 'v5, prior removed at test time'),
             ('temporal_concat', 'No gate and change heads'), ('temporal_nosar', 'No radar'), ('temporal_spring', 'Spring scenes only'),
             ('temporal_aug1', 'No augmentation'), ('temporal_aug4', '4-fold augmentation'),
             ('single', 'Single-date, same budget'), ('single_long', 'Single-date, 4$\\times$ budget')]


def row(label, a):
    cells = f"{label} & {a['psnr']:.2f} & {a['ssim']:.3f} & {a['sam']:.2f} & {a['ndvi_mae']:.3f}"
    return cells.replace(label, '\\textbf{' + label + '}') + ' \\\\\n' if label.startswith('Temporal v5') else cells + ' \\\\\n'


def table(name, rows):
    print('\\newcommand{\\%s}{%%\n%s}' % (name, rows))


table('UzExternal', ''.join(row(n, UZ['external'][k]['all']) for k, n in NAMES))
table('UzCross', ''.join(row(n, UZ['cross_validation'][k]['all']) for k, n in NAMES if k in UZ['cross_validation']))
done = [(k, n) for k, n in ABLATIONS if k in CV and CV[k]['all']['n_patches'] == 230]   # a config counts once all three folds ran
table('Ablations', ''.join(row(n, CV[k]['all']) for k, n in done))
ci = lambda a, q, d: f"{a[q]:.{d}f} [{a[q + '_ci'][0]:.{d}f}, {a[q + '_ci'][1]:.{d}f}]"
table('AllExternal', ''.join(f"{n} & {ci(EXT[k]['all'], 'psnr', 1)} & {ci(EXT[k]['all'], 'ndvi_mae', 3)} \\\\\n" for k, n in NAMES if k in EXT))
by = {k: UZ['external'][k]['by_scene'] for k in ('v4', 'last_clear_copy', 'temporal')}
table('ByScene', ''.join(
    f"{s[3:].split('__')[0].capitalize()}, {s.split('__')[1]} & {q['n']} & {q['cloud'] * 100:.0f} & "
    + ' & '.join(f"{by[k][s]['psnr']:.1f}" for k in by) + ' & ' + ' & '.join(f"{by[k][s]['ndvi_mae']:.3f}" for k in by) + ' \\\\\n'
    for s, q in by['temporal'].items()))
