"""Map of the Uzbekistan study sites: python report/map.py <out.png>"""
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'src_fine_tuning'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt

import ca_data

rings = json.load(open(os.path.join(REPO, 'frontend/src/assets/uzbekistan.json')))
m = ca_data.manifest()
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Helvetica Neue', 'Arial', 'DejaVu Sans']
fig, ax = plt.subplots(figsize=(9, 5.6))
for r in rings:
    y, x = zip(*r)
    ax.fill(x, y, fc='#E8F1FA', ec='#3D86C6', lw=1.8)
side = {'UZ_syrdarya': (-10, -4, 'right'), 'UZ_samarkand': (12, -5, 'left'), 'UZ_karshi': (0, -22, 'center'), 'UZ_namangan': (0, 13, 'center'), 'UZ_fergana': (4, -22, 'center'),
        'UZ_termez': (-13, -5, 'right'), 'UZ_khorezm': (12, -5, 'left')}
for names, c, mk, lab in ((ca_data.LOCATIONS, '#257DE0', 'o', 'Cross-validation site'), (ca_data.EXTERNAL, '#F47230', 'D', 'Final test site, never used in training')):
    pts = {n: next((v['lon'], v['lat']) for k, v in m.items() if k.startswith(n)) for n in names if n.startswith('UZ')}
    ax.scatter(*zip(*pts.values()), s=110, c=c, marker=mk, ec='white', lw=1.8, zorder=3, label=lab)
    for n, (x, y) in pts.items():
        dx, dy, ha = side.get(n, (0, 11, 'center'))
        ax.annotate(n[3:].capitalize(), (x, y), xytext=(dx, dy), textcoords='offset points', ha=ha, fontsize=15, color='#24364B',
                    zorder=4, path_effects=[pe.withStroke(linewidth=4, foreground='white')])
ax.set_aspect(1 / .755)  # cos(41 deg)
ax.axis('off')
ax.legend(loc='upper right', frameon=False, fontsize=14, labelcolor='#24364B')
fig.savefig(sys.argv[1], dpi=200, bbox_inches='tight', transparent=True)
