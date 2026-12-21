import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'pdf.fonttype': 42})
G, A0, A1, INK = '#D5D8DC', '#E69F00', '#0072B2', '#222222'
f, ax = plt.subplots(figsize=(7.2, 2.75)); ax.set_xlim(0, 144); ax.set_ylim(0, 55); ax.axis('off')
rng = np.random.default_rng(4); sel = np.zeros((7, 9), bool); sel[1:4, [1, 2, 4, 6, 7]] = rng.random((3, 5)) < .62; lab = rng.integers(0, 3, sel.shape)
def grid(x, y, w, pick=None, both=False):
    for r in range(7):
        for c in range(9):
            col = G
            if sel[r, c]: col = 'white' if both else (A1 if pick[lab[r, c]] else A0)
            ax.add_patch(Rectangle((x + c * w, y + r * w), w, w, fc=col, ec='white', lw=.6))
            if sel[r, c]: ax.text(x + (c + .5) * w, y + (r + .5) * w - .1, '123'[lab[r, c]], ha='center', va='center', fontsize=7, color=INK if both or not pick[lab[r, c]] else 'white'); ax.add_patch(Rectangle((x + c * w, y + r * w), w, w, fc='none', ec=INK if both else 'white', lw=.7, zorder=3))
def box(x, y, w, h, t, fc='white', **k): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.9', fc=fc, ec=INK, lw=.8)); ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', **k)
def arr(a, b): ax.annotate('', b, a, arrowprops=dict(arrowstyle='-|>', lw=.9, color=INK, shrinkA=0, shrinkB=0, mutation_scale=8))
H = dict(fontsize=8, weight='bold', ha='left', va='bottom')
ax.text(0, 50.5, '1  Select cells', **H); grid(3, 19, 3.6, both=True); ax.text(3 + 16.2, 16.6, 'time', ha='center', va='top'); ax.text(1.8, 31.6, 'frequency', rotation=90, ha='right', va='center')
ax.text(19.2, 11, 'strong tiles are dealt\nto numbered cells', ha='center', va='top')
arr((37, 31.6), (43, 31.6))
ax.text(44, 50.5, '2  Encrypt once', **H)
box(44, 40.5, 40, 7, 'signed header: SHA3-256 hashes'); box(44, 31.5, 40, 7, 'base: grey tiles and tile map', fc=G)
for i in range(3):
    y = 23.2 - i * 7.2; ax.text(44, y + 2.8, f'cell {i+1}', va='center'); box(54, y, 14, 5.6, 'variant 0', fc=A0); box(70, y, 14, 5.6, 'variant 1', fc=A1, color='white')
ax.text(64, 4.6, 'one container for all recipients', ha='center', va='top')
ax.text(91, 50.5, '3  Open with own keys', **H); ax.text(128, 50.5, '4  Trace', **H)
for n, (y, p) in enumerate((((27.5), (1, 0, 1)), ((3.5), (0, 0, 1)))):
    arr((85.5, 24 if n else 31), (97.5, y + 9)); grid(99, y, 2.55, pick=p); ax.text(99, y + 18.5, f"recipient {'AB'[n]}: keys {p[0]}, {p[1]}, {p[2]}", ha='left', va='bottom')
box(128, 17, 15.6, 18, 'leaked copy\n\npattern of\nvariants\n→ recipient', fontsize=7.5); arr((122.5, 34), (127.5, 29)); arr((122.5, 13), (127.5, 23))
f.subplots_adjust(0, 0, 1, 1); f.savefig(sys.argv[1])
