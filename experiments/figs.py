"""Data figures of the paper. Usage: figs.py OUTDIR"""
import sys; from lib import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'legend.frameon': False, 'axes.titlesize': 8, 'axes.titlelocation': 'left'})
J = lambda f: [json.loads(l) for l in open(f'{RES}/{f}.jsonl')]; O = sys.argv[1]; BL, OR, GY = '#0072B2', '#D55E00', '#6B6B6B'
def save(f, n): f.savefig(f'{O}/{n}.pdf', bbox_inches='tight', pad_inches=.02); f.savefig(f'{O}/{n}.png', dpi=220, bbox_inches='tight', pad_inches=.02)
def let(ax, l): ax.text(-.17, 1.06, l, transform=ax.transAxes, weight='bold', fontsize=9)
I = J('e3_informed'); f, ax = plt.subplots(figsize=(3.4, 2.7))
for s, c, m, l in (('random', OR, 's', 'random tiles'), ('energy', BL, 'o', 'strongest tiles (ASHED)')):
    g = lambda a, b, k: np.array([k(r) for r in I if (r['select'], r['attack'], r['beta']) == (s, a, b)]); B = (.05, .1, .2, .35, .5, .7, 1., 1.4, 2.)
    X = [np.median(g('noise', b, lambda r: r['snr'])) for b in B]; Y = np.array([np.percentile(g('noise', b, lambda r: r['S'] / r['tau']), [25, 50, 75]) for b in B])
    ax.fill_between(X, Y[:, 0], Y[:, 2], color=c, alpha=.15, lw=0); ax.plot(X, Y[:, 1], c=c, marker=m, ms=4, label=f'noise, {l}')
    ax.plot(np.median(g('zero', 0, lambda r: r['snr'])), np.median(g('zero', 0, lambda r: r['S'] / r['tau'])), m, mfc='white', mec=c, ms=6, mew=1.3, label=f'deletion, {l}')
ax.axhline(1, c=GY, lw=.8, ls='--'); ax.text(33, 1.07, 'traced above this line', ha='right', color=GY, fontsize=7); ax.set_xlabel('SNR left after the attack (dB)'); ax.set_ylabel('score / threshold'); ax.set_ylim(-.15, 5.6); ax.legend(loc='upper left', labelspacing=.25, handlelength=1.6, borderaxespad=0); save(f, 'Fig2')
f, A_ = plt.subplots(1, 3, figsize=(7.2, 2.25), gridspec_kw=dict(wspace=.5)); C = J('e4_collusion'); ax = A_[0]; let(ax, 'a')
for b, c, m, l in (('uniform', OR, 's', 'uniform codes'), ('arcsine', BL, 'o', 'biased codes')):
    ax.plot(range(1, 7), [100 * min(np.mean([r['caught'] / K for r in C if (r['bias'], r['K'], r['attack'], r['post']) == (b, K, a, 'mp3_64')]) for a in (('average',) if K == 1 else ('average', 'majority', 'minority', 'interleave'))) for K in range(1, 7)], c=c, marker=m, ms=4, label=l)
ax.set_xlabel('size of coalition'); ax.set_ylabel('members traced (%)'); ax.set_xticks(range(1, 7)); ax.set_ylim(-5, 106); ax.text(4.5, 7, 'uniform codes', color=OR, ha='center', fontsize=7); ax.text(3.55, 86, 'biased codes', color=BL, ha='center', fontsize=7); ax.set_title('Worst collusion attack')
W = J('e2_sweeps'); ax = A_[1]; let(ax, 'b'); D = sorted({r['val'] for r in W if r['sweep'].startswith('exc')})
for s, c, m, l in (('excerpt_none', BL, 'o', 'as decrypted'), ('excerpt_mp3_32', OR, 's', 'after MP3 32 kbit/s')): ax.plot(D, [100 * np.mean([r['S'] > r['tau'] for r in W if r['sweep'] == s and r['val'] == d]) for d in D], c=c, marker=m, ms=4, label=l)
ax.set_xlabel('length of leaked excerpt (s)'); ax.set_ylabel('recordings traced (%)'); ax.set_ylim(-5, 106); ax.legend(loc='lower right'); ax.set_title('Short excerpts')
E = [r for r in J('e5_null_integrity') if r['exp'] == 'null']; ax = A_[2]; let(ax, 'c'); x = 10. ** -np.arange(1, 6)
for b, c, m, l in (('uniform', OR, 's', 'uniform codes'), ('arcsine', BL, 'o', 'biased codes')): ax.loglog(x, [sum(r[f'e{i}'] for r in E if r['bias'] == b) / sum(r['n'] for r in E if r['bias'] == b) for i in range(1, 6)], c=c, marker=m, ms=4 if m == 'o' else 6, mfc=c if m == 'o' else 'white', label=l)
ax.loglog(x, x, c=GY, ls='--', lw=.8); ax.text(1.5e-4, 3.6e-4, 'bound', color=GY, fontsize=7, ha='right'); ax.set_xlabel(r'bound $\varepsilon$'); ax.set_ylabel('innocent codes above\nthreshold (fraction)'); ax.legend(loc='lower right'); ax.set_title('False accusations'); save(f, 'Fig3')
