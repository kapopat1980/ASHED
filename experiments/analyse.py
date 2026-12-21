"""Turns results/*.jsonl into the numbers, tables and figures of the paper."""
from lib import *
import collections
J = lambda f: [json.loads(l) for l in open(f'{RES}/{f}.jsonl')]
def q(v, d=1): v = np.array([x for x in v if x is not None], float); a, b, c = np.percentile(v, [25, 50, 75]); return f'{b:.{d}f} [{a:.{d}f}, {c:.{d}f}]'
KIND = ('speech', 'music', 'environment')
def part7():
    print('\n# share and removal'); R = J('e7_share_removal'); print('n', len({r['name'] for r in R}))
    for rho in (.02, .05, .1, .2, .4):
        S = [r for r in R if r['rho'] == rho]
        print(rho, 'noise break snr', q([r['noise_break_snr'] for r in S]), 'None', sum(r['noise_break_snr'] is None for r in S), 'zero snr', q([r['zero_snr'] for r in S]), 'nmr', q([r['zero_nmr'] for r in S]), 'pesq', q([r['zero_pesq'] for r in S], 2), 'zero traced', sum(r['zero_traced'] for r in S))
if __name__ == '__main__':
    part7()
    R = J('e1_main'); Q = [r for r in R if r['exp'] == 'quality']; T = [r for r in R if r['exp'] == 'attack']
    print('recordings', collections.Counter(r['kind'] for r in Q if r['method'] == 'ashed'))
    for m in ('ashed', 'dual_all', 'random_tiles', 'flat_amp', 'lut', 'lut_nmr'):
        S = [r for r in Q if r['method'] == m]; print('\n#', m)
        for k in KIND: print(k, 'snr', q([r['snr'] for r in S if r['kind'] == k]), 'nmr', q([r['nmr'] for r in S if r['kind'] == k]), 'aud%', q([100 * r['audible'] for r in S if r['kind'] == k]))
        print('all snr', q([r['snr'] for r in S]), 'nmr', q([r['nmr'] for r in S]), 'pesq', q([r['pesq'] for r in S], 2), 'min', min(r['pesq'] for r in S if r['pesq']))
        if 'size' in S[0]:
            print('size/pcm', q([r['size'] / r['pcm'] for r in S], 2), 'share', q([r['share'] for r in S], 3), 'esel', q([r['esel'] for r in S], 2), 'alpha', q([r['alpha'] for r in S], 3), 'seal s', q([r['tseal'] for r in S], 2), 'open', q([r['topen'] for r in S], 2), 'key/size%', q([100 * r['keyb'] / r['size'] for r in S]))
            for k in KIND: print('  ', k, 'size/pcm', q([r['size'] / r['pcm'] for r in S if r['kind'] == k], 2), 'esel', q([r['esel'] for r in S if r['kind'] == k], 2))
        if m == 'ashed':
            print('size/flac', q([r['size'] / r['flac'] for r in S], 2), 'flac/pcm', q([r['flac'] / r['pcm'] for r in S], 2), 'pad1k', q([r['size1k'] / r['size'] for r in S], 3), 'const', q([r['size_const'] / r['size'] for r in S], 2), 'plan', q([r['tplan'] for r in S], 3), 'max const/pcm', q([r['size_const'] / r['pcm'] for r in S], 2))
            for k in KIND: print('  flac', k, q([r['size'] / r['flac'] for r in S if r['kind'] == k], 2))
    b = {r['name']: r for r in Q if r['method'] == 'ashed'}
    print('dual_all/ashed size', q([r['size'] / b[r['name']]['size'] for r in Q if r['method'] == 'dual_all'], 2))
    print('\ntrace rate (S>tau) and median S/tau')
    for a in ATT:
        o = [f'{a:12s}']
        for m in ('ashed', 'dual_all', 'random_tiles', 'flat_amp', 'lut', 'lut_nmr'):
            S = [r for r in T if r['method'] == m and r['attack'] == a]
            o.append(f"{sum(r['S'] > r['tau'] for r in S):3d}/{len(S)} {np.median([r['S'] / r['tau'] for r in S]):5.2f}" if S else ' ' * 12)
        S = [r for r in T if r['method'] == 'ashed' and r['attack'] == a]
        o += [f"{k[:3]} {sum(r['S'] > r['tau'] for r in S if r['kind'] == k)}" for k in KIND] + [str(dict(collections.Counter(r['rec'] for r in S)))]
        print(' | '.join(o))
    miss = collections.Counter(r['name'] for r in T if r['method'] == 'ashed' and r['S'] <= r['tau']); print('misses by recording', miss)
    print('\n# informed'); I = J('e3_informed'); n = len({r['name'] for r in I}); print('n', n)
    for s in ('energy', 'random'):
        for a, be in [('zero', 0), ('signflip', 1)] + [('noise', b) for b in (.05, .1, .2, .35, .5, .7, 1., 1.4, 2.)]:
            S = [r for r in I if r['select'] == s and r['attack'] == a and r['beta'] == be]
            print(s, a, be, 'traced', sum(r['S'] > r['tau'] for r in S), 'S/tau', q([r['S'] / r['tau'] for r in S], 2), 'snr', q([r['snr'] for r in S]), 'nmr', q([r['nmr'] for r in S]), 'pesq', q([r['pesq'] for r in S], 2) if any(r['pesq'] for r in S) else '')
    def brk(nm, s):
        S = sorted((r['beta'], r['S'] / r['tau'], r['snr']) for r in I if r['name'] == nm and r['select'] == s and r['attack'] == 'noise')
        for (b0, u0, v0), (b1, u1, v1) in zip(S, S[1:]):
            if u1 <= 1 < u0: f = (u0 - 1) / (u0 - u1); return v0 + f * (v1 - v0)
        return S[-1][2] if S[0][1] > 1 else None
    N = sorted({r['name'] for r in I}); B = {s: [brk(x, s) for x in N] for s in ('energy', 'random')}; kd = {r['name']: r['kind'] for r in I}
    print('break SNR', {s: q(v) for s, v in B.items()}, 'None', {s: v.count(None) for s, v in B.items()}, 'diff', q([a - b for a, b in zip(B['random'], B['energy']) if a is not None and b is not None]), 'energy lower in', sum(b < a for a, b in zip(B['random'], B['energy']) if a is not None and b is not None))
    for k in KIND: print('  ', k, {s: q([v for v, x in zip(B[s], N) if kd[x] == k]) for s in B})
    print('\n# collusion'); C = J('e4_collusion'); print('items', len({r['name'] for r in C}), 'cells', {r['ncell'] for r in C})
    for bi in ('uniform', 'arcsine'):
        for K in range(1, 7):
            for a in ('average', 'majority', 'minority', 'interleave'):
                S = [r for r in C if (r['bias'], r['K'], r['attack']) == (bi, K, a)]
                if S: print(bi, K, a, ' '.join(f"{p}: one {sum(r['caught'] > 0 for r in S if r['post'] == p)}/{sum(r['post'] == p for r in S)} frac {np.mean([r['caught'] / K for r in S if r['post'] == p]):.2f} m {np.median([r['best'] / r['tau'] for r in S if r['post'] == p]):.2f}" for p in ('none', 'mp3_64')))
    print('innocent max/tau', max(r['innocent_max'] / r['tau'] for r in C), 'trials', 5000 * len(C))
    print('\n# null'); E = J('e5_null_integrity'); U = [r for r in E if r['exp'] == 'null']; nt = sum(r['n'] for r in U)
    for bi in ('uniform', 'arcsine'): print(bi, sum(r['n'] for r in U if r['bias'] == bi), [sum(r[f'e{i}'] for r in U if r['bias'] == bi) / sum(r['n'] for r in U if r['bias'] == bi) for i in range(1, 6)], [max(r[f'e{i}'] / r['n'] for r in U if r['bias'] == bi) for i in range(1, 6)])
    V = [r for r in E if r['exp'] == 'unmarked']; print('unmarked max S/tau', max(r['S'] / r['tau'] for r in V), len(V))
    print(collections.Counter((r.get('test', r['exp']), r['ok']) for r in E if 'ok' in r))
    print('\n# layered'); L = J('e6_layered')
    for m in ('AES-256-CBC', 'AES-256-GCM', 'layered', '16-bit key XOR'):
        S = [r for r in L if r['method'] == m]; print(m, 'ratio', q([r['ratio'] for r in S], 2), 'ms per min', q([1e3 * r['time'] / r['dur'] * 60 for r in S], 2), 'ent', q([r['entropy'] for r in S], 4), 'npcr', q([r['npcr'] for r in S], 2), 'uaci', q([r['uaci'] for r in S], 2), 'corr', q([abs(r['corr']) for r in S], 4), 'snr', q([r['snr'] for r in S]) if S[0]['snr'] else '')
    print(open(RES + '/e6_chaos.json').read())
    print('\n# sweeps'); W = J('e2_sweeps'); print('n', len({r['name'] for r in W}))
    for s, v in sorted({(r['sweep'], r['val']) for r in W}):
        S = [r for r in W if (r['sweep'], r['val']) == (s, v)]
        if s.startswith('exc'): print(s, v, 'traced', sum(r['S'] > r['tau'] for r in S), len(S), q([r['S'] / r['tau'] for r in S], 2), {k: f"{sum(r['S'] > r['tau'] for r in S if r['kind'] == k)}/{sum(r['kind'] == k for r in S)}" for k in KIND})
        else: print(s, v, 'size', q([r['size'] / r['pcm'] for r in S], 3), 'keyB/s', round(np.mean([r['keyb'] for r in S]) / 30), 'snr', q([r['snr'] for r in S]), 'nmr', q([r['nmr'] for r in S]), 'pesq', q([r['pesq'] for r in S], 2) if any(r['pesq'] for r in S) else '', ' '.join(f"{a}: {sum(r[a] > 1 for r in S)} {np.median([r[a] for r in S]):.2f}" for a in ('noise_10', 'mp3_32', 'opus_16', 'room')))
