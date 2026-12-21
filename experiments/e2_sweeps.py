"""Share of dual coefficients, cells per segment, mark strength; excerpt length."""
from lib import *
SK = A.Ed25519PrivateKey.from_private_bytes(bytes(32)); AT = ['noise_10', 'mp3_32', 'opus_16', 'room']
G = [('rho', dict(rho=v)) for v in (.02, .05, .1, .2, .4)] + [('cells', dict(cells=v)) for v in (8, 16, 64, 128)] + [('alpha', dict(alpha=v)) for v in (.01, .02, .05, .08)]
def one(c):
    kd, nm, x, fs = c; k, cid = key(nm); rows = []
    for g, kw in G:
        p = A.Plan(x, fs, k, cid, **kw); y = p.render(p.code(1)); n, _ = nmr(x, y, fs)
        r = dict(kind=kd, name=nm, sweep=g, val=list(kw.values())[0], pcm=2 * len(x), size=A.size(A.seal(p, SK)), keyb=32 * (p.ncell + 1), snr=snr(x, y), nmr=n, pesq=pesq_(x, y, fs) if g == 'alpha' else None, ncell=p.ncell)
        for a in AT:
            S, T, _ = trace(p, attack(a, y, fs, np.random.default_rng(seed(nm, a))), 1); r[a] = S / T; r['abs_' + a] = S / p.ncell
        rows.append(r)
    p = A.Plan(x, fs, k, cid); y = p.render(p.code(1))
    for d in (1, 2, 3, 5, 8, 12, 20):
        for a in ('none', 'mp3_32'):
            w = y if a == 'none' else attack(a, y, fs, np.random.default_rng(0)); b = int(np.random.default_rng(seed(nm, d)).integers(0, len(w) - d * fs))
            S, T, _ = trace(p, w[b:b + d * fs], 1, fs); rows.append(dict(kind=kd, name=nm, sweep='excerpt_' + a, val=d, S=S, tau=min(T, 1e9)))
    return rows
if __name__ == '__main__': pmap(one, data.corpus()[::3] + [c for c in data.corpus()[40:55] if c[1] not in {q[1] for q in data.corpus()[::3]}], 'e2_sweeps.jsonl')
