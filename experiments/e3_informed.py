"""Recipient who knows which tiles are dual (but not the signs) tries to remove the mark."""
from lib import *
def one(c):
    kd, nm, x, fs = c; k, cid = key(nm); p0 = A.Plan(x, fs, k, cid); t0 = snr(x, p0.render(p0.code(1))); rows = []
    for m, p in (('energy', p0), ('random', matched(x, fs, nm, t0, select='random'))):
        y = p.render(p.code(1)); Y = A.mdct(y.astype(float), p.M); g = np.random.default_rng(seed(nm, 'inf')); Z = g.standard_normal(Y.shape)
        sg = np.repeat(np.sqrt((Y.reshape(p.F, p.B, 8) ** 2).mean(2)), 8, 1) * p.mask
        def ev(tag, b, Q):
            z = A.to_pcm(A.imdct(Q, p.n)); S, T, _ = trace(p, z, 1, fs); n, fr = nmr(x, z, fs)
            rows.append(dict(kind=kd, name=nm, select=m, attack=tag, beta=b, S=S, tau=min(T, 1e9), snr=snr(x, z), nmr=n, audible=fr, pesq=pesq_(x, z, fs) if tag != 'noise' or b in (.35, 1.) else None))
        ev('zero', 0, np.where(p.mask, 0, Y))
        for b in (.05, .1, .2, .35, .5, .7, 1., 1.4, 2.): ev('noise', b, Y + b * sg * Z)
        ev('signflip', 1, np.where(p.mask, np.abs(Y) * np.sign(Z), Y))
    return rows
if __name__ == '__main__': pmap(one, data.corpus()[::2], 'e3_informed.jsonl')
