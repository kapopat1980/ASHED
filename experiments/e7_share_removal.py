"""Removal by an informed recipient for different shares rho of dual tiles."""
from lib import *
def one(c):
    kd, nm, x, fs = c; k, cid = key(nm); rows = []
    for rho in (.02, .05, .1, .2, .4):
        p = A.Plan(x, fs, k, cid, rho=rho); y = p.render(p.code(1)); Y = A.mdct(y.astype(float), p.M); Z = np.random.default_rng(seed(nm, 'inf')).standard_normal(Y.shape)
        sg = np.repeat(np.sqrt((Y.reshape(p.F, p.B, 8) ** 2).mean(2)), 8, 1) * p.mask; prev = None; brk = None
        for b in (.1, .2, .35, .5, .7, 1., 1.4, 2., 2.8, 4.):
            z = A.to_pcm(A.imdct(Y + b * sg * Z, p.n)); S, T, _ = trace(p, z, 1); u, v = S / T, snr(x, z)
            if u <= 1: brk = v if prev is None else prev[1] + (prev[0] - 1) / (prev[0] - u) * (v - prev[1]); break
            prev = (u, v)
        z0 = A.to_pcm(A.imdct(np.where(p.mask, 0, Y), p.n)); S0, T0, _ = trace(p, z0, 1)
        rows.append(dict(kind=kd, name=nm, rho=rho, noise_break_snr=brk, zero_snr=snr(x, z0), zero_traced=S0 > T0, zero_pesq=pesq_(x, z0, fs), zero_nmr=nmr(x, z0, fs)[0]))
    return rows
if __name__ == '__main__': pmap(one, data.corpus()[::4], 'e7_share_removal.jsonl')
