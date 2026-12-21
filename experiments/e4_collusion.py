"""Coalitions of K recipients on 180 s recordings; uniform against arcsine-biased codes."""
from lib import *
def items():
    o = [('speech', s, *data.speech(s, 180)) for s in data.speakers()[:12]]
    return o + [('music', k, *data.music(k)) for k in ('fishin', 'sugarplum')]
def one(c):
    kd, nm, x, fs = c; k, cid = key(nm); rows = []
    for bias in ('uniform', 'arcsine'):
        p = A.Plan(x, fs, k, cid, bias=bias)
        for K in (1, 2, 3, 4, 5, 6):
            g = np.random.default_rng(seed(nm, K)); U = [int(u) for u in g.integers(1, 2 ** 40, K)]; cs = np.array([p.code(u) for u in U]); one_ = cs.sum(0)
            tie = g.integers(0, 2, p.ncell); maj = np.where(2 * one_ == K, tie, 2 * one_ > K).astype(np.int8); mino = np.where((one_ == 0) | (one_ == K), maj, np.where(2 * one_ == K, tie, 2 * one_ < K)).astype(np.int8)
            pick = cs[g.integers(0, K, p.ncell), np.arange(p.ncell)]
            Y = {'average': lambda: np.rint(np.mean([p.render(q).astype(float) for q in cs], 0)), 'majority': lambda: p.render(maj), 'minority': lambda: p.render(mino), 'interleave': lambda: p.render(pick)}
            for a, f in Y.items():
                if K == 1 and a != 'average': continue
                y = f()
                for post in ('none', 'mp3_64'):
                    w = y if post == 'none' else ff(A.to_pcm(y), fs, 'mp3', ['-c:a', 'libmp3lame', '-b:a', '64k']); e = A.evidence(p, w); T = A.threshold(e, p.p, A.LN + np.log(3))
                    s = A.scores(e, p.p, cs); inn = A.scores(e, p.p, g.random((5000, p.ncell)) < p.p)
                    rows.append(dict(kind=kd, name=nm, bias=bias, K=K, attack=a, post=post, tau=T, best=float(s.max()), caught=int((s > T).sum()), innocent_max=float(inn.max()), ncell=p.ncell))
    return rows
if __name__ == '__main__': pmap(one, items(), 'e4_collusion.jsonl')
