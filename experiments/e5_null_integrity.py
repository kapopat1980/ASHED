"""Innocent scores against the bound; container tampering."""
from lib import *
SK = A.Ed25519PrivateKey.from_private_bytes(bytes(32)); PK = SK.public_key()
def one(c):
    kd, nm, x, fs = c; k, cid = key(nm); rows = []; g = np.random.default_rng(seed(nm, 'null'))
    for bias in ('uniform', 'arcsine'):
        p = A.Plan(x, fs, k, cid, bias=bias); y = p.render(p.code(1))
        for a in ('none', 'opus_16', 'room'):
            e = A.evidence(p, attack(a, y, fs, np.random.default_rng(seed(nm, a)))); s = np.concatenate([A.scores(e, p.p, g.random((20000, p.ncell), np.float32) < p.p) for _ in range(5)])
            r = dict(exp='null', kind=kd, name=nm, bias=bias, attack=a, n=len(s))
            for q in (1, 2, 3, 4, 5): r[f'e{q}'] = int((s >= A.threshold(e, p.p, q * np.log(10))).sum())
            rows.append(r)
        e = A.evidence(p, x); rows.append(dict(exp='unmarked', kind=kd, name=nm, bias=bias, S=float(A.scores(e, p.p, p.code(1))), tau=min(1e9, A.threshold(e, p.p, A.LN))))
    p = A.Plan(x, fs, k, cid); ct = A.seal(p, SK); kb = A.issue(p, 1); ref, _ = A.open_(ct, kb, PK); ct2 = A.seal(A.Plan(x, fs, k, bytes(16)), SK)
    cp = lambda: dict(head=ct['head'], sig=ct['sig'], parts=[list(s) for s in ct['parts']])
    def go(tag, t, want):
        try: z, bad = A.open_(t, kb, PK); ok = bad == want
        except A.InvalidSignature: ok = want == 'sig'; z = None
        rows.append(dict(exp='tamper', name=nm, kind=kd, test=tag, ok=bool(ok)))
        return z
    for _ in range(40):
        t = cp(); j = int(g.integers(p.nseg)); i = int(g.integers(len(t['parts'][j]))); b = bytearray(t['parts'][j][i]); q = int(g.integers(len(b) * 8)); b[q >> 3] ^= 1 << (q & 7); t['parts'][j][i] = bytes(b); z = go('bit flip', t, [j])
        a, e = max(0, (j * p.S - 1) * p.M), min(p.n, ((j + 1) * p.S) * p.M); o = np.ones(p.n, bool); o[a:e] = False; rows.append(dict(exp='spread', name=nm, kind=kd, ok=bool(np.array_equal(z[o], ref[o]))))
    for _ in range(10):
        j = int(g.integers(p.nseg - 1)); t = cp(); t['parts'][j], t['parts'][j + 1] = t['parts'][j + 1], t['parts'][j]; go('swap segments', t, [j, j + 1])
        t = cp(); j = int(g.integers(p.nseg)); t['parts'][j] = list(ct2['parts'][j]); go('splice from another container', t, [j])
        t = cp(); c_ = int(g.integers(p.C)); s = t['parts'][j]; s[1 + 2 * c_], s[2 + 2 * c_] = s[2 + 2 * c_], s[1 + 2 * c_]; go('swap the two variants of a cell', t, [j])
        t = cp(); j = int(g.integers(1, p.nseg)); t['parts'] = t['parts'][:j]; go('truncate', t, list(range(j, p.nseg)))
        t = cp(); h = bytearray(t['head']); q = int(g.integers(len(h) * 8)); h[q >> 3] ^= 1 << (q & 7); t['head'] = bytes(h); go('edit header', t, 'sig')
    return rows
if __name__ == '__main__': pmap(one, data.corpus(), 'e5_null_integrity.jsonl')
