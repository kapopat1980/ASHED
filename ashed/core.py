"""ASHED: recipient-traceable audio encryption (adaptive dual-variant spectral cells + AES-256-GCM)."""
import hashlib, hmac, json, struct
import numpy as np, numba as nb
from scipy.fft import dct
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.exceptions import InvalidTag, InvalidSignature

W = 8                                   # bins per tile
# ------------------------------------------------------------------ transform
def hop_for(fs): return 512 if fs <= 24000 else 1024

def mdct(x, M):
    """Orthonormal sine-window MDCT. Returns (frames, M). x is padded by one hop on both sides."""
    n = len(x); F = -(-n // M) + 1
    p = np.zeros((F + 1) * M); p[M:M + n] = x
    fr = np.lib.stride_tricks.sliding_window_view(p, 2 * M)[::M] * np.sin(np.pi * (np.arange(2 * M) + .5) / (2 * M))
    a, b, c, d = (fr[:, i * M // 2:(i + 1) * M // 2] for i in range(4))
    return dct(np.hstack([-c[:, ::-1] - d, a - b[:, ::-1]]), type=4, norm='ortho', axis=1)

def imdct(X, n):
    F, M = X.shape
    u = dct(X, type=4, norm='ortho', axis=1); h = M // 2
    r1, r2 = u[:, :h], u[:, h:]         # r1 = -c_r - d ; r2 = a - b_r
    fr = np.hstack([r2, -r2[:, ::-1], -r1[:, ::-1], -r1]) * np.sin(np.pi * (np.arange(2 * M) + .5) / (2 * M))
    out = np.zeros((F + 1) * M)
    out[:F * M] += fr[:, :M].ravel(); out[M:] += fr[:, M:].ravel()
    return out[M:M + n]

# ------------------------------------------------------------------ keys
def hkdf(key, info, n=32):
    prk = hmac.new(b'ASHED-v2', key, hashlib.sha256).digest(); o = t = b''; i = 1
    while len(o) < n:
        t = hmac.new(prk, t + info + bytes([i]), hashlib.sha256).digest(); o += t; i += 1
    return o[:n]

def prf_bytes(key, n):
    return Cipher(algorithms.AES(key), modes.CTR(bytes(16))).encryptor().update(bytes(n))

# ------------------------------------------------------------------ Rice coding
@nb.njit(cache=True)
def _put(buf, pos, val, nbits):
    for i in range(nbits - 1, -1, -1):
        if (val >> i) & 1: buf[pos >> 3] |= 128 >> (pos & 7)
        pos += 1
    return pos
@nb.njit(cache=True)
def _get(buf, pos, nbits):
    v = 0
    for _ in range(nbits):
        v = (v << 1) | ((buf[pos >> 3] >> (7 - (pos & 7))) & 1); pos += 1
    return v, pos
@nb.njit(cache=True)
def _cost(v, i0, i1, k):
    s = 0
    for i in range(i0, i1):
        u = (v[i] << 1) if v[i] >= 0 else ((-v[i]) << 1) - 1
        q = u >> k; s += (q + 1 + k) if q < 24 else 24 + 32
    return s
@nb.njit(cache=True)
def _bestk(v, i0, i1):
    m = 0.0
    for i in range(i0, i1): m += abs(v[i]) * 2
    m /= max(1, i1 - i0); k = 0
    while (1 << (k + 1)) < m + 1 and k < 30: k += 1
    b, bk = 1 << 60, k
    for kk in range(max(0, k - 1), min(30, k + 1) + 1):
        c = _cost(v, i0, i1, kk)
        if c < b: b, bk = c, kk
    return bk
@nb.njit(cache=True)
def rice_enc(v, groups, ks, buf):
    """groups: end index of every group. ks: forced parameters (or -1)."""
    pos = 0; i0 = 0
    for g in range(len(groups)):
        i1 = groups[g]; k = ks[g] if ks[g] >= 0 else _bestk(v, i0, i1)
        pos = _put(buf, pos, k, 5)
        for i in range(i0, i1):
            u = (v[i] << 1) if v[i] >= 0 else ((-v[i]) << 1) - 1
            q = u >> k
            if q < 24:
                pos = _put(buf, pos, ((1 << q) - 1) << 1, q + 1); pos = _put(buf, pos, u & ((1 << k) - 1), k)
            else:
                pos = _put(buf, pos, (1 << 24) - 1, 24); pos = _put(buf, pos, u, 32)
        i0 = i1
    return pos
@nb.njit(cache=True)
def rice_dec(buf, groups, n):
    v = np.zeros(n, np.int64); pos = 0; i0 = 0
    for g in range(len(groups)):
        i1 = groups[g]; k, pos = _get(buf, pos, 5)
        for i in range(i0, i1):
            q = 0
            while q < 24:
                b, pos = _get(buf, pos, 1)
                if b == 0: break
                q += 1
            if q < 24:
                r, pos = _get(buf, pos, k); u = (q << k) | r
            else: u, pos = _get(buf, pos, 32)
            v[i] = (u >> 1) if (u & 1) == 0 else -((u + 1) >> 1)
        i0 = i1
    return v
def renc(v, groups, ks=None):
    v = np.ascontiguousarray(v, np.int64)
    ks = np.full(len(groups), -1, np.int64) if ks is None else ks
    b = np.zeros(len(v) * 8 + len(groups) + 8, np.uint8)
    n = rice_enc(v, np.asarray(groups, np.int64), ks, b)
    return b[:(n + 7) // 8].tobytes()

# ------------------------------------------------------------------ marking plan
class Plan:
    """Everything the publisher can recompute from (audio, master key, parameters)."""
    def __init__(s, x, fs, key, cid, rho=.10, alpha=.03, cells=32, select='energy', amp='adaptive',
                 fmin=200., fmax=7000., seg_s=1.0, bias='uniform', tcut=.01, signs=None, full=False, tc=10.):
        s.x = np.asarray(x); s.fs = fs; s.key = key; s.cid = cid; s.n = len(x); s.M = M = hop_for(fs)
        s.par = dict(rho=rho, alpha=alpha, cells=cells, select=select, amp=amp, fmin=fmin, fmax=fmax, seg_s=seg_s, bias=bias)
        s.X = mdct(s.x.astype(float), M); F = s.F = s.X.shape[0]; B = s.B = M // W
        s.S = max(1, int(round(seg_s * fs / M))); s.nseg = -(-F // s.S); s.C = cells; s.ncell = s.nseg * cells
        E = (s.X.reshape(F, B, W) ** 2).mean(2); s.E = E
        P = np.pad(E, ((1, 1), (0, 0)), mode='edge')          # temporal cap against pre-echo
        a = alpha * np.sqrt(np.minimum(E, tc * np.minimum(P[:-2], P[2:])))
        df = fs / 2 / B; lo = np.arange(B) * df; elig = (lo >= fmin) & (lo + df <= fmax)
        ok = elig[None] & (a >= .5)
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(hkdf(key, b'plan' + cid, 16), 'big')))
        s.cell = np.full((F, B), -1, np.int32)
        for j in range(s.nseg):
            f0 = j * s.S; e = E[f0:f0 + s.S]; o = ok[f0:f0 + s.S].ravel(); idx = np.flatnonzero(o)
            m = len(idx) if full else min(len(idx), int(round(rho * e.size)))
            ee = e.ravel()[idx]
            if select == 'energy': idx = idx[np.argsort(-ee, kind='stable')[:m]]
            else:
                idx = rng.permutation(idx)[:m]; idx = idx[np.argsort(-e.ravel()[idx], kind='stable')]
            ce = np.concatenate([rng.permutation(cells) for _ in range(-(-m // cells))])[:m] if m else np.zeros(0, int)
            r, b = np.unravel_index(idx, e.shape); s.cell[f0 + r, b] = j * cells + ce
        sel = s.cell >= 0
        if amp == 'flat': a = np.where(sel, np.sqrt((a[sel] ** 2).mean()) if sel.any() else 0, 0)
        s.a = np.where(sel, a, 0.)
        if signs is None:
            bits = np.unpackbits(np.frombuffer(prf_bytes(hkdf(key, b'sign' + cid), F * M // 8 + 1), np.uint8))[:F * M]
        else: bits = signs(F * M)
        s.sg = (2. * bits - 1).reshape(F, B, W)
        D = (s.a[..., None] * s.sg).reshape(F, M)
        s.q0 = np.rint(s.X - D).astype(np.int64); s.q1 = np.rint(s.X + D).astype(np.int64)
        s.mask = np.repeat(sel, W, 1)
        s.mid = (s.q0 + s.q1) / 2.; s.d = (s.q1 - s.q0) / 2.
        u = np.frombuffer(prf_bytes(hkdf(key, b'bias' + cid), 8 * s.ncell), '<u8') / 2. ** 64
        if bias == 'uniform': s.p = np.full(s.ncell, .5)
        else:
            t = np.arcsin(np.sqrt(tcut)); s.p = np.sin(t + u * (np.pi / 2 - 2 * t)) ** 2
    def code(s, uid):
        u = np.frombuffer(prf_bytes(hkdf(s.key, b'code' + s.cid + struct.pack('<Q', uid)), 8 * s.ncell), '<u8') / 2. ** 64
        return (u < s.p).astype(np.int8)
    def render(s, c):
        """Audio a recipient with code c obtains (same arithmetic as the decryptor)."""
        b = np.repeat(np.where(s.cell >= 0, c[np.maximum(s.cell, 0)], 0), W, 1)
        return to_pcm(imdct(np.where(b == 1, s.q1, s.q0).astype(float), s.n))

def to_pcm(y): return np.clip(np.rint(y), -32768, 32767).astype(np.int16)

# ------------------------------------------------------------------ container
def _base_groups(sel):                    # groups of one band x 8 frames, dual tiles removed
    S, B = sel.shape; o = []; e = 0
    for f in range(0, S, 8):
        e = e + W * (~sel[f:f + 8]).sum(0).cumsum(); o.append(e); e = e[-1]
    return np.concatenate(o)
def _base_order(sel):
    S, B = sel.shape; o = []
    for f in range(0, S, 8):
        b, r = np.nonzero(~sel[f:f + 8].T); o.append((r + f) * B + b)
    return np.concatenate(o)
def _pad(b, m): n = len(b) + 4; return struct.pack('<I', len(b)) + b + bytes(-n % m)
def _unpad(b): return b[4:4 + struct.unpack('<I', b[:4])[0]]

def seal(pl, sk, pad=256):
    cid = pl.cid; F, M, B, S, C = pl.F, pl.M, pl.B, pl.S, pl.C
    kb = AESGCM(hkdf(pl.key, b'base' + cid)); parts = []; hashes = []
    order = np.unpackbits(np.frombuffer(prf_bytes(hkdf(pl.key, b'slot' + cid), pl.ncell // 8 + 1), np.uint8))[:pl.ncell]
    ck = prf_bytes(hkdf(pl.key, b'cell' + cid), 64 * pl.ncell)
    q0 = pl.q0.reshape(F, B, W); q1 = pl.q1.reshape(F, B, W)
    for j in range(pl.nseg):
        sl = slice(j * S, min(F, (j + 1) * S)); ce = pl.cell[sl]; sel = ce >= 0
        v = q0[sl].reshape(-1, W)[_base_order(sel)]
        lab = np.where(sel, ce - j * C, 255).astype(np.uint8)
        pt = np.packbits(sel).tobytes() + lab[sel].tobytes() + renc(v.ravel(), _base_groups(sel))
        nonce = struct.pack('<IQ', 0, j)
        seg = [kb.encrypt(nonce, _pad(pt, pad), cid + b'B' + struct.pack('<II', j, pl.nseg))]
        fl = ce.ravel(); s0 = q0[sl].reshape(-1, W); s1 = q1[sl].reshape(-1, W)
        for c in range(C):
            i = j * C + c; t = np.flatnonzero(fl == i); g = np.arange(1, len(t) + 1) * W
            ks = np.array([_bestk(np.concatenate([s0[u], s1[u]]), 0, 2 * W) for u in t], np.int64)
            e = [renc(s0[t].ravel(), g, ks), renc(s1[t].ravel(), g, ks)]
            m = max(map(len, e)); e = [struct.pack('<H', len(z)) + z + bytes(m - len(z)) for z in e]
            for slot in (0, 1):
                b = slot ^ int(order[i]); key = ck[64 * i + 32 * b:64 * i + 32 * b + 32]
                seg.append(AESGCM(key).encrypt(bytes(12), e[b], cid + b'C' + struct.pack('<IB', i, slot)))
        parts.append(seg); hashes.append(hashlib.sha3_256(b''.join(struct.pack('<I', len(z)) + z for z in seg)).digest())
    head = cid + json.dumps(dict(v=2, n=pl.n, fs=pl.fs, M=M, S=S, C=C, nseg=pl.nseg)).encode() + b'\0' + b''.join(hashes)
    return dict(head=head, sig=sk.sign(head), parts=parts)

def issue(pl, uid):
    """Key bundle of one recipient: base key plus one cell key (and its slot) per cell."""
    c = pl.code(uid); ck = prf_bytes(hkdf(pl.key, b'cell' + pl.cid), 64 * pl.ncell)
    order = np.unpackbits(np.frombuffer(prf_bytes(hkdf(pl.key, b'slot' + pl.cid), pl.ncell // 8 + 1), np.uint8))[:pl.ncell]
    return dict(base=hkdf(pl.key, b'base' + pl.cid), slot=(c ^ order).astype(np.uint8),
                keys=[ck[64 * i + 32 * int(b):64 * i + 32 * int(b) + 32] for i, b in enumerate(c)])

def open_(ct, kb, pk):
    """Returns (pcm, bad segments). Raises InvalidSignature if the header is not the publisher's."""
    pk.verify(ct['sig'], ct['head']); cid = ct['head'][:16]
    e = ct['head'].index(b'}', 16); h = json.loads(ct['head'][16:e + 1]); hs = ct['head'][e + 2:]
    M, S, C, nseg, n = h['M'], h['S'], h['C'], h['nseg'], h['n']; B = M // W
    F = -(-n // M) + 1; Q = np.zeros((F, B, W), np.int64); bad = []; gb = AESGCM(kb['base'])
    for j in range(nseg):
        try:
            seg = ct['parts'][j]; sl = slice(j * S, min(F, (j + 1) * S)); Sf = sl.stop - sl.start
            if len(seg) != 1 + 2 * C or hashlib.sha3_256(b''.join(struct.pack('<I', len(z)) + z for z in seg)).digest() != hs[32 * j:32 * j + 32]:
                bad.append(j); continue
            pt = _unpad(gb.decrypt(struct.pack('<IQ', 0, j), seg[0], cid + b'B' + struct.pack('<II', j, nseg)))
            nb_ = (Sf * B + 7) // 8; sel = np.unpackbits(np.frombuffer(pt[:nb_], np.uint8))[:Sf * B].astype(bool)
            k = int(sel.sum()); lab = np.frombuffer(pt[nb_:nb_ + k], np.uint8); sm = sel.reshape(Sf, B)
            out = np.zeros((Sf * B, W), np.int64); o = _base_order(sm); g = _base_groups(sm)
            out[o] = rice_dec(np.frombuffer(pt[nb_ + k:] + bytes(8), np.uint8), g, len(o) * W).reshape(-1, W)
            pos = np.flatnonzero(sel)
            for c in range(C):
                i = j * C + c; t = pos[lab == c]; slot = int(kb['slot'][i])
                z = AESGCM(kb['keys'][i]).decrypt(bytes(12), seg[1 + 2 * c + slot], cid + b'C' + struct.pack('<IB', i, slot))
                if len(t): out[t] = rice_dec(np.frombuffer(z[2:] + bytes(8), np.uint8), np.arange(1, len(t) + 1) * W, len(t) * W).reshape(-1, W)
            Q[sl] = out.reshape(Sf, B, W)
        except (InvalidTag, IndexError): bad.append(j)
    return to_pcm(imdct(Q.reshape(F, M).astype(float), n)), bad

def size(ct): return len(ct['head']) + 64 + sum(len(z) + 4 for s in ct['parts'] for z in s)

# ------------------------------------------------------------------ tracing
def align(x, y, maxlag=None):
    """Integer lag of y against x by FFT cross-correlation; returns y re-cut to len(x)."""
    n = len(x); L = 1 << int(np.ceil(np.log2(n + len(y))))
    c = np.fft.irfft(np.fft.rfft(y, L) * np.conj(np.fft.rfft(x, L)), L); k = int(np.argmax(np.abs(c)))
    if k > L // 2: k -= L
    o = np.zeros(n); a = max(0, k); b = min(len(y), n + k)
    if b <= a: return o, np.zeros(n, bool), 0
    o[a - k:b - k] = y[a:b]
    cov = np.zeros(n, bool); cov[a - k:b - k] = True
    return o, cov, k

def channel(x, y, fs, len_s=.3, pre=64):
    """Regularised least-squares FIR estimate (as a spectrum) of the path from x to y."""
    n = len(x); L = 1 << int(np.ceil(np.log2(2 * n))); X = np.fft.rfft(x, L); Y = np.fft.rfft(y, L); P = np.abs(X) ** 2
    h = np.fft.irfft(Y * np.conj(X) / (P + 1e-3 * P.mean()), L); m = int(len_s * fs)
    h[m:L - pre] = 0; return np.fft.rfft(h), L

def evidence(pl, y, do_align=True, cov=None, reverb=False):
    """Soft evidence in (-1, 1) for every cell, from the received audio and the publisher's plan."""
    x = pl.x.astype(float); y = np.asarray(y, float)
    if do_align: y, cov, _ = align(x, y)
    elif cov is None: cov = np.ones(pl.n, bool)
    F, M, B = pl.F, pl.M, pl.B; sel = pl.cell >= 0; d = pl.d.reshape(F, B, W); mid = pl.mid.reshape(F, B, W)
    c = np.zeros((F + 1) * M, bool); c[M:M + pl.n] = cov; c[:M] = True; c[M + pl.n:] = True
    c = c.reshape(F + 1, M).all(1); use = sel & (c[:-1] & c[1:])[:, None]; e = np.zeros(pl.ncell)
    if not use.any(): return e
    if reverb:                            # matched filter through the estimated acoustic path
        xm = imdct(pl.mid, pl.n) * cov; H, L = channel(xm, y, pl.fs)
        r = y - np.fft.irfft(np.fft.rfft(xm, L) * H, L)[:pl.n] * cov
        r = mdct(np.fft.irfft(np.fft.rfft(r, L) * np.conj(H), L)[:pl.n], M).reshape(F, B, W); g = np.ones(B)
        dd = np.zeros((F, M)); dd[:] = pl.d; e2 = mdct(np.fft.irfft(np.abs(H) ** 2 * np.fft.rfft(imdct(dd, pl.n), L), L)[:pl.n], M).reshape(F, B, W)
        gg = (e2 * d * use[..., None]).sum((0, 2)) / ((d ** 2 * use[..., None]).sum((0, 2)) + 1e-9); g = np.maximum(gg, 0)
    else:
        Yt = mdct(y, M).reshape(F, B, W)
        g = (Yt * mid * use[..., None]).sum((0, 2)) / ((mid ** 2 * use[..., None]).sum((0, 2)) + 1e-9); r = Yt - g[None, :, None] * mid
    r2 = (r ** 2).mean(2); band = (r2 * use).sum(0) / np.maximum(use.sum(0), 1)
    v = .5 * r2 + .5 * band[None] + 1e-6
    np.add.at(e, pl.cell[use], ((r * d).sum(2) * g[None] / v)[use])
    return np.tanh(e)

LN = np.log(1e6) + np.log(1e6)            # one million recipients, family-wise error 1e-6
def umap(p): return np.sqrt((1 - p) / p), -np.sqrt(p / (1 - p))
def scores(e, p, codes):
    u1, u0 = umap(p); return np.where(codes, u1, u0) @ e
def threshold(e, p, lneps):
    """Smallest tau with the Chernoff bound P(S_innocent >= tau | audio) <= exp(-lneps)."""
    u1, u0 = umap(p)
    if not np.any(e): return np.inf
    th = np.geomspace(1e-4, 50, 600)[:, None]
    L = np.logaddexp(np.log(p) + th * e * u1, np.log1p(-p) + th * e * u0).sum(1)
    return float(np.min((L + lneps) / th[:, 0]))

def resync(x, y, fs, span=.02, step=.001):
    """Undo offset and constant speed change. Returns (y on the grid of x, coverage)."""
    from scipy.interpolate import CubicSpline
    from scipy.signal import resample_poly
    x = np.asarray(x, float); y = np.asarray(y, float); q = max(1, fs // 4000)
    xs, ys = resample_poly(x, 1, q), resample_poly(y, 1, q); f = fs / q
    xs = np.diff(xs, prepend=0); ys = np.diff(ys, prepend=0)
    L = 1 << int(np.ceil(np.log2(len(xs) + 6 * f))); X = np.conj(np.fft.rfft(xs, L)); best = (-1,)
    t = np.arange(len(ys), dtype=float); w = int(min(5 * f, len(ys) * .9))
    for rate in np.arange(-span, span + 1e-9, step):
        z = np.interp(np.arange(0, len(ys) * (1 - abs(rate)) - 1) * (1 + rate), t, ys); s = 0; pk = []
        for a in range(0, max(1, len(z) - w + 1), w):
            c = np.abs(np.fft.irfft(np.fft.rfft(z[a:a + w], L) * X, L)); k = int(np.argmax(c)); s += c[k] / (np.linalg.norm(z[a:a + w]) + 1e-9)
            off = -k if k <= L // 2 else L - k; pk.append((c[k], off - a))          # x index of z[0]
        if s > best[0]: best = (s, rate, max(pk)[1])
    _, rate, o = best; b = 1 + rate; a = -o * q * b                                  # y index = a + b * (x index)
    cs = CubicSpline(np.arange(len(y)), y); g = np.arange(len(x), dtype=float)
    def warp(a, b): p = a + b * g; v = (p >= 0) & (p <= len(y) - 1); z = np.zeros(len(x)); z[v] = cs(p[v]); return z, v
    for win, ml in ((.5, .08), (1., .02), (1., .003), (2., .0005)):
        z, v = warp(a, b); W_, m = int(win * fs), max(8, int(ml * fs)); ok = np.flatnonzero(v)
        if len(ok) < W_ + 2 * m + 10: break
        LL = 1 << int(np.ceil(np.log2(W_ + 4 * m))); T = []
        for s0 in np.linspace(ok[0] + m, ok[-1] - W_ - m, 60).astype(int):
            s = np.diff(x[s0:s0 + W_ + 1]); u = np.diff(z[s0 - m:s0 + W_ + m + 1])
            if s0 < m or len(s) < W_ or len(u) < W_ + 2 * m or (s ** 2).sum() < W_: continue
            c = np.fft.irfft(np.fft.rfft(u, LL) * np.conj(np.fft.rfft(s, LL)), LL)[:2 * m + 1]; k = int(np.argmax(c))
            qn = c[k] / (np.linalg.norm(s) * np.linalg.norm(u) + 1e-9)
            if 0 < k < 2 * m and qn > .1:
                den = c[k - 1] - 2 * c[k] + c[k + 1]; T.append((s0 + W_ / 2, k - m + (.5 * (c[k - 1] - c[k + 1]) / den if den else 0)))
        if len(T) < 4: continue
        T = np.array(T); i, j = np.triu_indices(len(T), 1); sl = (T[j, 1] - T[i, 1]) / (T[j, 0] - T[i, 0] + 1e-9)
        sl = sl[np.abs(sl) < 3 * step]
        if not len(sl): continue
        db = np.median(sl); da = np.median(T[:, 1] - db * T[:, 0]); a += b * da; b *= 1 + db
    return warp(a, b)

def trace(pl, y, uids, lneps=None):
    """Three receivers (plain, resynchronised, reverberant path) with a union bound. Returns (scores, tau, receiver)."""
    lneps = (LN if lneps is None else lneps) + np.log(3); C = np.array([pl.code(u) for u in np.atleast_1d(uids)]); best = None
    for name in ('plain', 'resync', 'path'):
        if name == 'resync': z, cov = resync(pl.x, y, pl.fs); e = evidence(pl, z, False, cov)
        else: e = evidence(pl, y, reverb=name == 'path')
        t = threshold(e, pl.p, lneps); s = scores(e, pl.p, C)
        if best is None or s.max() / t > best[0].max() / best[1]: best = (s, t, name)
        if s.max() > t: break
    return best
