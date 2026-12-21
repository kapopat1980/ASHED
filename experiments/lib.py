import os, sys, subprocess, tempfile, json, time, hashlib
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, soundfile as sf
from scipy.signal import resample_poly, fftconvolve, firwin
import ashed.core as A, data
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
def seed(*a): return int.from_bytes(hashlib.sha256(repr(a).encode()).digest()[:8], 'big')
def key(name): return hashlib.sha256(b'k' + name.encode()).digest(), hashlib.sha256(b'c' + name.encode()).digest()[:16]
def snr(x, y): x = x.astype(float); return 10 * np.log10((x ** 2).sum() / max(1e-9, ((y - x) ** 2).sum()))
def matched(x, fs, name, target, **kw):
    """Plan whose rendered copy has the target SNR (mark strength rescaled)."""
    k, c = key(name); a = .03
    for _ in range(14):
        p = A.Plan(x, fs, k, c, alpha=a, **kw); s = snr(x, p.render(p.code(1)))
        if abs(s - target) < .1: break
        a = float(np.clip(a * 10 ** ((s - target) / 20), 1e-4, .95))
    return p
# ---------------------------------------------------------------- attacks
def ff(y, fs, ext, args):
    with tempfile.TemporaryDirectory() as d:
        sf.write(d + '/a.wav', y, fs, subtype='PCM_16')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', d + '/a.wav', *args, d + '/b.' + ext], check=True)
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', d + '/b.' + ext, '-ar', str(fs), '-ac', '1', '-c:a', 'pcm_s16le', d + '/c.wav'], check=True)
        return sf.read(d + '/c.wav', dtype='int16')[0].astype(float)
def noise(y, db, r): y = y.astype(float); return y + r.standard_normal(len(y)) * np.sqrt((y ** 2).mean() / 10 ** (db / 10))
def rir(fs, r, rt=.3):
    n = int(rt * fs); h = r.standard_normal(n) * 10 ** (-3 * np.arange(n) / n); h[0] = 0; h /= np.linalg.norm(h); h[0] = 1; return h   # direct-to-reverberant ratio 0 dB
def rms(y, t): return y * np.sqrt((t.astype(float) ** 2).mean() / max(1e-9, (y ** 2).mean()))
def attack(name, y, fs, r):
    y = np.asarray(y); p = name.split('_')
    if name == 'none': return y.astype(float)
    if p[0] == 'noise': return A.to_pcm(noise(y, float(p[1]), r)).astype(float)
    if p[0] == 'mp3': return ff(y, fs, 'mp3', ['-c:a', 'libmp3lame', '-b:a', p[1] + 'k'])
    if p[0] == 'aac': return ff(y, fs, 'm4a', ['-c:a', 'aac', '-b:a', p[1] + 'k'])
    if p[0] == 'opus': return ff(y, fs, 'opus', ['-c:a', 'libopus', '-b:a', p[1] + 'k'])
    if name == 'lowpass_4k': return fftconvolve(y.astype(float), firwin(301, 4000 / (fs / 2)), 'same')
    if name == 'resample_8k':
        g = np.gcd(fs, 8000); z = resample_poly(y.astype(float), 8000 // g, fs // g); return resample_poly(z, fs // g, 8000 // g)[:len(y)]
    if name == 'quant_8bit': return np.rint(y / 256.) * 256
    if name == 'gain_half': return np.rint(y * .5)
    if name == 'room': return A.to_pcm(noise(rms(fftconvolve(y.astype(float), rir(fs, r))[:len(y)], y), 20, r)).astype(float)
    if name == 'speed_1':
        t = np.arange(int(len(y) / 1.01)) * 1.01; from scipy.interpolate import CubicSpline
        return np.rint(CubicSpline(np.arange(len(y)), y.astype(float))(t))
    if p[0] == 'crop': n = int(float(p[1]) * fs); a = int(r.integers(0, len(y) - n)); return y[a:a + n].astype(float)
    raise ValueError(name)
ATT = ['none', 'noise_30', 'noise_20', 'noise_10', 'mp3_128', 'mp3_64', 'mp3_32', 'aac_64', 'aac_32', 'opus_32', 'opus_16', 'lowpass_4k', 'resample_8k', 'quant_8bit', 'gain_half', 'room', 'speed_1', 'crop_10', 'crop_5']
def trace(p, y, uid, fs=None):
    s, t, r = A.trace(p, y, uid); return float(s[0]), float(min(t, 1e9)), r
# ---------------------------------------------------------------- perceptual noise-to-mask ratio (Johnston-type model)
def nmr(x, y, fs):
    N = 2048 if fs > 24000 else 1024; H = N // 2; w = np.hanning(N)
    fr = lambda z: np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(z.astype(float), N)[::H] * w, axis=1)) ** 2 / (w ** 2).sum()
    P, Q = fr(x), fr(y.astype(float) - x); f = np.arange(N // 2 + 1) * fs / N
    bk = (13 * np.arctan(.00076 * f) + 3.5 * np.arctan((f / 7500) ** 2)).astype(int); nb = bk.max() + 1; G = np.eye(nb)[bk]
    Pb, Qb = P @ G, Q @ G; d = np.arange(nb)[:, None] - np.arange(nb)[None] + .474
    SF = 10 ** ((15.81 + 7.5 * d - 17.5 * np.sqrt(1 + d ** 2)) / 10); C = (Pb @ SF.T) / SF.sum(1)
    sfm = 10 * (np.log10(P + 1e-12).mean(1) - np.log10(P.mean(1) + 1e-12)); tn = np.minimum(sfm / -60, 1)[:, None]
    off = tn * (14.5 + np.arange(nb)[None] + 1) + (1 - tn) * 5.5; fk = np.maximum(f, 50) / 1000
    ath = 3.64 * fk ** -.8 - 6.5 * np.exp(-.6 * (fk - 3.3) ** 2) + 1e-3 * fk ** 4
    T = np.maximum(C * 10 ** (-off / 10), (10 ** ((np.minimum(ath, 90) - 90) / 10) * 32768 ** 2 / 2 / (N // 2)) @ G)
    act = Pb.sum(1) > N; r = Qb / T; return float(10 * np.log10(r[act].mean() + 1e-30)), float((r[act].max(1) > 1).mean())
def lut_nmr(x, fs, name, snr0, n0):
    """Look-up-table mark weakened until its noise-to-mask ratio equals that of the proposed scheme."""
    lo, hi = snr0, snr0 + 70
    for _ in range(9):
        m = (lo + hi) / 2; L = LUT(x, fs, name, m); lo, hi = (m, hi) if nmr(x, L.render(1), fs)[0] > n0 else (lo, m)
    return L
def pesq_(x, y, fs):
    if fs != 16000: return None
    from pesq import pesq; return float(pesq(fs, x[:20 * fs], y[:20 * fs], 'wb'))
# ---------------------------------------------------------------- look-up-table spread spectrum (Celik et al. 2008)
class LUT:
    T, S = 2 ** 14, 4
    def __init__(s, x, fs, name, target):
        r = np.random.default_rng(seed('lut', name)); s.x = x; s.name = name; s.ix = r.integers(0, s.T, (len(x), s.S), dtype=np.int32)
        s.sw = np.sqrt((x.astype(float) ** 2).mean() / 10 ** (target / 10) / s.S)
    def W(s, u): return np.random.default_rng(seed('lutw', s.name, u)).standard_normal(s.T) * s.sw
    def render(s, u): return A.to_pcm(s.x + s.W(u)[s.ix].sum(1))
    def trace(s, y, u, fs):
        x = s.x.astype(float); w = s.W(u); best = None; y = np.asarray(y, float)
        for m in ('plain', 'resync', 'path'):
            if m == 'resync': z, cov = A.resync(x, y, fs)
            else: z, cov, _ = A.align(x, y)
            if m == 'path':
                H, L = A.channel(x * cov, z, fs); r = z - np.fft.irfft(np.fft.rfft(x * cov, L) * H, L)[:len(x)] * cov; r = np.fft.irfft(np.fft.rfft(r, L) * np.conj(H), L)[:len(x)]
            else: g = (x * z)[cov].sum() / ((x * x)[cov].sum() + 1e-9); r = np.where(cov, z - g * x, 0) * np.sign(g)
            h = sum(np.bincount(s.ix[:, k], r, s.T) for k in range(s.S)); S, t = float(w @ h), float(np.sqrt(2 * (A.LN + np.log(3))) * s.sw * np.linalg.norm(h) + 1e-9)   # same bound
            if best is None or S / t > best[0] / best[1]: best = (S, t, m)
            if S > t: break
        return best
def pmap(f, items, out, procs=2):
    import multiprocessing as mp; t = time.time()
    if os.environ.get('SMOKE'): items = items[::47]; out = 'smoke_' + out
    with mp.get_context('fork').Pool(procs) as P, open(os.path.join(RES, out), 'w') as o:
        for i, rows in enumerate(P.imap_unordered(f, items)):
            for q in rows: o.write(json.dumps(q) + '\n')
            o.flush()
            if i % 10 == 0: print(out, i + 1, '/', len(items), round(time.time() - t), 's', flush=True)
