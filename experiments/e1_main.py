"""Quality, size, time and tracing under single-copy attacks; proposed scheme, ablations and baselines at matched SNR."""
from lib import *
SK = A.Ed25519PrivateKey.from_private_bytes(bytes(32)); FULL = ATT; PART = ['none', 'noise_20', 'noise_10', 'mp3_64', 'mp3_32', 'aac_32', 'opus_16', 'lowpass_4k', 'room', 'speed_1', 'crop_5']
def flac(x, fs):
    with tempfile.TemporaryDirectory() as d:
        sf.write(d + '/a.wav', x, fs, subtype='PCM_16'); subprocess.run(['ffmpeg', '-v', 'error', '-i', d + '/a.wav', '-compression_level', '8', d + '/a.flac'], check=True); return os.path.getsize(d + '/a.flac')
def one(c):
    kd, nm, x, fs = c; rows = []; k, cid = key(nm); p = A.Plan(x, fs, k, cid); y = p.render(p.code(1)); t0 = snr(x, y)
    M = {'ashed': p, 'dual_all': matched(x, fs, nm, t0, rho=1, full=True), 'random_tiles': matched(x, fs, nm, t0, select='random'),
         'flat_amp': matched(x, fs, nm, t0, amp='flat'), 'lut': LUT(x, fs, nm, t0)}; M['lut_nmr'] = lut_nmr(x, fs, nm, t0, nmr(x, y, fs)[0])
    for m, q in M.items():
        z = y if m == 'ashed' else q.render(1) if m[:3] == 'lut' else q.render(q.code(1))
        n, fr = nmr(x, z, fs); r = dict(exp='quality', kind=kd, name=nm, method=m, fs=fs, pcm=2 * len(x), snr=snr(x, z), nmr=n, audible=fr, pesq=pesq_(x, z, fs))
        if m[:3] != 'lut':
            a = time.time(); ct = A.seal(q, SK); b = time.time(); kb = A.issue(q, 1); d = time.time(); o, bad = A.open_(ct, kb, SK.public_key()); e = time.time()
            assert not bad and np.array_equal(o, z), (nm, m)
            r.update(size=A.size(ct), tseal=b - a, topen=e - d, ncell=q.ncell, alpha=q.par['alpha'], share=float((q.cell >= 0).mean()), esel=float(q.E[q.cell >= 0].sum() / q.E.sum()), keyb=32 * (q.ncell + 1) + q.ncell // 8)
        if m == 'ashed':
            r['flac'] = flac(x, fs); r['size1k'] = A.size(A.seal(q, SK, pad=1024)); a = time.time(); A.Plan(x, fs, k, cid); r['tplan'] = time.time() - a
            L = [len(s[0]) for s in ct['parts'][:-1]]; r['base_min'] = min(L); r['base_max'] = max(L); r['size_const'] = A.size(ct) + sum(max(L) - v for v in L)
        rows.append(r)
        for a in (FULL if m == 'ashed' else PART):
            g = np.random.default_rng(seed(nm, a)); w = attack(a, z, fs, g); 
            S, T, rc = q.trace(w, 1, fs) if m[:3] == 'lut' else trace(q, w, 1)
            rows.append(dict(exp='attack', kind=kd, name=nm, method=m, attack=a, S=S, tau=T, rec=rc))
    return rows
if __name__ == '__main__': pmap(one, data.corpus(), 'e1_main.jsonl')
