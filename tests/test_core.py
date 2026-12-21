"""Self-contained checks on synthetic audio: python tests/test_core.py"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, ashed.core as A
r = np.random.default_rng(0); fs = 16000; t = np.arange(10 * fs) / fs
x = A.to_pcm(6000 * np.sin(2 * np.pi * (300 * t + 40 * np.sin(3 * t))) * (1 + np.sin(2 * t)) / 2 + 800 * r.standard_normal(len(t)))
assert np.abs(A.imdct(A.mdct(x.astype(float), 512), len(x)) - x).max() < 1e-8
sk = A.Ed25519PrivateKey.generate()
for bias in ('uniform', 'arcsine'):
    p = A.Plan(x, fs, bytes(32), bytes(16), bias=bias); c = A.seal(p, sk); y, bad = A.open_(c, A.issue(p, 7), sk.public_key())
    assert not bad and np.array_equal(y, p.render(p.code(7)))
    s, tau, _ = A.trace(p, y, [6, 7, 8]); assert s[1] > tau > max(s[0], s[2]); print(bias, s, tau)
c['parts'][3][5] = bytes([c['parts'][3][5][0] ^ 1]) + c['parts'][3][5][1:]
assert A.open_(c, A.issue(p, 7), sk.public_key())[1] == [3]; print('ok')
