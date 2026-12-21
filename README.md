# ASHED: recipient-traceable audio encryption

Code for "Recipient-Traceable Audio Encryption with Adaptive Dual-Variant Spectral Cells".
One encrypted container serves all recipients. Each recipient's keys open one of two variants of
every marked spectral cell, so a leaked copy can be traced.

This is research code. It has not had a security audit; do not use it to protect real material.

## Use
```python
import os, soundfile as sf, ashed.core as A
x, fs = sf.read('in.wav', dtype='int16')          # mono, 16-bit
sk = A.Ed25519PrivateKey.generate()
plan = A.Plan(x, fs, key=os.urandom(32), cid=os.urandom(16), bias='arcsine')
container = A.seal(plan, sk)
bundle = A.issue(plan, uid=7)                      # keys of recipient 7
pcm, bad_segments = A.open_(container, bundle, sk.public_key())
scores, threshold, receiver = A.trace(plan, pcm, [6, 7, 8])   # 7 exceeds the threshold
```

## Reproduce the paper
1. `pip install -r requirements.txt`; install FFmpeg (libmp3lame, libopus) and a C compiler (gcc).
2. Put these clones in one folder and set `ASHED_DATA` to it:
   `microsoft/MS-SNSD`, `karolpiczak/ESC-50`, `librosa/data` (clone the last one as `librosadata`).
3. `sh experiments/run_all.sh` (several hours on two cores; `SMOKE=1` runs a few recordings).
4. `python experiments/analyse.py` prints every number; `python experiments/figs.py OUT` draws Figs. 2 and 3.

| Script | Paper |
|---|---|
| e1_main | Tables 1 and 2 |
| e2_sweeps | Table 3, Fig. 3b |
| e3_informed, e7_share_removal | Section 5.3, Fig. 2 |
| e4_collusion | Section 5.4, Fig. 3a |
| e5_null_integrity | Sections 5.5 and 5.6, Fig. 3c |
| e6_layered | Section 5.7, Table 4 |

Results of our run are in `results/`. The recordings keep their own licences and are not included.
