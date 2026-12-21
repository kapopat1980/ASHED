import glob, os, csv, collections, numpy as np, soundfile as sf
D = os.environ.get('ASHED_DATA', 'data')
MUS = {'waltz': '147793*hq.ogg', 'ragtime': '442789*hq.ogg', 'hungarian': 'Hungarian*hq.ogg', 'fishin': 'Karissa_Hobbs_-_Lets*hq.ogg',
       'sugarplum': 'Kevin_MacLeod_-_P*hq.ogg', 'vibeace': 'Kevin_MacLeod_-_V*hq.ogg', 'pibble': 'pibble*hq.ogg'}
def i16(x): return np.clip(np.rint(x * 32768), -32768, 32767).astype(np.int16)
def speech(spk, dur, start=0):
    """Consecutive sentences of one speaker joined to `dur` seconds."""
    out = []; n = 0
    for f in sorted(glob.glob(f'{D}/MS-SNSD/clean_train/{spk}_*.wav'))[start:]:
        x, fs = sf.read(f); assert fs == 16000; out.append(x if x.ndim == 1 else x[:, 0]); n += len(x)
        if n >= dur * fs: break
    return i16(np.concatenate(out)[:int(dur * fs)]), 16000
def speakers(): return sorted({os.path.basename(f).split('_')[0] for f in glob.glob(f'{D}/MS-SNSD/clean_train/*.wav')})
def music(name, dur=None, off=0):
    x, fs = sf.read(glob.glob(f'{D}/librosadata/audio/{MUS[name]}')[0]); x = x.mean(1) if x.ndim > 1 else x
    x = x / max(1, np.abs(x).max()); return i16(x if dur is None else x[int(off * fs):int((off + dur) * fs)]), fs
def env(cat):
    r = [q['filename'] for q in csv.DictReader(open(f'{D}/ESC-50/meta/esc50.csv')) if q['category'] == cat][:6]
    x = [sf.read(f'{D}/ESC-50/audio/{f}') for f in r]; return i16(np.concatenate([a for a, _ in x])), x[0][1]
def corpus(dur=30):
    o = []
    for s in speakers()[:40]: o.append(('speech', s, *speech(s, dur)))
    for k in MUS:
        L = len(music(k)[0]) / music(k)[1]
        for i in range(int((L + .2) // dur)): o.append(('music', f'{k}_{i}', *music(k, dur, i * dur)))
    cats = sorted({q['category'] for q in csv.DictReader(open(f'{D}/ESC-50/meta/esc50.csv'))})
    for c in cats[:40]: o.append(('environment', c, *env(c)))
    return o
