"""The layered spectral-hyperchaotic pipeline we started from, measured beside AES alone."""
from lib import *
import ctypes
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
N, H = 1024, 256
SRC = r'''
#include <stdint.h>
#include <math.h>
#define F(T,SFX) \
static void f##SFX(const T*s,T*o){T x=s[0],y=s[1],z=s[2],w=s[3];o[0]=(T)10*(y-x)+w;o[1]=(T)28*x-y-x*z;o[2]=x*y-((T)8/(T)3)*z;o[3]=-x*z-w;} \
static void st##SFX(T*s,T h){T a[4],b[4],c[4],d[4],t[4];int i;f##SFX(s,a);for(i=0;i<4;i++)t[i]=s[i]+h/2*a[i];f##SFX(t,b);for(i=0;i<4;i++)t[i]=s[i]+h/2*b[i];f##SFX(t,c);for(i=0;i<4;i++)t[i]=s[i]+h*c[i];f##SFX(t,d);for(i=0;i<4;i++)s[i]+=h/6*(a[i]+2*b[i]+2*c[i]+d[i]);} \
void traj##SFX(double*s0,double h,long n,double*o){T s[4];int i;for(i=0;i<4;i++)s[i]=(T)s0[i];for(long k=0;k<n;k++){st##SFX(s,(T)h);for(i=0;i<4;i++)o[4*k+i]=(double)s[i];}}
F(double,d) F(long double,l)
void lyap(double*s0,double h,long n,long burn,double*le){double s[4],Q[4][4]={{1,0,0,0},{0,1,0,0},{0,0,1,0},{0,0,0,1}};int i,j,k;for(i=0;i<4;i++){s[i]=s0[i];le[i]=0;}
 for(long t=0;t<burn;t++)std(s,h);
 for(long t=0;t<n;t++){double s1[4],m[4];for(i=0;i<4;i++)s1[i]=s[i];std(s1,h);for(i=0;i<4;i++)m[i]=.5*(s[i]+s1[i]);
  double *P[3]={s,m,s1};double V[4][4],K[4][4][4];
  for(j=0;j<4;j++){for(int r=0;r<4;r++){double*p=P[r==0?0:r==3?2:1];double v[4];double c=r==0?0:r==3?h:h/2;for(i=0;i<4;i++)v[i]=Q[j][i]+(r?c*K[r-1][j][i]:0);
   K[r][j][0]=10*(v[1]-v[0])+v[3];K[r][j][1]=28*v[0]-v[1]-p[0]*v[2]-p[2]*v[0];K[r][j][2]=p[0]*v[1]+p[1]*v[0]-8./3*v[2];K[r][j][3]=-p[0]*v[2]-p[2]*v[0]-v[3];}
   for(i=0;i<4;i++)V[j][i]=Q[j][i]+h/6*(K[0][j][i]+2*K[1][j][i]+2*K[2][j][i]+K[3][j][i]);}
  for(j=0;j<4;j++){for(k=0;k<j;k++){double d=0;for(i=0;i<4;i++)d+=V[j][i]*Q[k][i];for(i=0;i<4;i++)V[j][i]-=d*Q[k][i];}double n2=0;for(i=0;i<4;i++)n2+=V[j][i]*V[j][i];n2=sqrt(n2);le[j]+=log(n2);for(i=0;i<4;i++)Q[j][i]=V[j][i]/n2;}
  for(i=0;i<4;i++)s[i]=s1[i];}
 for(i=0;i<4;i++)le[i]/=n*h;}
'''
def clib():
    d = tempfile.mkdtemp(); open(d + '/c.c', 'w').write(SRC); subprocess.run(['gcc', '-O2', '-shared', '-fPIC', '-o', d + '/c.so', d + '/c.c', '-lm'], check=True); L = ctypes.CDLL(d + '/c.so')
    dp = np.ctypeslib.ndpointer(np.float64); L.trajd.argtypes = L.trajl.argtypes = [dp, ctypes.c_double, ctypes.c_long, dp]; L.lyap.argtypes = [dp, ctypes.c_double, ctypes.c_long, ctypes.c_long, dp]; return L
L = clib(); S0 = np.array([1.1, 2.2, 3.3, 4.4])
def traj(f, h, n): o = np.zeros(4 * n); f(S0, h, n, o); return o.reshape(-1, 4)
def keystream(n):  # one byte from the low digits of each state variable
    v = traj(L.trajd, 1e-3, n // 4 + 1); return (np.floor(np.abs(v) * 1e8).astype(np.int64) % 256).astype(np.uint8).ravel()[:n]
def stft(x): 
    x = np.concatenate([np.zeros(N), x, np.zeros(N)]); w = .5 - .5 * np.cos(2 * np.pi * np.arange(N) / N); return np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, N)[::H] * w, axis=1)
def istft(X, n):
    w = .5 - .5 * np.cos(2 * np.pi * np.arange(N) / N); f = np.fft.irfft(X, N, axis=1) * w; o = np.zeros((len(X) - 1) * H + N); g = o.copy()
    for i, r in enumerate(f): o[i * H:i * H + N] += r; g[i * H:i * H + N] += w * w
    return (o / np.maximum(g, 1e-9))[N:N + n]
def cbc(k, b): b += bytes(-len(b) % 16); return Cipher(algorithms.AES(k), modes.CBC(bytes(16))).encryptor().update(b)
def layered(x):
    X = stft(x.astype(float)); m = np.abs(X); sc = 65535 / m.max(); q = np.rint(m * sc).astype(np.uint16); ph = np.rint((np.angle(X) + np.pi) / (2 * np.pi) * 65535).astype(np.uint16)
    n = q.size; pl = (q.ravel()[None] >> np.arange(16)[:, None].astype(np.uint16)) & 1; ks = keystream(16 * 4096).reshape(16, 4096); out = np.zeros(n, np.uint16)
    for i in range(16):
        pi = np.argsort(ks[i], kind='stable'); b = pl[i]; nn = n // 4096 * 4096; b = np.concatenate([b[:nn].reshape(-1, 4096)[:, pi].ravel(), b[nn:]]); out |= (b.astype(np.uint16) << i)
    c = cbc(bytes(32), out.tobytes()) + Cipher(algorithms.ChaCha20(bytes(32), bytes(16)), None).encryptor().update(ph.tobytes()); tag = hashlib.sha3_256(c).digest()
    rec = istft(q / sc * np.exp(1j * (ph / 65535 * 2 * np.pi - np.pi)), len(x)); return c, snr(x, A.to_pcm(rec)), A.to_pcm(rec)
def stats(c, c2, x):
    b = np.frombuffer(c, np.uint8); b2 = np.frombuffer(c2, np.uint8)[:len(b)]; p = np.bincount(b, minlength=256) / len(b); n = min(len(b), len(b2)); f = b.astype(float)
    return dict(entropy=float(-(p[p > 0] * np.log2(p[p > 0])).sum()), npcr=float((b[:n] != b2[:n]).mean() * 100), uaci=float(np.abs(b[:n].astype(int) - b2[:n]).mean() / 255 * 100), corr=float(np.corrcoef(f[:-1], f[1:])[0, 1]))
def one(c):
    kd, nm, x, fs = c; raw = x.tobytes(); rows = []; tm = lambda f, r: min((lambda a: (f(), time.perf_counter() - a)[1])(time.perf_counter()) for _ in range(r))
    x2 = x.copy(); x2[0] ^= 1
    ca, cb = cbc(bytes(32), raw), cbc(bytes(32), x2.tobytes()); lay, s, rec = layered(x); lay2 = layered(x2)[0]
    g = A.AESGCM(bytes(32)); ga = g.encrypt(bytes(12), raw, b''); gb = g.encrypt(b'1' * 12, raw, b'')
    # a deliberately broken cipher: 16-bit key seeds a public generator
    weak = lambda k: (np.frombuffer(raw, np.uint8) ^ np.random.default_rng(k).integers(0, 256, len(raw), np.uint8)).tobytes()
    for m, a, b, t, sn in (('AES-256-CBC', ca, cb, tm(lambda: cbc(bytes(32), raw), 5), None), ('AES-256-GCM', ga, gb, tm(lambda: g.encrypt(bytes(12), raw, b''), 5), None), ('layered', lay, lay2, tm(lambda: layered(x), 1), s), ('16-bit key XOR', weak(1), weak(2), tm(lambda: weak(1), 1), None)):
        rows.append(dict(kind=kd, name=nm, method=m, dur=len(x) / fs, ratio=len(a) / len(raw), time=t, snr=sn, **stats(a, b, x)))
    return rows
if __name__ == '__main__':
    out = {}; le = np.zeros(4)
    for h in (1e-3, 5e-4): L.lyap(S0, h, int(4000 / h), int(200 / h), le); out[f'lyapunov_h{h}'] = le.tolist()
    a, b, c = traj(L.trajd, 1e-3, 200000), traj(L.trajl, 1e-3, 200000), None
    d = np.abs(a - b).max(1); out['diverge_1'] = float(np.argmax(d > 1) * 1e-3); out['bounds'] = np.abs(a).max(0).tolist()
    ka = (np.floor(np.abs(a) * 1e8) % 256).astype(int); kb_ = (np.floor(np.abs(b) * 1e8) % 256).astype(int); bad = np.argmax((ka != kb_).any(1)); out['first_byte_mismatch_step'] = int(bad); out['agree_after_40s'] = float((ka[40000:] == kb_[40000:]).mean())
    json.dump(out, open(RES + '/e6_chaos.json', 'w'), indent=1); print(out, flush=True)
    pmap(one, data.corpus(), 'e6_layered.jsonl')
