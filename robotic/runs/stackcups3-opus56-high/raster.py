"""small vectorised z-buffer rasteriser and mesh helpers (numpy only)"""
import numpy as np


def zbuffer(XY, Z, W, H, chunk=3_000_000, cull=False):
    """XY (n,3,2) screen, Z (n,3) camera depth. returns depth (H,W), triangle id (H,W) (-1: none), bary (H*W,2)"""
    n = len(XY); D = np.full(W*H, np.inf, np.float32); I = np.full(W*H, -1, np.int32); B = np.zeros((W*H, 2), np.float32)
    if n == 0: return D.reshape(H, W), I.reshape(H, W), B
    a, b, c = XY[:, 0], XY[:, 1], XY[:, 2]; ar = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
    lo = np.ceil(np.maximum(XY.min(1), 0)-1e-6).astype(int); hi = np.floor(np.minimum(XY.max(1), [W-1, H-1])+1e-6).astype(int)
    w = hi[:, 0]-lo[:, 0]+1; h = hi[:, 1]-lo[:, 1]+1
    ok = np.nonzero((w > 0) & (h > 0) & ((ar < -1e-9) if cull else (np.abs(ar) > 1e-9)) & (Z.min(1) > .02))[0]; iz = (1/np.maximum(Z, 1e-6)).astype(np.float32)
    if len(ok) == 0: return D.reshape(H, W), I.reshape(H, W), B
    cnt = (w*h)[ok]; cs = np.cumsum(cnt); st = 0
    while st < len(ok):
        en = max(st+1, np.searchsorted(cs, (cs[st-1] if st else 0)+chunk, 'right')); q = ok[st:en]; m = cnt[st:en]; st = en
        # barycentrics are affine in the pixel index: evaluate them in triangle-local coordinates
        n2 = len(q); ia = 1/ar[q]; e1 = b[q]-a[q]; e2 = c[q]-a[q]; g0 = lo[q]-a[q]
        co = np.stack([(g0[:, 0]*e2[:, 1]-g0[:, 1]*e2[:, 0])*ia, e2[:, 1]*ia, -e2[:, 0]*ia, (g0[:, 1]*e1[:, 0]-g0[:, 0]*e1[:, 1])*ia, -e1[:, 1]*ia, e1[:, 0]*ia], 1).astype(np.float32)
        tl = np.repeat(np.arange(n2, dtype=np.int32), m); o = np.arange(len(tl), dtype=np.int32)-np.repeat((np.cumsum(m)-m).astype(np.int32), m); wq = w[q].astype(np.int32)[tl]; oy = o//wq; ox = o-oy*wq
        cc = co[tl]; u = cc[:, 0]+cc[:, 1]*ox+cc[:, 2]*oy; v = cc[:, 3]+cc[:, 4]*ox+cc[:, 5]*oy
        k = np.nonzero((u >= -1e-5) & (v >= -1e-5) & (u+v <= 1+1e-5))[0]; tl = tl[k]; T = q[tl]; x = lo[T, 0]+ox[k]; y = lo[T, 1]+oy[k]; u = u[k]; v = v[k]
        if len(T) == 0: continue
        d = iz[T, 0]*(1-u-v)+iz[T, 1]*u+iz[T, 2]*v; z = 1/d
        p = y*W+x; s = np.lexsort((-z, p)); p = p[s]; last = np.r_[p[1:] != p[:-1], True]; s = s[last]; p = p[last]
        g = z[s] < D[p]; s = s[g]; p = p[g]; D[p] = z[s]; I[p] = T[s]; B[p, 0] = u[s]*iz[T[s], 1]/d[s]; B[p, 1] = v[s]*iz[T[s], 2]/d[s]
    return D.reshape(H, W), I.reshape(H, W), B

# ---- meshes: V (n,3), F (m,3) ----
def merge(L):
    V = []; F = []; n = 0
    for v, f in L: V.append(v); F.append(f+n); n += len(v)
    return np.vstack(V), np.vstack(F)
def grid_faces(n, m, wrap=True):
    F = []
    for i in range(n-1):
        for j in range(m if wrap else m-1):
            a, b = i*m+j, i*m+(j+1) % m; F += [[a, b, b+m], [a, b+m, a+m]]
    return np.array(F)
def lathe(prof, n=32, cap0=True, cap1=True):
    """profile [(r,z)...] turned about z"""
    a = np.linspace(0, 2*np.pi, n, endpoint=False); prof = np.asarray(prof, float)
    V = np.vstack([np.c_[r*np.cos(a), r*np.sin(a), 0*a+z] for r, z in prof]); F = [grid_faces(len(prof), n)]; m = len(V); X = []
    for end, on in ((0, cap0), (len(prof)-1, cap1)):
        if on:
            X.append([0, 0, prof[end, 1]]); c = m+len(X)-1; s = end*n; j = np.arange(n); k = (j+1) % n
            F.append(np.c_[0*j+c, s+k, s+j] if end == 0 else np.c_[0*j+c, s+j, s+k])
    return (np.vstack([V]+([np.array(X)] if X else []))), np.vstack(F)
def cyl(p, q, r, n=24, r2=None):
    p, q = np.asarray(p, float), np.asarray(q, float); L = np.linalg.norm(q-p); V, F = lathe([(r, 0), (r if r2 is None else r2, L)], n); return V@frame(q-p).T+p, F
def frame(z):
    z = z/np.linalg.norm(z); x = np.cross([0, 1, 0] if abs(z[1]) < .9 else [1, 0, 0], z); x /= np.linalg.norm(x); return np.c_[x, np.cross(z, x), z]
def extrude(poly, x0, x1, axes=(1, 2, 0)):
    """convex-ish polygon in (axes0,axes1) extruded along axes2 (fan caps: polygon must be star shaped from its mean)"""
    poly = np.asarray(poly, float); n = len(poly); V = np.zeros((2*n+2, 3)); c = poly.mean(0)
    for s, x in ((0, x0), (1, x1)): V[s*n:s*n+n, axes[0]] = poly[:, 0]; V[s*n:s*n+n, axes[1]] = poly[:, 1]; V[s*n:s*n+n, axes[2]] = x; V[2*n+s, axes[0]], V[2*n+s, axes[1]], V[2*n+s, axes[2]] = c[0], c[1], x
    j = np.arange(n); k = (j+1) % n; F = np.vstack([np.c_[j, k, k+n], np.c_[j, k+n, j+n], np.c_[0*j+2*n, k, j], np.c_[0*j+2*n+1, j+n, k+n]])
    if np.linalg.det(np.eye(3)[list(axes)]) < 0: F = F[:, ::-1]
    s2 = np.sum(poly[:, 0]*np.roll(poly[:, 1], -1)-poly[:, 1]*np.roll(poly[:, 0], -1))
    if (s2 < 0): F = F[:, ::-1]
    return V, F
def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); return extrude([[lo[1], lo[2]], [hi[1], lo[2]], [hi[1], hi[2]], [lo[1], hi[2]]], lo[0], hi[0])
def rbox(lo, hi, r, axis=1, n=5):
    """box with the edges along `axis` rounded"""
    ax = [(1, 2, 0), (2, 0, 1), (0, 1, 2)][axis]; a, b, c = ax; P = []
    for sx, sy, t0 in ((1, 1, 0), (0, 1, 90), (0, 0, 180), (1, 0, 270)):
        for t in np.radians(np.linspace(t0, t0+90, n)): P.append([(hi[a]-r if sx else lo[a]+r)+r*np.cos(t), (hi[b]-r if sy else lo[b]+r)+r*np.sin(t)])
    return extrude(P, lo[c], hi[c], ax)
def tube(C, r, n=8):
    """round tube along the curve C"""
    C = np.asarray(C, float); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)+1e-12; u = np.cross(T[0], [0, 0, 1.]); u = u if np.linalg.norm(u) > 1e-3 else np.array([1., 0, 0]); V = []; a = np.linspace(0, 2*np.pi, n, endpoint=False)
    for c, t in zip(C, T): u = u-t*(u@t); u /= np.linalg.norm(u); w = np.cross(t, u); V.append(c+r*(np.outer(np.cos(a), u)+np.outer(np.sin(a), w)))
    return np.vstack(V), grid_faces(len(C), n)
def spline(P, n=24):
    from scipy.interpolate import CubicSpline
    P = np.asarray(P, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; return CubicSpline(s, P)(np.linspace(0, s[-1], n))
def corner_normals(V, F, cosmin=.75):
    e = np.cross(V[F[:, 1]]-V[F[:, 0]], V[F[:, 2]]-V[F[:, 0]]); A = np.linalg.norm(e, axis=1, keepdims=True); fn = e/np.maximum(A, 1e-15); N = np.zeros((len(F), 3, 3)); inc = [[] for _ in V]
    for i, f in enumerate(F):
        for c in range(3): inc[f[c]].append(i)
    for i, f in enumerate(F):
        for c in range(3):
            j = np.array(inc[f[c]]); k = j[(fn[j]@fn[i]) > cosmin]; s = e[k].sum(0); N[i, c] = s/max(np.linalg.norm(s), 1e-15)
    return N
