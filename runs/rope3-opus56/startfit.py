"""Start state: lay a rope of the known length on the table so that its silhouette matches mask_rope.png."""
import numpy as np, cv2
from scipy.interpolate import CubicSpline
from scene import *

def curve(q, L, n=61):
    """q = x, y (middle), headings at 7 control points -> n points along the rope"""
    s = np.linspace(0, 1, n); h = CubicSpline(np.linspace(0, 1, len(q) - 2), q[2:])(s)
    d = np.stack([np.cos(h), np.sin(h)], 1)*L/(n - 1)
    p = np.vstack([[0, 0], np.cumsum((d[1:] + d[:-1])/2, 0)]); return p - p[n//2] + q[:2]

def draw(xy, sn, r, ss=1, parts=False):
    """silhouette of the rope lying on the table; sn = arc position of the nut"""
    ks, L = layout(r); n = len(xy); s = np.linspace(0, L, n)
    P = np.c_[xy, np.full(n, ZT + r['zr'])]; m = np.zeros((480, 640), np.uint8); f = C['f']; N = m.copy()
    uv, z = project(P); sh = 4; q = np.round(uv*2**sh).astype(int)
    def at(x): return np.array([np.interp(x, s, P[:, i]) for i in range(3)])
    for i in range(n - 1):
        rr = r['tailr'] if s[i] < ks[0] or s[i] >= ks[3] else r['rad']
        cv2.line(m, tuple(map(int, q[i])), tuple(map(int, q[i+1])), 1, max(1, int(round(2*rr*f/z[i]))), cv2.LINE_8, sh)
    for k in ks:
        c = at(k); c[2] = ZT + r['knot']; u, d = project(c); cv2.circle(m, tuple(map(int, np.round(u*2**sh))), int(r['knot']*f/d*2**sh), 1, -1, cv2.LINE_8, sh)
    c = at(sn); t = at(sn + .004) - at(sn - .004); t /= np.linalg.norm(t); w = np.array([-t[1], t[0], 0]); c[2] = ZT + r['nut_ro']*.93
    a = np.linspace(0, 2*np.pi, 13)[:-1]; ring = c + r['nut_ro']*(np.cos(a)[:, None]*w + np.sin(a)[:, None]*[0, 0, 1])
    uv, _ = project(np.vstack([ring + t*r['nut_h']/2, ring - t*r['nut_h']/2]))
    cv2.fillConvexPoly(N, cv2.convexHull(np.round(uv*2**sh).astype(np.int32)), 1, cv2.LINE_8, sh)
    return (m | N, N) if parts else m | N

def cost(a, mask, dt_in, dt_out, na):
    x = a & ~mask; y = mask & ~a
    dta = cv2.distanceTransform(1 - a, cv2.DIST_L2, 3)
    return (np.minimum(dt_out, 60)*x).sum()/na + (np.minimum(dta, 60)*y).sum()/na + .5*(x.sum() + y.sum())/na

def cma(f, x0, sig, it=60, lam=16, seed=0, stop=0):
    rng = np.random.default_rng(seed); n = len(x0); mu = lam//2; w = np.log(mu + .5) - np.log(np.arange(1, mu + 1)); w /= w.sum(); me = 1/(w**2).sum()
    cs = (me + 2)/(n + me + 5); ds = 1 + cs + 2*max(0, np.sqrt((me - 1)/(n + 1)) - 1); cc = 4/(n + 4); c1 = 2/((n + 1.3)**2 + me); cm = min(1 - c1, 2*(me - 2 + 1/me)/((n + 2)**2 + me))
    m = np.array(x0, float); D = np.array(sig, float); K = np.eye(n); ps = np.zeros(n); pc = np.zeros(n); s = 1.; best = (np.inf, m)
    for g in range(it):
        e, B = np.linalg.eigh(K); e = np.sqrt(np.maximum(e, 1e-12)); Z = rng.normal(size=(lam, n)); Y = Z*e @ B.T; X = m + s*Y*D
        F = np.array([f(x) for x in X]); o = np.argsort(F)
        if F[o[0]] < best[0]: best = (F[o[0]], X[o[0]].copy())
        yw = w @ Y[o[:mu]]; m = m + s*yw*D
        ps = (1 - cs)*ps + np.sqrt(cs*(2 - cs)*me)*(B @ ((B.T @ yw)/e)); hs = np.linalg.norm(ps) < 1.5*np.sqrt(n)
        pc = (1 - cc)*pc + hs*np.sqrt(cc*(2 - cc)*me)*yw
        K = (1 - c1 - cm)*K + c1*np.outer(pc, pc) + cm*(Y[o[:mu]].T*w) @ Y[o[:mu]]; s *= np.exp(cs/ds*(np.linalg.norm(ps)/np.sqrt(n) - 1))
    return best[1], best[0]

def refine(img, mask):
    """the given mask is ragged: complete it with neighbouring pixels of the rope colour and of the dark nut"""
    mask = (mask > 0).astype(np.uint8); lab = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(int); b = lab[..., 2]; L = lab[..., 0]
    near = cv2.dilate(mask, np.ones((41, 41), np.uint8)); core = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0; brt = core & (L > 110)
    if brt.sum() < 50: return mask
    b0 = np.median(b[brt]); L0 = np.median(L[brt]); t = 128 + .5*(b0 - 128)
    y = ((b > t) & (L > .62*L0) & (near > 0)).astype(np.uint8); y = cv2.morphologyEx(y, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    d = ((img.max(2) < 95) & (cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0)).astype(np.uint8); d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, l, s, _ = cv2.connectedComponentsWithStats(d)
    if n > 1: d = (l == 1 + np.argmax(s[1:, 4])).astype(np.uint8)
    q = cv2.morphologyEx(y | d, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); n, l, s, _ = cv2.connectedComponentsWithStats(cv2.dilate(q, np.ones((5, 5), np.uint8)))
    if n < 2: return mask
    ov = [((l == i) & (mask > 0)).sum() for i in range(1, n)]; q = q*(l == 1 + int(np.argmax(ov)))
    return q if .6*mask.sum() < q.sum() < 2.2*mask.sum() else mask

def fit(img, mask, r=R, it=70, verbose=False, clean=True, warm=None, full=False):
    mask = refine(img, mask) if clean else (mask > 0).astype(np.uint8); n, l, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask, np.ones((7, 7))))
    if n > 2: mask = mask*(np.isin(l, 1 + np.flatnonzero(st[1:, 4] > .08*st[1:, 4].max())))
    mask = mask.astype(np.uint8); hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dark = ((img.max(2) < 100) & (mask > 0)).astype(np.uint8); dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); nn, ll, ss, cc = cv2.connectedComponentsWithStats(dark); dark = (ll == 1 + np.argmax(ss[1:, 4])).astype(np.uint8) if nn > 1 else dark
    ks, L = layout(r); na = mask.sum(); dto = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
    # long axis of the silhouette on the table: geodesic path through the mask pixels
    ys, xs = np.nonzero(mask); sel = np.random.default_rng(0).permutation(len(ys))[:700]; G = ground(xs[sel], ys[sel], r['rad'])[:, :2]
    from scipy.spatial.distance import cdist; from scipy.sparse.csgraph import dijkstra
    uv = np.c_[xs[sel], ys[sel]]; W = np.where(cdist(uv, uv) < 14, cdist(G, G)**1.3 + 1e-9, 0); d0 = dijkstra(W, indices=0); d0[np.isinf(d0)] = -1
    a = int(np.argmax(d0)); d1, pr = dijkstra(W, indices=a, return_predecessors=True); d1[np.isinf(d1)] = -1; b = int(np.argmax(d1)); path = [b]
    while path[-1] != a: path.append(pr[path[-1]])
    P = G[path]; ss = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; ss /= ss[-1]
    k = 7; g = np.linspace(0, 1, k + 1); A = np.stack([np.interp(g, ss, P[:, i]) for i in (0, 1)], 1)
    h = np.unwrap(np.arctan2(*np.diff(A, axis=0).T[::-1])); h = np.interp(np.linspace(0, 1, k), (g[:-1] + g[1:])/2, h); mid = np.array([np.interp(.5, ss, P[:, i]) for i in (0, 1)])
    nd = dark.sum(); dc = None
    if nd > 25:
        yy, xx = np.nonzero(dark); dc = ground(np.median(xx), np.median(yy), r['nut_ro'])[:2]; sn0 = np.argmin(np.linalg.norm(curve(np.r_[mid, h], L) - dc, axis=1))/60*L
    else: sn0 = L/2
    lo, hi = ks[1] + r['knot'] + r['nut_h']/2, ks[2] - r['knot'] - r['nut_h']/2
    bx = np.s_[max(ys.min() - 45, 0):ys.max() + 46, max(xs.min() - 45, 0):xs.max() + 46]; mb = mask[bx].copy(); db = dto[bx].copy(); dkc = np.argwhere(dark[bx]).mean(0) if nd > 25 else None
    def F(q):
        sn = np.clip(q[-1], lo, hi); m, N = draw(curve(q[:-1], L), sn, r, parts=True)
        c = cost(m[bx], mb, None, db, na) + 40*(m.sum(dtype=int) - m[bx].sum(dtype=int))/na + 2*abs(q[-1] - sn)/.01 + .02*np.sum(np.diff(q[2:-1])**2) + .1*np.sum(np.diff(q[2:-1], 2)**2)
        if dc is not None: M0 = cv2.moments(N[bx], True); a0 = max(M0['m00'], 1); c += .25*np.hypot(M0['m01']/a0 - dkc[0], M0['m10']/a0 - dkc[1])
        return c
    best = None if warm is None else (np.asarray(warm), 0)
    for seed, dz in enumerate((0, -.012, .012) if warm is None else ()):
        t = np.r_[np.cos(h[k//2]), np.sin(h[k//2])]*dz
        for flip in (False, True):      # the two ends of the rope differ
          h0, s0, m0 = (h, sn0, mid) if not flip else (h[::-1] + np.pi, L - sn0, mid)
          q, c = cma(F, np.r_[m0 + t, h0, s0 + (-dz if flip else dz)], np.r_[.008, .008, np.full(k, .25), .012], it, 16, seed)
          if best is None or c < best[1]: best = (q, c)
    q, c = cma(F, best[0], np.r_[.003, .003, np.full(k, .08), .004], 60 if warm is None else 30, 16, 9); sn = float(np.clip(q[-1], lo, hi))
    if verbose: print('start fit cost', round(c, 3), 'nut at', round(sn, 4), 'of', round(L, 4))
    return (curve(q[:-1], L, 241), sn, c) + ((q,) if full else ())
