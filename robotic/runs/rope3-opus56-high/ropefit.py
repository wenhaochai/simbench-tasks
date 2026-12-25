"""Fit the 3-D centre line of the rope lying on the table to the first image (start state only)."""
import numpy as np, cv2
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from geom import *
from cma import cma
NH = 13         # heading nodes; p = heading(NH), x, y of the middle, length factor, lift A, lift B, ring position, ring roll
M = NH + 3
NF = 56         # fine points

def lay_z(s, sb, G):
    """height of the centre line of a rope that rests on its knots, on the ring and on the table"""
    ks = np.array(G['knot_s']); kz = .97 * np.array(G['knot_r'])
    z = np.interp(s, np.r_[0, ks, G['L']], np.r_[G['tuft_r'][0], kz, G['tuft_r'][1]])
    zb = G['bead_af'] / 2 - G['bead_hole'] + G['r']
    return TABLE + np.maximum(z, zb - np.abs(s - sb) * .25)

def centreline(p, G, s=None):
    """inextensible centre line: headings -> positions; returns arc lengths and points"""
    n = 90; u = np.linspace(0, G['L'], n + 1); um = (u[1:] + u[:-1]) / 2; ds = u[1] * p[NH + 2]
    th = CubicSpline(np.linspace(0, G['L'], NH), p[:NH], bc_type='natural')(um)
    a, b = G['knot_s'][1], G['knot_s'][2]
    lift = p[M] * np.clip((a - u) / a, 0, 1) ** 1.5 + p[M + 1] * np.clip((u - b) / (G['L'] - b), 0, 1) ** 1.5
    z = lay_z(u, p[M + 2], G) + lift; c = np.sqrt(np.clip(1 - (np.diff(lift) / ds) ** 2, .04, 1))
    xy = np.r_[np.zeros((1, 2)), np.cumsum(np.stack([np.cos(th), np.sin(th)], 1) * (c * ds)[:, None], 0)]; xy += p[NH:NH + 2] - xy[n // 2]
    if s is None: s = np.linspace(0, G['L'], NF)
    return s, np.stack([np.interp(s, u, q) for q in (xy[:, 0], xy[:, 1], z)], 1)

def bead_pose(p, G):
    sb = p[M + 2]; _, X = centreline(p, G, np.array([sb - .004, sb, sb + .004]))
    a = X[2] - X[0]; a[2] = 0; a /= np.linalg.norm(a) + 1e-9; y = np.cross([0, 0, 1.], a)
    B = np.stack([a, y, np.cross(a, y)], 1) @ R.from_rotvec([p[M + 3], 0, 0]).as_matrix(); c = X[1].copy()
    c[2] = TABLE + (B @ hex_points(G).T)[2].max(); return c, B

def draw_state(shape, s, X, c, B, G, o):
    """silhouettes of rope and ring, and the part of the ring not hidden by the rope in front of it"""
    rad = rope_radius(s, G); rope = np.zeros(shape, np.uint8); draw_tube(rope, X, rad, o=o)
    bead = np.zeros(shape, np.uint8); draw_hull(bead, hex_points(G) @ B.T + c, o=o)
    k = np.argmin(np.linalg.norm(X - c, axis=1)); T = X[min(k + 1, len(X) - 1)] - X[max(k - 1, 0)]; side = slice(k, None) if T @ (CAM.C - c) > 0 else slice(0, k + 1)
    front = np.zeros(shape, np.uint8); draw_tube(front, X[side], rad[side], o=o)
    return rope, bead, bead * (front == 0)

def draw_pose(shape, p, G, o):
    s, X = centreline(p, G); c, B = bead_pose(p, G); return draw_state(shape, s, X, c, B, G, o)

TR = 9.
def observe(img, mask, clean=False):
    """crop + distance maps of the measured silhouette (given mask, cleaned by colour) and of its dark (ring) part"""
    mask = mask > 0
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0).astype(np.float32) / 255, cv2.COLOR_BGR2LAB); L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    el = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)); near = cv2.dilate(mask.astype(np.uint8), el(35)) > 0
    pick = lambda m, d: (lambda n, l, st, ce: (l == 1 + np.argmax(st[1:, 4])) if n > 1 and st[1:, 4].max() > 40 else m & False)(*cv2.connectedComponentsWithStats(m.astype(np.uint8)))
    dark = pick(cv2.morphologyEx(((L < 33) & (cv2.dilate(mask.astype(np.uint8), el(7)) > 0)).astype(np.uint8), cv2.MORPH_OPEN, el(7)) > 0, 0)
    # frayed ends are pale: lower threshold on the uniform paper than on the granite
    pap = np.zeros(mask.shape, np.uint8); cv2.fillConvexPoly(pap, np.round(CAM.proj(paper_corners())).astype(np.int32), 1); pap = cv2.erode(pap, el(9)) > 0
    bg = np.median(b[pap & ~near]) if (pap & ~near).any() else 0
    sd = np.sqrt(np.maximum(cv2.blur(L * L, (9, 9)) - cv2.blur(L, (9, 9)) ** 2, 0)); fray = (cv2.blur(L, (5, 5)) > 55) & (sd < 5.5) & (cv2.blur(b, (5, 5)) > 2.5)      # bright and smooth, unlike granite
    yel = near & (b > a + np.where(fray, 2.5, 6)) & (a < 4) & np.where(pap, b > bg + 7.5, (cv2.blur(b, (3, 3)) > 9.5) & (cv2.blur(L, (3, 3)) > 48) | (cv2.blur(b, (5, 5)) > 15) & (L > 22) | fray)
    yel = cv2.morphologyEx(yel.astype(np.uint8), cv2.MORPH_OPEN, el(5)) > 0
    n, l = cv2.connectedComponents((yel | mask).astype(np.uint8)); keep = np.unique(l[mask]); add = yel & np.isin(l, keep) & (l > 0)
    shadow = mask & (L < 48) & (cv2.blur(b, (5, 5)) < 14) & ~cv2.dilate(dark.astype(np.uint8), el(5)).astype(bool)
    m = (mask & ~(cv2.morphologyEx(shadow.astype(np.uint8), cv2.MORPH_OPEN, el(3)) > 0)) | add | dark
    if clean: m = mask | dark
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, el(3)) > 0
    ys, xs = np.where(m); x0, x1, y0, y1 = max(xs.min() - 40, 0), min(xs.max() + 40, W), max(ys.min() - 40, 0), min(ys.max() + 40, H)
    dt = lambda q: np.minimum(cv2.distanceTransform((~q).astype(np.uint8), cv2.DIST_L2, 3) if q.any() else np.full(q.shape, 30, np.float32), 40)
    m, d = m[y0:y1, x0:x1], dark[y0:y1, x0:x1]
    return dict(o=np.array([x0, y0]), m=m, d=d, dm=np.minimum(dt(m), TR), dd=dt(d), n=m.sum(), nd=d.sum(), cd=np.argwhere(d).mean(0) if d.any() else None)

LIFTW = .3
def loss(p, G, O, pose=None):
    rope, bead, vis = (pose or draw_pose)(O['m'].shape, p, G, O['o']); a = (rope | bead) > 0
    if a.sum() < 50: return 100.
    da = np.minimum(cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 3), TR)
    e = (O['dm'][a].sum() + da[O['m']].sum() + .5 * (a ^ O['m']).sum()) / O['n']
    if O['nd'] > 60:
        b = vis > 0
        if not b.any(): return 100.
        e += .1 * np.linalg.norm(np.argwhere(b).mean(0) - O['cd']) + .2 * O['dd'][b].mean()
    k = np.diff(p[:NH]) / (G['L'] / (NH - 1))                              # curvature 1/m
    e += 600 * (p[NH + 2] - 1) ** 2 + 4e-5 * np.mean(k ** 2) + LIFTW * ((p[M] / .012) ** 2 + (p[M + 1] / .012) ** 2) + 300 * (max(0, -p[M]) + max(0, -p[M + 1]) + max(0, p[M] - .035) + max(0, p[M + 1] - .035))
    lo, hi = G['knot_s'][1] + .006, G['knot_s'][2] - .006
    return e + 200 * (max(0, lo - p[M + 2]) + max(0, p[M + 2] - hi))

def path_init(O):
    """longest geodesic through the silhouette, unprojected on the table"""
    m = O['m']; n, lab = cv2.connectedComponents(m.astype(np.uint8)); pts = np.argwhere(m); X = CAM.unproj(pts[:, ::-1] + O['o'], TABLE + .005)[:, :2]
    idx = -np.ones(m.shape, int); idx[m] = np.arange(len(pts)); I, J = [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        q = pts + [dy, dx]; k = np.where((q >= 0).all(1) & (q[:, 0] < m.shape[0]) & (q[:, 1] < m.shape[1]))[0]; j = idx[q[k, 0], q[k, 1]]; g = j >= 0; I.append(k[g]); J.append(j[g])
    I, J = np.concatenate(I), np.concatenate(J); w = np.linalg.norm(X[I] - X[J], axis=1); L = lab[pts[:, 0], pts[:, 1]]
    for a in range(1, n):
        for b in range(a + 1, n):
            A, B = np.where(L == a)[0], np.where(L == b)[0]; d, j = cKDTree(X[B]).query(X[A]); k = np.argmin(d); I, J, w = np.r_[I, A[k]], np.r_[J, B[j[k]]], np.r_[w, 2 * d[k] + 1e-4]
    A = coo_matrix((w, (I, J)), shape=(len(pts),) * 2).tocsr()
    d0 = dijkstra(A, False, 0); a = np.argmax(np.where(np.isfinite(d0), d0, -1)); d1 = dijkstra(A, False, a); D1 = d1[np.isfinite(d1)].max()
    return np.array([X[(d1 >= l - D1 / 40) & (d1 <= l + D1 / 40)].mean(0) for l in np.linspace(0, D1, 24)])

def fit(img, mask, G, iters=(60, 200), verbose=0, seed=0, starts=None, O=None):
    """several short searches (both ways round, ring / lift variants), then a long one from the best"""
    O = O or observe(img, mask); f = lambda x: loss(x, G, O)
    sg = np.r_[np.full(NH, .15), .004, .004, .01, .003, .003, .005, .3]
    if starts is None:
        c = path_init(O); starts = []; X = CAM.unproj((O['cd'][::-1] + O['o'])[None], TABLE + .01)[0, :2] if O['nd'] > 60 else None
        for flip in (0, 1):
            q = c[::-1] if flip else c; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            q = np.stack([np.interp(np.linspace(0, l[-1], 40), l, q[:, k]) for k in (0, 1)], 1); q = np.stack([np.convolve(np.pad(q[:, k], 2, 'edge'), np.ones(5) / 5, 'valid') for k in (0, 1)], 1)
            d = np.diff(q, axis=0); th = np.interp(np.linspace(0, 1, NH), (np.arange(39) + .5) / 39, np.unwrap(np.arctan2(d[:, 1], d[:, 0])))
            sb = G['L'] * np.argmin(np.linalg.norm(q - X, axis=1)) / 39 if X is not None else .1
            for la, lb in ((.004, .004), (.015, .004), (.004, .015)):
                starts.append(np.r_[th, q[20], 1., la, lb, np.clip(sb, G['knot_s'][1] + .008, G['knot_s'][2] - .008), 0.])
    r = [cma(f, p, sg, n_it=iters[0], lam=14, seed=seed) for p in starts]; r.sort(key=lambda a: a[1])
    if verbose: print('  starts', [round(float(a[1]), 2) for a in r])
    p, b, _ = min((cma(f, a[0], sg * .5, n_it=iters[1], lam=14, seed=seed + 1) for a in r[:2]), key=lambda a: a[1])
    return p, float(b), O

def chain(p, G, n):
    """n equal straight segments along the fitted line; rope description rescaled to the fitted length"""
    s, X = centreline(p, G, np.linspace(0, G['L'], 400)); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    f = l[-1] / G['L']; Y = np.stack([np.interp(np.linspace(0, l[-1], n + 1), l, X[:, k]) for k in range(3)], 1)
    ds = np.linalg.norm(np.diff(Y, axis=0), axis=1); g = dict(G); 
    for k in ('L', 'knot_s', 'tuft'): g[k] = (np.array(G[k]) * f).tolist()
    T = np.diff(Y, axis=0) / ds[:, None]; Z = np.r_[Y[:1], Y[0] + np.cumsum(T * g['L'] / n, 0)]; Z += Y.mean(0) - Z.mean(0)
    return Z, g

def refine(p, G, P, q0, O, iters=45, lam=12, T=.24, seed=0):
    """last stage of the start fit: the pose is judged after it has come to rest on the table in the simulation"""
    import mujoco
    from physics import Sim, DEF
    from masks import fine_line
    n = P.get('nseg', DEF['nseg'])
    def pose(shape, x, G_, o):
        X, g = chain(x, G, n); c, B = bead_pose(x, G); S = Sim(X, g, P, c, B, np.array([0., 1.]), np.stack([q0, q0])); X, c, B = S.rest(T)
        return draw_state(shape, *fine_line(X, G), c, B, G, o)
    f = lambda x: loss(x, G, O, pose); a = f(p)
    r = cma(f, p, np.r_[np.full(NH, .05), .0015, .0015, .004, .0015, .0015, .002, .15], n_it=iters, lam=lam, seed=seed)
    return (r[0], a, float(r[1])) if r[1] < a else (p, a, a)
