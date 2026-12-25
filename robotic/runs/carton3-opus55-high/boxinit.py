"""Fit the start pose of the box (resting on the table) to the first-frame mask."""
import numpy as np, cv2
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize

PERM = {0: np.eye(3), 1: np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]).T, 2: np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]).T}


def Rzyaw(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def corners(dims):
    L, W, H = np.asarray(dims) / 2
    return np.array([[sx * L, sy * W, sz * H] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


class MaskTarget:
    def __init__(s, m, n=200):
        m = m.astype(np.uint8)
        din = cv2.distanceTransform(m, cv2.DIST_L2, 5); dout = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
        s.sdf = (dout - din).astype(np.float64)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=len)[:, 0, :].astype(float)
        s.pts = c[np.linspace(0, len(c) - 1, min(n, len(c))).astype(int)]


def sample_poly(h, n=150):
    e = np.roll(h, -1, 0) - h; L = np.linalg.norm(e, axis=1); cum = np.r_[0, np.cumsum(L)]
    t = np.linspace(0, cum[-1], n, endpoint=False); i = np.searchsorted(cum, t, side='right') - 1
    a = (t - cum[i]) / np.maximum(L[i], 1e-9); return h[i] + a[:, None] * e[i]


def pt_poly_dist(p, h):
    a = h; b = np.roll(h, -1, 0); ab = b - a
    ap = p[:, None, :] - a[None]; t = np.clip((ap * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-9), 0, 1)
    return np.linalg.norm(ap - t[..., None] * ab[None], axis=-1).min(1)


def poly_cost(uv, tgt):
    h = cv2.convexHull(uv.astype(np.float32))[:, 0, :].astype(float)
    s = sample_poly(h)
    d1 = np.abs(map_coordinates(tgt.sdf, [s[:, 1], s[:, 0]], order=1, mode='nearest'))
    d2 = pt_poly_dist(tgt.pts, h)
    return 0.5 * (np.mean(d1) + np.mean(d2))


def vert(dims, k): return np.asarray(dims)[[2, 0, 1][k]]


def ray_table(cam, u, v, h):
    d = np.linalg.solve(cam.R, np.array([(u - cam.cx) / cam.f, (v - cam.cy) / cam.f, 1.0]))
    t = (h - cam.C[2]) / d[2]; return cam.C + t * d


def fit_start(cam, mask, dims, table_z, ks=(0,)):
    """returns (pos, R, cost)"""
    tgt = MaskTarget(mask)
    ys, xs = np.nonzero(mask)
    best = None
    for k in ks:
        def f(z):
            R = Rzyaw(z[2]) @ PERM[k]
            P = corners(dims) @ R.T + [z[0], z[1], table_z + vert(dims, k) / 2]
            return poly_cost(cam.proj(P)[0], tgt)
        for yaw in np.linspace(0, np.pi, 6, endpoint=False):
            P0 = ray_table(cam, xs.mean(), ys.mean() + 8, table_z)
            r = minimize(f, [P0[0], P0[1], yaw], method='Powell', options={'xtol': 1e-5, 'ftol': 1e-7})
            if best is None or r.fun < best[0]: best = (r.fun, k, r.x)
    c, k, z = best
    R = Rzyaw(z[2]) @ PERM[k]
    return np.array([z[0], z[1], table_z + vert(dims, k) / 2]), R, c
