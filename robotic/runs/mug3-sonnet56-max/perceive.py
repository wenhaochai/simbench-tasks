"""Start state from the first frame: pose of the mug (from its mask) and of the mug tree (from its colour)."""
import numpy as np
import cv2
from scipy.optimize import minimize
import scene

CAM = scene.CAMERA
EYE = -CAM['R'].T @ CAM['t']


def unproject(uv, z):
    """world point at height z seen at pixel uv"""
    d = CAM['R'].T @ np.array([(uv[0] - CAM['cx']) / CAM['f'], (uv[1] - CAM['cy']) / CAM['f'], 1.0])
    return EYE + (z - EYE[2]) / d[2] * d


def coverage(mesh, R, t, roi, scale=4):
    """fraction of each pixel of roi covered by the silhouette of mesh at pose R,t"""
    x0, y0, x1, y1 = roi
    V, F, _ = mesh
    Xc = (V @ R.T + t) @ CAM['R'].T + CAM['t']
    W, H = x1 - x0, y1 - y0
    if (Xc[:, 2] < 0.05).any():
        return np.zeros((H, W), np.float32)
    uv = CAM['f'] * Xc[:, :2] / Xc[:, 2:] + [CAM['cx'] - x0, CAM['cy'] - y0]
    q = np.clip(np.round(((uv + 0.5) * scale - 0.5) * 16), -2 ** 20, 2 ** 20).astype(np.int32)
    im = np.zeros((H * scale, W * scale), np.uint8)
    for tri in q[F]:
        cv2.fillConvexPoly(im, tri, 1, 8, 4)
    return cv2.resize(im.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)


def _powell(f, x0, step, iters=6):
    x0, step = np.array(x0, float), np.array(step, float)
    r = minimize(lambda z: f(x0 + z * step), np.zeros_like(x0), method='Powell',
                 options={'xtol': 0.03, 'ftol': 1e-5, 'maxiter': iters, 'direc': np.eye(len(x0))})
    return x0 + r.x * step, float(r.fun)


def fit_mug(mask):
    """-> (x, y, yaw) of the mug standing on the mat"""
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        raise ValueError('the mug mask is empty')
    roi = (max(xs.min() - 25, 0), max(ys.min() - 25, 0), min(xs.max() + 26, 640), min(ys.max() + 26, 360))
    m = mask[roi[1]:roi[3], roi[0]:roi[2]].astype(np.float32)
    mesh = scene.mug_mesh(n=24)

    def cost(v):
        cov = coverage(mesh, scene.rotz(v[2]), np.array([v[0], v[1], scene.ZT]), roi)
        return float(np.abs(cov - m).sum() / m.sum())

    p = unproject((xs.mean(), ys.mean()), scene.ZT + 0.048)
    starts = sorted([(cost([p[0], p[1], a]), a) for a in np.linspace(-np.pi, np.pi, 24, endpoint=False)])
    best = None
    for _, a in starts[:4]:
        x, v = _powell(cost, [p[0], p[1], a], [0.008, 0.008, 0.2], 4)
        if best is None or v < best[1]:
            best = (x, v)
    x, v = _powell(cost, best[0], [0.002, 0.002, 0.05], 6)
    return x, v


def wood_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(int)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = (h >= 9) & (h <= 30) & (s <= 215) & (((s >= 55) & (v >= 105)) | ((s >= 38) & (v >= 180)))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return np.zeros(m.shape, bool)
    # the tree: the largest blob that reaches into the upper half of the image
    cand = [k for k in range(1, n) if st[k, 1] < 180]
    k = max(cand or range(1, n), key=lambda k: st[k, 4])
    return lab == k


# tree poses seen in the dev videos, used if the colour cue fails
DEFAULT_TREE = np.array([-0.6398, -0.0719, 0.049])


def fit_tree(img):
    """-> (x, y, yaw) of the mug tree, and the cost of the fit"""
    wood = wood_mask(img)
    if wood.sum() < 500:
        return DEFAULT_TREE.copy(), 1e9
    ys, xs = np.nonzero(wood)
    roi = (max(xs.min() - 30, 0), 0, min(xs.max() + 31, 640), min(ys.max() + 31, 360))
    m = wood[roi[1]:roi[3], roi[0]:roi[2]].astype(np.float32)
    mesh = scene.tree_mesh()

    def cost(v, scale=2):
        cov = coverage(mesh, scene.rotz(v[2]), np.array([v[0], v[1], scene.ZT]), roi, scale)
        return float(np.abs(cov - m).sum() / m.sum())

    # first guess of the position from the lowest part of the blob (the base plate)
    ylow = ys.max()
    sel = ys > ylow - 40
    p = unproject((xs[sel].mean(), ys[sel].mean()), scene.ZT + 0.02)
    grid = []
    for dx in np.linspace(-0.09, 0.09, 7):
        for dy in np.linspace(-0.09, 0.09, 7):
            for a in np.linspace(-np.pi, np.pi, 24, endpoint=False):
                v = (p[0] + dx, p[1] + dy, a)
                grid.append((cost(v, 1), v))
    grid.sort(key=lambda g: g[0])
    best = None
    for _, v in grid[:4]:
        x, c = _powell(cost, v, [0.012, 0.012, 0.1], 4)
        if best is None or c < best[1]:
            best = (x, c)
    x, c = _powell(lambda v: cost(v, 4), best[0], [0.003, 0.003, 0.02], 5)
    return refine_tree(img, x, mesh), c


def refine_tree(img, x, mesh):
    """align the outline of the tree model with the edges of the image (the colour blob is a little too fat)"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(g, (0, 0), 0.8), 30, 70)
    dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)

    Xc = (mesh[0] @ scene.rotz(x[2]).T + [x[0], x[1], scene.ZT]) @ CAM['R'].T + CAM['t']
    uv = CAM['f'] * Xc[:, :2] / np.maximum(Xc[:, 2:], 0.05) + [CAM['cx'], CAM['cy']]
    x0, y0 = np.clip(np.floor(uv.min(0) - 40), 0, [600, 320]).astype(int)
    x1, y1 = np.clip(np.ceil(uv.max(0) + 40), [x0 + 40, y0 + 40], [640, 360]).astype(int)

    def cost(v, cap):
        cov = coverage(mesh, scene.rotz(v[2]), np.array([v[0], v[1], scene.ZT]), (x0, y0, x1, y1), 4)
        big = cv2.resize(cov, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
        cs, _ = cv2.findContours((big > 0.5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        if not cs:
            return cap
        P = np.vstack([c[:, 0] for c in cs]).astype(np.float32) / 2 - 0.25 + np.array([x0, y0], np.float32)
        P = P[(P[:, 0] > 2) & (P[:, 0] < 637) & (P[:, 1] > 2) & (P[:, 1] < 357)]
        if len(P) < 50:
            return cap
        d = cv2.remap(dist, P[:, 0:1], P[:, 1:2], cv2.INTER_LINEAR)[:, 0]
        return float(np.minimum(d, cap).mean())

    runs = [_powell(lambda v: cost(v, 3.0), x + np.array([0, 0, a]), [0.005, 0.005, 0.03], 4)[0]
            for a in (-0.04, 0.0, 0.04)]
    y = min(runs, key=lambda v: cost(v, 1.6))
    y, _ = _powell(lambda v: cost(v, 1.6), y, [0.002, 0.002, 0.01], 4)
    # never wander far from the colour fit
    if np.linalg.norm(y[:2] - x[:2]) > 0.025 or abs(y[2] - x[2]) > 0.15:
        return x
    return y
