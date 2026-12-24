"""Initial rope state from the first frame: centre line, length, knots, bead position. Uses only first.png and the mask."""
import numpy as np
import cv2
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
import model as M


def centreline(mask):
    """pixel path from one end of the rope to the other, and the half width along it (px)"""
    m = (mask > 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    big = max((st[i, 4] for i in range(1, n)), default=0)
    m = np.isin(lab, [i for i in range(1, n) if st[i, 4] >= min(40, big)]).astype(np.uint8)
    while True:  # bridge separate pieces
        n, lab = cv2.connectedComponents(m, 8)
        if n <= 2:
            break
        P = [np.argwhere(lab == i) for i in range(1, n)]
        tree = cKDTree(P[0])
        best = None
        for i in range(1, len(P)):
            d, j = tree.query(P[i])
            k = np.argmin(d)
            if best is None or d[k] < best[0]:
                best = (d[k], P[i][k], P[0][j[k]])
        cv2.line(m, tuple(int(v) for v in best[1][::-1]), tuple(int(v) for v in best[2][::-1]), 1, 3)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    pts = np.argwhere(m)
    H, W = m.shape
    idx = -np.ones(m.shape, int)
    idx[tuple(pts.T)] = np.arange(len(pts))
    I, J, cost, length = [], [], [], []
    for dy, dx, d in ((0, 1, 1), (1, 0, 1), (1, 1, 1.414), (1, -1, 1.414)):
        q = pts + [dy, dx]
        ok = (q[:, 0] < H) & (q[:, 1] < W) & (q[:, 0] >= 0) & (q[:, 1] >= 0)
        j = np.full(len(pts), -1)
        j[ok] = idx[q[ok, 0], q[ok, 1]]
        k = np.nonzero(j >= 0)[0]
        I += list(k)
        J += list(j[k])
        length += [d] * len(k)
        cost += list(d / (0.3 + 0.5 * (dt[tuple(pts[k].T)] + dt[tuple(pts[j[k]].T)])) ** 3)
    N = len(pts)
    A = sparse.csr_matrix((length, (I, J)), shape=(N, N))
    d0 = dijkstra(A, directed=False, indices=0)
    a = np.argmax(np.where(np.isfinite(d0), d0, -1))
    da = dijkstra(A, directed=False, indices=a)
    b = np.argmax(np.where(np.isfinite(da), da, -1))
    _, pred = dijkstra(sparse.csr_matrix((cost, (I, J)), shape=(N, N)), directed=False, indices=a, return_predecessors=True)
    path = [b]
    while path[-1] != a and pred[path[-1]] >= 0:
        path.append(pred[path[-1]])
    P = pts[path[::-1]][:, ::-1].astype(float)
    return P, dt[tuple(pts[path[::-1]].T)]


def gauss_smooth(P, sigma):
    """smooth a polyline given per point; the ends stay put"""
    k = int(3 * sigma) + 1
    k = min(k, len(P) - 1)
    if k < 1:
        return P
    pad = np.r_[2 * P[0] - P[k:0:-1], P, 2 * P[-1] - P[-2:-k - 2:-1]]
    g = np.exp(-0.5 * (np.arange(-k, k + 1) / sigma) ** 2)
    g /= g.sum()
    return np.stack([np.convolve(pad[:, i], g, 'valid') for i in range(P.shape[1])], 1)


def bead_pixel(img, mask):
    """centre of the black bead in the first frame, or None"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    near = cv2.dilate((mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    for thr in (80, 100, 120):
        dark = ((gray < thr) & (near > 0)).astype(np.uint8)
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, _, st, cen = cv2.connectedComponentsWithStats(dark, 8)
        if n > 1:
            i = 1 + int(np.argmax(st[1:, 4]))
            if st[i, 4] >= 25:
                return cen[i]
    return None


def measure(img, mask):
    """everything taken from the first frame (independent of the simulation parameters)"""
    path, half = centreline(mask)
    path_s = gauss_smooth(path, 3.0)
    bead = bead_pixel(img, mask)
    if bead is not None:
        j = int(np.argmin(((path_s - bead) ** 2).sum(1)))
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path_s, axis=0), axis=1))]
        if arc[j] > arc[-1] / 2:  # end A is the end next to the bead
            path, half, path_s, j = path[::-1], half[::-1], path_s[::-1], len(path) - 1 - j
    else:
        j = None
    return dict(path=path, half=half, bead_px=bead, bead_index=j)


def knot_profile(u, L, p):
    """rope half width (m) at arc positions u: thin cord plus two knots near each end"""
    r = np.full_like(u, p['r_thin'])
    for c in (p['knot_a1'], p['knot_a2'], L - p['knot_b2'], L - p['knot_b1']):
        k = np.exp(-((u - c) / p['knot_w']) ** 4)
        r = np.maximum(r, p['r_thin'] + (p['r_knot'] - p['r_thin']) * k)
    return r


def initial_state(meas, p, N=48):
    path, half = meas['path'], meas['half']
    X = M.backproject(path, p['r_thin'] + 0.001, p['dz'])
    step = np.median(np.linalg.norm(np.diff(X, axis=0), axis=1))
    X = gauss_smooth(X, max(1.0, 0.004 / max(step, 1e-4)))
    seg = np.linalg.norm(np.diff(X, axis=0), axis=1)
    arc = np.r_[0, np.cumsum(seg)]
    Lm = arc[-1]
    # the pale tufts at the ends are usually not in the mask
    te = p['tuft']
    L = float(np.clip((1 - p['len_mix']) * (Lm + 2 * te) + p['len_mix'] * p['length'], 0.17, 0.30))
    ext = (L - Lm) / 2
    u0, u1 = -ext, Lm + ext
    if ext < te:  # path too long: the end far from the camera is the badly measured one, trim there
        if np.linalg.norm(X[0] - M.CAM_CENTRE) <= np.linalg.norm(X[-1] - M.CAM_CENTRE):
            u0, u1 = -te, L - te
        else:
            u0, u1 = Lm + te - L, Lm + te
    ext = -u0
    u = np.linspace(u0, u1, N)
    xyz = np.stack([np.interp(u, arc, X[:, i]) for i in range(3)], 1)
    for end, sel in ((0, u < 0), (-1, u > Lm)):  # straight extension beyond the masked ends
        if sel.any():
            k = min(len(X) - 1, max(1, int(round(0.015 / max(step, 1e-4)))))
            t = X[end] - (X[k] if end == 0 else X[-1 - k])
            t /= np.linalg.norm(t) + 1e-12
            over = -u[sel] if end == 0 else u[sel] - Lm
            xyz[sel] = X[end] + t * over[:, None]
    s = u + ext  # arc position on the simulated rope, 0 .. L
    rcol = knot_profile(s, L, p)
    # half width seen in the first frame, in metres
    dist = np.linalg.norm(X - M.CAM_CENTRE, axis=1)
    hw = np.interp(u, arc, half * dist / M.FOCAL)
    j = meas['bead_index']
    if j is None:
        ub = 0.3 * Lm
    else:
        ub = arc[j]
    sb = ub + ext
    near_bead = np.abs(s - sb) < p['bead_h'] + 0.008
    hw = np.where(near_bead, rcol, np.clip(hw, 0.6 * p['r_thin'], 1.3 * p['r_knot']))
    rrend = p['r_scale'] * ((1 - p['r_mix']) * rcol + p['r_mix'] * hw)
    rest = np.full(N - 1, L / (N - 1))
    lift = p['bead_r'] * np.exp(-((s - sb) / 0.02) ** 2)
    xyz[:, 2] = M.table_z(xyz[:, 0], xyz[:, 1]) + p['dz'] + np.maximum(rcol, lift)
    h = L / (N - 1)
    s0 = sb / h
    smin = min(s0, (p['knot_a2'] + p['knot_w'] * 0.5 + p['bead_h']) / h)
    smax = max(s0, (L - p['knot_b2'] - p['knot_w'] * 0.5 - p['bead_h']) / h)
    i = int(np.clip(s0, 0, N - 2))
    b = xyz[i] + (xyz[i + 1] - xyz[i]) * (s0 - i)
    b[2] = M.table_z(b[0], b[1]) + p['dz'] + p['bead_r']
    massw = (rcol / p['r_thin']) ** 1.5
    return dict(x=np.ascontiguousarray(xyz), rad=np.ascontiguousarray(rcol), rrend=np.ascontiguousarray(rrend),
                massw=np.ascontiguousarray(massw), rest=rest, s0=float(s0), smin=float(smin), smax=float(smax),
                bead=np.ascontiguousarray(b), L=L, Lm=Lm)
