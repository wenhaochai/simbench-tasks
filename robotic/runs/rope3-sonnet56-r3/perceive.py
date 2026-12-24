"""Rope start state from the first frame and its mask."""
import numpy as np, cv2
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.optimize import least_squares
from calib import *

def segment(img, mask):
    h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(int)
    k = lambda n: np.ones((n, n), np.uint8)
    near = cv2.dilate(mask, k(19)) > 0
    yellow = near & (h[..., 0] >= 15) & (h[..., 0] <= 40) & (h[..., 1] > 65) & (h[..., 2] > 60)
    dark = (cv2.dilate(mask, k(5)) > 0) & (h[..., 2] < 75)
    seg = ((mask > 0) | (dark & (cv2.dilate(mask, k(3)) > 0))).astype(np.uint8)
    seg = cv2.morphologyEx(seg, cv2.MORPH_CLOSE, k(3))
    n, lab, st, _ = cv2.connectedComponentsWithStats(seg)
    if n > 2:
        big = st[1:, 4].max()
        seg = np.isin(lab, [i for i in range(1, n) if st[i, 4] > max(20, .02 * big)]).astype(np.uint8)
    core = (seg > 0) & (yellow | dark)
    return seg, dark & (seg > 0), core

def centerline(seg, core):
    """geodesic path between the two farthest pixels, following the middle of the region (pixels, uv)"""
    seg = seg.copy()
    while True:                       # bridge gaps (thin parts missing from the mask)
        n, lab, st, _ = cv2.connectedComponentsWithStats(seg)
        if n <= 2:
            break
        main = 1 + np.argmax(st[1:, 4])
        d, near = cv2.distanceTransformWithLabels((lab != main).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        other = (lab > 0) & (lab != main)
        q = np.argwhere(other)[np.argmin(d[other])]
        m = np.argwhere(lab == main)
        p = m[np.argmin(((m - q)**2).sum(1))]
        if np.linalg.norm(p - q) > 70:
            seg[lab != main] = 0
            break
        cv2.line(seg, (int(p[1]), int(p[0])), (int(q[1]), int(q[0])), 1, 5)
    dt = cv2.distanceTransform(seg, cv2.DIST_L2, 5)
    ys, xs = np.nonzero(seg); N = len(ys)
    idx = -np.ones(seg.shape, int); idx[ys, xs] = np.arange(N)
    I, J, W, L = [], [], [], []
    pad = np.pad(idx, 1, constant_values=-1)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        nb = pad[ys + 1 + dy, xs + 1 + dx]; ok = nb >= 0
        a, b = np.arange(N)[ok], nb[ok]; l = np.hypot(dx, dy)
        off = 1 + 3 * ~core[ys[a], xs[a]]
        cost = l * off * (1 / (0.3 + (dt[ys[a], xs[a]] + dt[ys[b], xs[b]]) / 2)**2)
        I.append(a); J.append(b); W.append(cost); L.append(np.full(len(a), l))
    I, J, W, L = map(np.concatenate, (I, J, W, L))
    G = csr_matrix((L, (I, J)), (N, N))
    far = lambda s: int(np.argmax(np.nan_to_num(dijkstra(G, directed=False, indices=s), posinf=-1)))
    a = far(0); b = far(a); a = far(b)
    _, pred = dijkstra(csr_matrix((W, (I, J)), (N, N)), directed=False, indices=a, return_predecessors=True)
    path = [b]
    while path[-1] != a and pred[path[-1]] >= 0:
        path.append(pred[path[-1]])
    return np.c_[xs[path], ys[path]].astype(float)

def rope_start(img, mask, length=0.225, z=0.006, trim=5.0, smooth=0.004):
    """nodes (NSEG+1,3) of the rope on the table: a chain of the rope's length, as straight as the
    first-frame silhouette allows. Node 0 is the end next to the bead."""
    seg, dark, core = segment(img, mask)
    uv = centerline(seg, core)
    k = min(9, len(uv) // 4 * 2 + 1)
    pad = np.pad(uv, ((k // 2, k // 2), (0, 0)), mode='reflect', reflect_type='odd')
    uv = np.c_[[np.convolve(pad[:, i], np.ones(k) / k, 'valid') for i in range(2)]].T
    bead = bead_xy = None
    if dark.sum() > 20:
        n, lab, st, ct = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
        bead = ct[1 + np.argmax(st[1:, 4])]
        bead_xy = unproject(bead, 0.010)[:2]
        if np.linalg.norm(uv[-1] - bead) < np.linalg.norm(uv[0] - bead):
            uv = uv[::-1]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(uv, axis=0), axis=1))]
    t = min(trim, s[-1] * 0.1)
    q = np.linspace(t, s[-1] - t, 60)
    uv = np.stack([np.interp(q, s, uv[:, i]) for i in range(2)], 1)
    P = unproject(uv, z)
    N = 26
    seglen = length / (N - 1)
    sp = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]
    q = np.linspace(0, 1, N) * sp[-1]
    X0 = np.stack([np.interp(q, sp, P[:, i]) for i in range(2)], 1)
    mid = X0.mean(0)
    X0 = mid + (X0 - mid) * min(1, length / (sp[-1] + 1e-9))
    frac = np.linspace(0, 1, 120)

    def res(x):
        X = x.reshape(N, 2)
        U = project(np.c_[X, np.full(N, z)])[0]
        D = np.stack([np.interp(frac * (N - 1), np.arange(N), U[:, i]) for i in range(2)], 1)
        d2 = ((uv[:, None] - D[None])**2).sum(2)
        near = D[d2.argmin(1)] - uv
        back = D - uv[d2.argmin(0)]
        return np.r_[near.ravel() / 6, back.ravel() / 12,
                     (np.linalg.norm(np.diff(X, axis=0), axis=1) - seglen) / 0.0005,
                     np.diff(X, 2, axis=0).ravel() / smooth,
                     (U[0] - uv[0]) / 4, (U[-1] - uv[-1]) / 6]

    x = least_squares(res, X0.ravel(), loss='soft_l1', max_nfev=25, x_scale=0.01).x
    return np.c_[x.reshape(N, 2), np.full(N, z)], bead_xy
