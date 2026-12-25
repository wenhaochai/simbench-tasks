"""Rope state at the first frame: centre line from the mask, lifted onto the table, radii, bead."""
import numpy as np
import cv2
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.ndimage import gaussian_filter1d


def centerline(mask):
    """ordered pixel centre line (x, y) of a binary rope mask (longest geodesic path)."""
    m = (mask > 0).astype(np.uint8)
    work = m
    n, lab = cv2.connectedComponents(m)
    if n > 2:  # bridge gaps (e.g. a thin part lost in the mask)
        for r in range(1, 40):
            mm = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
            if cv2.connectedComponents(mm)[0] == 2:
                work = mm
                break
    dt = cv2.distanceTransform(work, cv2.DIST_L2, 5)
    ys, xs = np.nonzero(work)
    N = len(xs)
    idx = -np.ones(work.shape, int); idx[ys, xs] = np.arange(N)
    rows, cols, w = [], [], []
    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        y2, x2 = ys + dy, xs + dx
        ok = (y2 < work.shape[0]) & (x2 >= 0) & (x2 < work.shape[1])
        ok[ok] &= work[y2[ok], x2[ok]] > 0
        a = np.arange(N)[ok]; b = idx[y2[ok], x2[ok]]
        L = np.hypot(dy, dx)
        c = L / (0.5 + np.minimum(dt[ys[ok], xs[ok]], dt[y2[ok], x2[ok]])) ** 2
        rows += [a, b]; cols += [b, a]; w += [c, c]
    G = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)).tocsr()
    Gl = G.copy(); Gl.data = np.ones_like(Gl.data)
    d0 = dijkstra(Gl, indices=0)
    a = int(np.argmax(np.where(np.isinf(d0), -1, d0)))
    da = dijkstra(Gl, indices=a)
    b = int(np.argmax(np.where(np.isinf(da), -1, da)))
    _, pred = dijkstra(G, indices=a, return_predecessors=True)
    path = [b]
    while path[-1] != a and path[-1] >= 0:
        path.append(pred[path[-1]])
    P = np.stack([xs[path], ys[path]], 1).astype(float)[::-1]
    # extend both ends to the mask boundary along the end tangent
    def extend(Q):
        tip = Q[-1]; tan = Q[-1] - Q[max(0, len(Q) - 6)]
        nt = np.linalg.norm(tan)
        if nt < 1e-6:
            return Q
        tan = tan / nt
        ext = []
        for k in range(1, 30):
            p = tip + k * tan
            x, y = int(round(p[0])), int(round(p[1]))
            if not (0 <= x < m.shape[1] and 0 <= y < m.shape[0]) or not m[y, x]:
                break
            ext.append(p)
        return np.concatenate([Q, np.array(ext)]) if ext else Q
    P = extend(P)
    P = extend(P[::-1])[::-1]
    return P, cv2.distanceTransform(m, cv2.DIST_L2, 5)


def resample(X, n):
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))])
    si = np.linspace(0, s[-1], n)
    return np.stack([np.interp(si, s, X[:, k]) for k in range(X.shape[1])], 1)


def rope_from_first_frame(img, mask, cam, seg_len=0.01, r_thin=0.0033, z0=0.0, ext=0.003,
                          bead_r=0.0095, bead_drop=0.002, bead_w=0.02):
    """returns dict: nodes (N+1,3), seg_w (N,) widths, seg_dark (N,), bead_s (arc length of the bead or None),
    bead_c (3,) bead centre"""
    P, dt = centerline(mask)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dark = ((mask > 0) & (hsv[..., 2] < 70)).astype(np.uint8)
    nd, dl, dst, _ = cv2.connectedComponentsWithStats(dark)
    ub = None
    if nd > 1:  # the bead is the largest dark blob (shadows under knots are small)
        k = 1 + int(np.argmax(dst[1:, 4]))
        if dst[k, 4] >= 40:
            dark = (dl == k)
            yy, xx = np.nonzero(dark)
            ub = np.array([xx.mean(), yy.mean()])
        else:
            dark = np.zeros_like(dark, bool)
    dark = dark.astype(np.float32)
    Cc = cam.center
    # width in metres along the path (first guess with a thin rope on the table)
    X0 = cam.backproject_plane(P, z0 + r_thin)
    depth = np.linalg.norm(X0 - Cc, axis=1)
    pi = np.clip(P.round().astype(int), [0, 0], [mask.shape[1] - 1, mask.shape[0] - 1])
    width = 2 * dt[pi[:, 1], pi[:, 0]] * depth / cam.f
    width = gaussian_filter1d(width, 2, mode='nearest')
    rad = np.clip(width / 2, r_thin, 0.009)
    # lift each centre-line pixel onto the plane at its own radius
    X = np.array([cam.backproject_plane(p[None], z0 + r)[0] for p, r in zip(P, rad)])
    X = np.stack([gaussian_filter1d(X[:, k], 2.5, mode='nearest') for k in range(3)], 1)
    dk = cv2.blur(dark, (7, 7))[pi[:, 1], pi[:, 0]]
    if ext > 0:  # the mask tends to miss the fuzzy rope ends: extend along the end tangents
        def tang(Q):
            s_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
            j = min(len(Q) - 1, int(np.searchsorted(s_, 0.01)))
            t = Q[0] - Q[j]; t[2] = 0
            return t / max(np.linalg.norm(t), 1e-9)
        X = np.concatenate([[X[0] + ext * tang(X)], X, [X[-1] + ext * tang(X[::-1])]])
        width = np.concatenate([[width[0]], width, [width[-1]]])
        dk = np.concatenate([[dk[0]], dk, [dk[-1]]])
        P = np.concatenate([[P[0]], P, [P[-1]]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))])
    bead_s, bead_c = None, None
    if ub is not None:
        # the bead sits on the table; the rope runs through its hole (near the bottom of the hole)
        bead_c = cam.backproject_plane(ub[None], z0 + bead_r)[0]
        j = int(np.argmin(np.linalg.norm(P - ub, axis=1)))
        bead_s = float(s[j])
        target = bead_c - np.array([0, 0, bead_drop])
        u = (s - bead_s) / bead_w
        bump = np.where(np.abs(u) < 1, 0.5 * (1 + np.cos(np.pi * u)), 0.0)
        X = X + bump[:, None] * (target - X[j])[None]
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))])
        bead_s = float(s[j])
    L = s[-1]
    N = max(6, int(round(L / seg_len)))
    nodes = resample(X, N + 1)
    sm = (np.arange(N) + 0.5) / N * L
    def seg_stat(v, f):
        out = []
        for a in sm:
            sel = (s >= a - 0.5 * L / N) & (s <= a + 0.5 * L / N)
            out.append(f(v[sel]) if sel.any() else np.interp(a, s, v))
        return np.array(out)
    seg_w = seg_stat(width, np.median)
    seg_dark = seg_stat(dk, np.max)
    return dict(nodes=nodes, seg_w=seg_w, bead_s=bead_s, bead_c=bead_c, length=L, seg_dark=seg_dark)
