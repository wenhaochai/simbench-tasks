"""Start state of the band from the first frame: skeleton of the mask -> loop -> 3D ribbon on the table."""
import numpy as np, cv2
from scipy.ndimage import uniform_filter1d, map_coordinates


def _thin(img):
    """Zhang-Suen thinning, vectorised."""
    a = np.pad(img.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            p2 = np.roll(a, 1, 0); p6 = np.roll(a, -1, 0); p4 = np.roll(a, -1, 1); p8 = np.roll(a, 1, 1)
            p3 = np.roll(p2, -1, 1); p9 = np.roll(p2, 1, 1); p5 = np.roll(p6, -1, 1); p7 = np.roll(p6, 1, 1)
            ring = [p2, p3, p4, p5, p6, p7, p8, p9]
            B = sum(r.astype(np.int16) for r in ring)
            A = sum(((ring[i] == 0) & (ring[(i + 1) % 8] == 1)).astype(np.int16) for i in range(8))
            c = (a == 1) & (B >= 2) & (B <= 6) & (A == 1)
            if step == 0:
                c &= ((p2 & p4 & p6) == 0) & ((p4 & p6 & p8) == 0)
            else:
                c &= ((p2 & p4 & p8) == 0) & ((p2 & p6 & p8) == 0)
            if c.any():
                a[c] = 0; changed = True
        if not changed:
            return a[1:-1, 1:-1].astype(bool)


NB = [(-1, 0), (0, 1), (1, 0), (0, -1), (-1, 1), (1, 1), (1, -1), (-1, -1)]


def _longest_cycle(sk):
    """Prune spurs, then return the longest simple loop of the skeleton as ordered (y,x) pixels."""
    pts = set(map(tuple, np.argwhere(sk)))

    def neigh(p):
        out = []
        for k, (dy, dx) in enumerate(NB):
            q = (p[0] + dy, p[1] + dx)
            if q not in pts:
                continue
            if k >= 4 and ((p[0] + dy, p[1]) in pts or (p[0], p[1] + dx) in pts):
                continue  # diagonal already reachable by two straight steps
            out.append(q)
        return out

    stack = [p for p in pts if len(neigh(p)) <= 1]
    while stack:
        p = stack.pop()
        if p in pts and len(neigh(p)) <= 1:
            ns = neigh(p); pts.discard(p); stack.extend(ns)
    best = []
    seen_global = set()
    for start in sorted(pts):
        if start in seen_global:
            continue
        # BFS spanning tree; every non-tree edge closes a cycle, keep the longest one
        parent = {start: None}; order = [start]
        for p in order:
            for q in neigh(p):
                if q not in parent:
                    parent[q] = p; order.append(q)
        seen_global |= set(parent)

        def path(p):
            out = []
            while p is not None:
                out.append(p); p = parent[p]
            return out
        for p in order:
            for q in neigh(p):
                if q > p and parent[q] != p and parent[p] != q:
                    a, b = path(p), path(q)
                    sb = set(b)
                    i = next(i for i, v in enumerate(a) if v in sb)
                    j = b.index(a[i])
                    cyc = a[:i + 1] + b[:j][::-1]
                    if len(cyc) > len(best):
                        best = cyc
    return np.array(best)


def _adj(pts):
    def neigh(p):
        out = []
        for k, (dy, dx) in enumerate(NB):
            q = (p[0] + dy, p[1] + dx)
            if q in pts and not (k >= 4 and ((p[0] + dy, p[1]) in pts or (p[0], p[1] + dx) in pts)):
                out.append(q)
        return out
    return neigh


def _longest_paths(sk):
    """longest path (ordered y,x pixels) of every connected piece of an open skeleton"""
    pts = set(map(tuple, np.argwhere(sk)))
    neigh = _adj(pts)

    def far(a):
        par = {a: None}; q = [a]
        for p in q:
            for r in neigh(p):
                if r not in par:
                    par[r] = p; q.append(r)
        return q[-1], par

    out, seen = [], set()
    for p in sorted(pts):
        if p in seen:
            continue
        a, par = far(p); seen |= set(par)
        b, par = far(a)
        path = []
        while b is not None:
            path.append(b); b = par[b]
        out.append(np.array(path))
    return out


def _join(paths, total):
    """close open arcs (the arm hides part of the loop) with smooth bridges between the nearest free ends"""
    paths = sorted([p[:, ::-1].astype(float) for p in paths if len(p) > max(12, 0.06 * total)], key=len, reverse=True)
    if not paths:
        return None

    def tangent(p):  # outgoing direction at the last point
        k = min(18, len(p) - 1)
        d = p[-1] - p[-1 - k]
        return d / (np.linalg.norm(d) + 1e-9)

    def bridge(a, ta, b, tb):
        g = np.linalg.norm(b - a)
        t = np.linspace(0, 1, max(int(g), 2))[1:-1][:, None]
        c1, c2 = a + ta * g * 0.4, b + tb * g * 0.4
        return (1 - t) ** 3 * a + 3 * t * (1 - t) ** 2 * c1 + 3 * t ** 2 * (1 - t) * c2 + t ** 3 * b

    loop = paths.pop(0)
    while paths:
        end = loop[-1]
        opts = [(np.linalg.norm(end - (p[0] if f else p[-1])), i, f) for i, p in enumerate(paths) for f in (True, False)]
        g, i, f = min(opts)
        if g > np.linalg.norm(end - loop[0]) and len(loop) > 0.7 * total:
            break
        p = paths.pop(i)
        if not f:
            p = p[::-1]
        loop = np.concatenate([loop, bridge(end, tangent(loop), p[0], tangent(p[::-1])), p])
    loop = np.concatenate([loop, bridge(loop[-1], tangent(loop), loop[0], tangent(loop[::-1]))])
    return loop


def centerline_px(mask):
    """Closed centreline (x,y) of the loop in the mask and the apparent width (px) along it."""
    m = (mask > 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 2:
        big = st[1:, 4].max()
        m = np.isin(lab, [i for i in range(1, n) if st[i, 4] > 0.03 * big]).astype(np.uint8)
    c = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    # fill small holes left by loose threads
    cnts, hier = cv2.findContours(c, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for i, h in enumerate(cnts):
        if hier[0][i][3] >= 0 and cv2.contourArea(h) < 150:
            cv2.drawContours(c, [h], -1, 1, -1)
    sk = _thin(c)
    total = sk.sum()
    cyc = _longest_cycle(sk)
    hull = cv2.contourArea(cv2.convexHull(np.argwhere(m).astype(np.int32)))
    xy = None
    if len(cyc) > 60 and cv2.contourArea(cyc.astype(np.int32)) > 0.45 * hull:
        xy = cyc[:, ::-1].astype(float)
    else:
        xy = _join(_longest_paths(sk), total)
    if xy is None or len(xy) < 16:  # no usable skeleton (a blob): take the outline of the largest piece
        outline = max(cv2.findContours(c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)
        xy = outline[np.linspace(0, len(outline) - 1, 64).astype(int)]
    dist = cv2.distanceTransform(c, cv2.DIST_L2, 5)
    xy = uniform_filter1d(xy, 7, axis=0, mode='wrap')
    wid = 2 * map_coordinates(dist, [xy[:, 1], xy[:, 0]], order=1) - 1
    seen = map_coordinates(dist, [xy[:, 1], xy[:, 0]], order=0) > 0
    if seen.any():
        wid[~seen] = np.median(wid[seen])
    wid = uniform_filter1d(np.maximum(wid, 2), 11, mode='wrap')
    return xy, wid


def ribbon_from_mask(mask, cam, P):
    """3D start positions (N, R, 3) and centreline length."""
    N, R = int(P['N']), int(P['R'])
    xy, wid = centerline_px(mask)
    wband, thick = P['width'], 0.0015
    zt = P['zt']
    C = cam.centre()
    d = cam.rays(xy)
    h = np.full(len(xy), 0.006)
    phi = np.zeros(len(xy))
    for _ in range(3):
        s = (zt + h - C[2]) / d[:, 2]
        X = C + d * s[:, None]
        dist = np.linalg.norm(X - C, axis=1)
        tang = uniform_filter1d(np.roll(X, -4, 0) - np.roll(X, 4, 0), 9, axis=0, mode='wrap')
        tang[:, 2] = 0; tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12
        nh = np.c_[tang[:, 1], -tang[:, 0], np.zeros(len(tang))]
        view = (C - X) / dist[:, None]
        app = np.maximum(wid - P['width_bias'], 1.0) * dist / cam.f
        # apparent width of the cross-section as a function of the tilt from the table
        phis = np.linspace(0.05, np.pi / 2, 40)
        dirs = np.cos(phis)[None, :, None] * nh[:, None, :] + np.sin(phis)[None, :, None] * np.array([0, 0, 1.0])
        dv = np.einsum('ijk,ik->ij', dirs, view)
        perp = dirs - dv[..., None] * view[:, None, :]
        nimg = np.cross(view, tang)
        nimg /= np.linalg.norm(nimg, axis=1, keepdims=True) + 1e-12
        model = np.abs(np.einsum('ijk,ik->ij', perp, nimg)) * wband + thick
        phi = phis[np.argmin(np.abs(model - app[:, None]) - 1e-5 * np.sin(phis)[None, :], axis=1)]
        phi = np.maximum(uniform_filter1d(phi, 15, mode='wrap'), P['phi_min'])
        h = 0.5 * wband * np.sin(phi) + 0.001
    s = (zt + h - C[2]) / d[:, 2]
    X = C + d * s[:, None]
    X = uniform_filter1d(X, 5, axis=0, mode='wrap')
    # resample evenly along the loop
    seg = np.linalg.norm(np.roll(X, -1, 0) - X, axis=1)
    cum = np.r_[0, np.cumsum(seg)]
    L = cum[-1]
    u = np.arange(N) * L / N
    Xc = np.stack([np.interp(u, cum, np.r_[X[:, k], X[0, k]]) for k in range(3)], 1)
    ph = np.interp(u, cum, np.r_[phi, phi[0]])
    tang = np.roll(Xc, -1, 0) - np.roll(Xc, 1, 0)
    tang[:, 2] = 0; tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12
    nh = np.c_[tang[:, 1], -tang[:, 0], np.zeros(N)]
    # outward-leaning cross direction
    if np.mean(np.sum(nh[:, :2] * (Xc[:, :2] - Xc[:, :2].mean(0)), 1)) < 0:
        nh = -nh
    cross = np.cos(ph)[:, None] * nh + np.sin(ph)[:, None] * np.array([0, 0, 1.0])
    offs = np.linspace(-0.5, 0.5, R) * P['rowspan']
    ribbon = Xc[:, None, :] + offs[None, :, None] * cross[:, None, :]
    low = ribbon[..., 2].min(1)
    ribbon[..., 2] += np.maximum(zt + P['radius'] - low, 0)[:, None]
    return ribbon, L
