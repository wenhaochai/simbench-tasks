"""Start state of the rope from the first frame: segment, trace the centre line, lift it to the table."""
import heapq
import os
import numpy as np, cv2
import robot


_LUT = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'colour.npz'))['p']


def rope_probability(bgr):
    """colour table learned from the dev masks"""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB) >> 3
    return _LUT[lab[..., 0], lab[..., 1], lab[..., 2]] / 255.0


def segment(first_bgr, mask):
    """the given mask is coarse (it often misses the pale rope ends): take rope-coloured pixels around it"""
    m = mask > 0
    near = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) > 0
    p = cv2.GaussianBlur(rope_probability(first_bgr).astype(np.float32), (0, 0), 0.8)
    out = ((p > 0.55) & near).astype(np.uint8)
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((2, 2)))
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((5, 5)))
    n, l, st, _ = cv2.connectedComponentsWithStats(out, 8)
    if n <= 1: return m
    keep = [i for i in range(1, n) if (m & (l == i)).sum() > 0.04 * m.sum()]
    res = np.isin(l, keep)
    return res if res.sum() > 0.5 * m.sum() else m


def bead_pixels(first_bgr, seg, mask):
    lab = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2LAB)
    close = cv2.dilate((mask > 0).astype(np.uint8), np.ones((7, 7))) > 0
    d = (lab[..., 0] < 65) & close
    d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)))
    n, l, st, ce = cv2.connectedComponentsWithStats(d, 8)
    if n <= 1: return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[i, cv2.CC_STAT_AREA] < 25: return None
    return ce[i], l == i


def _dijkstra(m, cost, src):
    H, W = m.shape
    dist = np.full(m.shape, np.inf); prev = {}
    dist[src] = 0; q = [(0.0, src)]
    while q:
        d, (y, x) = heapq.heappop(q)
        if d > dist[y, x]: continue
        for dy, dx, w in ((-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)):
            a, b = y + dy, x + dx
            if 0 <= a < H and 0 <= b < W and m[a, b]:
                nd = d + w * cost[a, b]
                if nd < dist[a, b]:
                    dist[a, b] = nd; prev[(a, b)] = (y, x); heapq.heappush(q, (nd, (a, b)))
    return dist, prev


def centre_line(seg):
    """pixel path (x, y) along the middle of an elongated blob, from one far end to the other"""
    m = cv2.morphologyEx(seg.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7)))
    # join separate pieces so that one path can cross small gaps
    n, l = cv2.connectedComponents(m)
    k = 9
    while n > 2 and k < 60:
        m = cv2.morphologyEx(seg.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        n, l = cv2.connectedComponents(m); k += 6
    m = np.pad(m, 1) > 0
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    start = np.unravel_index(np.argmax(dt), dt.shape)
    one = np.ones(m.shape)
    d, _ = _dijkstra(m, one, start); d[~np.isfinite(d)] = -1
    a = np.unravel_index(np.argmax(d), d.shape)
    d, _ = _dijkstra(m, one, a); d[~np.isfinite(d)] = -1
    b = np.unravel_index(np.argmax(d), d.shape)
    cost = 1.0 / (0.3 + dt) ** 2
    _, prev = _dijkstra(m, cost, a)
    path = [b]
    while path[-1] != a: path.append(prev[path[-1]])
    p = np.array(path, float)[:, ::-1] - 1
    # smooth
    k = 4
    q = np.r_[np.repeat(p[:1], k, 0), p, np.repeat(p[-1:], k, 0)]
    q = np.stack([np.convolve(q[:, i], np.ones(2 * k + 1) / (2 * k + 1), 'valid') for i in (0, 1)], 1)
    q[0], q[-1] = p[0], p[-1]
    return q


def arclen(p):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def resample(p, s_new):
    """points of polyline p at arc lengths s_new; straight extrapolation beyond both ends"""
    s = arclen(p)
    out = np.stack([np.interp(s_new, s, p[:, k]) for k in range(p.shape[1])], 1)
    for end, sel, s0 in ((0, s_new < 0, 0.0), (-1, s_new > s[-1], s[-1])):
        if not sel.any(): continue
        i = np.searchsorted(s, min(0.012, s[-1]))
        d = (p[0] - p[max(i, 1)]) if end == 0 else (p[-1] - p[min(np.searchsorted(s, s[-1] - 0.012), len(p) - 2)])
        d = d / max(np.linalg.norm(d), 1e-9)
        out[sel] = p[end] + d * np.abs(s_new[sel] - s0)[:, None]
    return out


def observe(first_bgr, mask, height=0.0045):
    """-> dict: centre line on the plane z=height (m), arc position of the bead on it, segmentation"""
    seg = segment(first_bgr, mask)
    bead = bead_pixels(first_bgr, seg, mask)
    if bead is not None: seg = seg | (cv2.dilate(bead[1].astype(np.uint8), np.ones((3, 3))) > 0)
    path = centre_line(seg)
    xyz = robot.pixels_to_plane(path, height)
    s = arclen(xyz)
    sb = None
    if bead is not None:
        c = robot.pixels_to_plane(bead[0], 0.008)
        sb = float(s[np.argmin(np.linalg.norm(xyz[:, :2] - c[:2], axis=1))])
    # half width of the rope along the line (m): shows where the knots are
    dt = cv2.distanceTransform(np.pad(seg, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    xi = np.clip(path[:, 0].astype(int), 0, 639); yi = np.clip(path[:, 1].astype(int), 0, 479)
    width = dt[yi, xi] * robot.to_camera(xyz)[:, 2] / robot.F
    return dict(height=height, line=xyz, bead_s=sb, seg=seg, path=path, width=width, bead=None if bead is None else bead[1])
