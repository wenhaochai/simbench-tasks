"""Small ray caster in numpy (boxes, capsules, cylinders). No GPU or GL needed."""
import numpy as np
import cv2
import scene
from scene import T, arm_fk, arm_geoms


def robot_prims(hand, joints, fingers, dev=None):
    """world-frame shapes of the whole robot; dev = simulated deflection of the hand"""
    links = arm_fk(joints)
    F = hand.frames(links[7], fingers)
    if dev is not None:
        F = {k: dev @ M for k, M in F.items()}
    out = []
    for g in arm_geoms():
        out.append((g['type'], g['size'], links[g['body']], g))
    for g in hand.geoms:
        out.append((g['type'], g['size'], F[g['body']], g))
    return [(t, s, M[:3, :3] @ g['pos'] + M[:3, 3], M[:3, :3] @ g['rot'], g['color']) for t, s, M, g in out]


def half_extent(kind, s):
    if kind == 'box':
        return s
    r, h = s
    return np.array([r, r, h + (r if kind == 'capsule' else 0)])


_SIGNS = np.array([(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)


def screen_box(cam, kind, s, p, Rm, clip):
    uv = cam.project((_SIGNS * half_extent(kind, s)) @ Rm.T + p)
    x0, y0 = np.floor(uv.min(0)).astype(int) - 1
    x1, y1 = np.ceil(uv.max(0)).astype(int) + 2
    X0, Y0, X1, Y1 = clip
    x0, y0, x1, y1 = max(x0, X0), max(y0, Y0), min(x1, X1), min(y1, Y1)
    return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None


def hit(kind, s, o, d):
    """ray (o + t d) in the shape frame; returns t (inf = miss) and the local normal"""
    n = np.zeros(d.shape)
    inf = np.inf
    if kind == 'box':
        d = np.where(np.abs(d) < 1e-9, 1e-9, d)
        a, b = (-s - o) / d, (s - o) / d
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        tn, tf = lo.max(-1), hi.min(-1)
        t = np.where((tn < tf) & (tn > 0), tn, inf)
        ax = lo.argmax(-1)
        for k in range(3):
            m = ax == k
            n[..., k][m] = -np.sign(d[..., k][m])
        return t, n
    r, h = s
    dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
    a = dx * dx + dy * dy + 1e-12
    b = o[0] * dx + o[1] * dy
    disc = b * b - a * (o[0] ** 2 + o[1] ** 2 - r * r)
    ts = (-b - np.sqrt(np.maximum(disc, 0))) / a
    z = o[2] + ts * dz
    ok = (disc > 0) & (np.abs(z) <= h) & (ts > 0)
    t = np.where(ok, ts, inf)
    n[..., 0] = np.where(ok, (o[0] + ts * dx) / r, 0)
    n[..., 1] = np.where(ok, (o[1] + ts * dy) / r, 0)
    for end in (-h, h):
        if kind == 'cyl':
            tc = (end - o[2]) / np.where(np.abs(dz) < 1e-9, 1e-9, dz)
            x, y = o[0] + tc * dx, o[1] + tc * dy
            m = (x * x + y * y <= r * r) & (tc > 0) & (tc < t)
            t = np.where(m, tc, t)
            n[m] = (0, 0, np.sign(end))
        else:
            oz = o[2] - end
            A = a + dz * dz
            B = b + oz * dz
            D = B * B - A * (o[0] ** 2 + o[1] ** 2 + oz * oz - r * r)
            tc = (-B - np.sqrt(np.maximum(D, 0))) / A
            m = (D > 0) & (tc > 0) & (tc < t)
            t = np.where(m, tc, t)
            n[m] = np.stack([o[0] + tc[m] * dx[m], o[1] + tc[m] * dy[m], oz + tc[m] * dz[m]], -1) / r
    return t, n


def box_mask(cam, center, Rm, half, robot):
    """visible part of the box: box pixels with no robot shape in front"""
    full = np.zeros((cam.H, cam.W), bool)
    bb = screen_box(cam, 'box', half, center, Rm, (0, 0, cam.W, cam.H))
    if bb is None:
        return full
    x0, y0, x1, y1 = bb
    D = cam.D[y0:y1, x0:x1]
    t, _ = hit('box', half, (cam.C - center) @ Rm, D @ Rm)
    vis = np.isfinite(t)
    for kind, s, p, Q, _c in robot:
        sb = screen_box(cam, kind, s, p, Q, bb)
        if sb is None:
            continue
        a, b, c, d = sb
        sel = vis[b - y0:d - y0, a - x0:c - x0]
        if not sel.any():
            continue
        tr, _ = hit(kind, s, (cam.C - p) @ Q, D[b - y0:d - y0, a - x0:c - x0][sel] @ Q)
        vis[b - y0:d - y0, a - x0:c - x0][sel] = tr > t[b - y0:d - y0, a - x0:c - x0][sel]
    full[y0:y1, x0:x1] = vis
    return full


def masks(cam, hand, joints, sim):
    """box masks of all frames of one simulated run"""
    return np.stack([box_mask(cam, sim['pos'][i], sim['rot'][i], sim['half'],
                              robot_prims(hand, joints[i], sim['fingers'][i], sim['dev'][i])) for i in range(len(joints))])


def trace(cam, prims):
    """depth image of a set of shapes"""
    z = np.full((cam.H, cam.W), np.inf)
    idx = np.full((cam.H, cam.W), -1)
    for n, (kind, s, p, Q, _c) in enumerate(prims):
        bb = screen_box(cam, kind, s, p, Q, (0, 0, cam.W, cam.H))
        if bb is None:
            continue
        x0, y0, x1, y1 = bb
        t, _ = hit(kind, s, (cam.C - p) @ Q, cam.D[y0:y1, x0:x1] @ Q)
        m = t < z[y0:y1, x0:x1]
        z[y0:y1, x0:x1][m] = t[m]
        idx[y0:y1, x0:x1][m] = n
    return z, idx
