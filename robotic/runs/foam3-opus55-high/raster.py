"""Tiny numpy z-buffer rasterizer (no OpenGL needed) used for the foam masks."""
import numpy as np


def box_mesh(half):
    hx, hy, hz = half
    v = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
         (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return v[np.array(f)]


def cyl_mesh(r, hl, n=12):
    """cylinder along z, radius r, half length hl."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.c_[r * np.cos(a), r * np.sin(a)]
    T = []
    for i in range(n):
        j = (i + 1) % n
        p0, p1 = ring[i], ring[j]
        b0, b1, t0, t1 = [p0[0], p0[1], -hl], [p1[0], p1[1], -hl], [p0[0], p0[1], hl], [p1[0], p1[1], hl]
        T += [[b0, b1, t1], [b0, t1, t0], [[0, 0, hl], t0, t1], [[0, 0, -hl], b1, b0]]
    return np.array(T, float)


def sphere_mesh(r, n=8, m=5):
    T = []
    th = np.linspace(0, np.pi, m + 1)
    ph = np.linspace(0, 2 * np.pi, n + 1)
    P = lambda t, p: [r * np.sin(t) * np.cos(p), r * np.sin(t) * np.sin(p), r * np.cos(t)]
    for i in range(m):
        for j in range(n):
            a, b, c, d = P(th[i], ph[j]), P(th[i + 1], ph[j]), P(th[i + 1], ph[j + 1]), P(th[i], ph[j + 1])
            T += [[a, b, c], [a, c, d]]
    return np.array(T, float)


def capsule_mesh(r, p0, p1):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = np.linalg.norm(p1 - p0)
    z = (p1 - p0) / max(L, 1e-9)
    x = np.cross(z, [0, 0, 1.0]) if abs(z[2]) < 0.9 else np.cross(z, [1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.c_[x, y, z]
    c = (p0 + p1) / 2
    T = [cyl_mesh(r, L / 2) @ R.T + c, sphere_mesh(r) + p0, sphere_mesh(r) + p1]
    return np.concatenate(T)


def rasterize(tris_uvz, ids, zbuf, idbuf, bbox=None):
    """tris_uvz (n,3,3): pixel u, v and camera depth z. Writes nearest id per pixel."""
    Hh, Ww = zbuf.shape
    for t, gid in zip(tris_uvz, ids):
        if np.any(t[:, 2] <= 1e-3):
            continue
        u, v, z = t[:, 0], t[:, 1], t[:, 2]
        x0 = max(int(np.floor(u.min())), 0); x1 = min(int(np.ceil(u.max())), Ww - 1)
        y0 = max(int(np.floor(v.min())), 0); y1 = min(int(np.ceil(v.max())), Hh - 1)
        if x1 < x0 or y1 < y0:
            continue
        if bbox is not None and (x1 < bbox[0] or x0 > bbox[2] or y1 < bbox[1] or y0 > bbox[3]):
            continue
        den = (v[1] - v[2]) * (u[0] - u[2]) + (u[2] - u[1]) * (v[0] - v[2])
        if abs(den) < 1e-9:
            continue
        xs = np.arange(x0, x1 + 1) + 0.0
        ys = np.arange(y0, y1 + 1) + 0.0
        X, Y = np.meshgrid(xs, ys)
        w0 = ((v[1] - v[2]) * (X - u[2]) + (u[2] - u[1]) * (Y - v[2])) / den
        w1 = ((v[2] - v[0]) * (X - u[2]) + (u[0] - u[2]) * (Y - v[2])) / den
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        iz = w0 / z[0] + w1 / z[1] + w2 / z[2]
        depth = 1.0 / np.maximum(iz, 1e-9)
        sub = zbuf[y0:y1 + 1, x0:x1 + 1]
        upd = inside & (depth < sub)
        sub[upd] = depth[upd]
        idbuf[y0:y1 + 1, x0:x1 + 1][upd] = gid
