"""Tiny software rasteriser (z-buffer) used for the band masks and the videos."""
import numpy as np


def raster_tris(P2, Z, tris, zbuf, ibuf=None, ids=None, W=640, H=480):
    """P2 (n,2) pixel coords, Z (n,) depth, tris (m,3) indices.  Writes min depth into zbuf
    (and the triangle id into ibuf).  Returns nothing."""
    for k, (a, b, c) in enumerate(tris):
        za, zb, zc = Z[a], Z[b], Z[c]
        if za <= 0 or zb <= 0 or zc <= 0:
            continue
        xa, ya = P2[a]
        xb, yb = P2[b]
        xc, yc = P2[c]
        x0 = int(max(np.floor(min(xa, xb, xc)), 0))
        x1 = int(min(np.ceil(max(xa, xb, xc)), W - 1))
        y0 = int(max(np.floor(min(ya, yb, yc)), 0))
        y1 = int(min(np.ceil(max(ya, yb, yc)), H - 1))
        if x1 < x0 or y1 < y0:
            continue
        den = (yb - yc) * (xa - xc) + (xc - xb) * (ya - yc)
        if abs(den) < 1e-9:
            continue
        xs = np.arange(x0, x1 + 1) + 0.0
        ys = np.arange(y0, y1 + 1)[:, None] + 0.0
        l1 = ((yb - yc) * (xs - xc) + (xc - xb) * (ys - yc)) / den
        l2 = ((yc - ya) * (xs - xc) + (xa - xc) * (ys - yc)) / den
        l3 = 1 - l1 - l2
        e = -1e-6
        inside = (l1 >= e) & (l2 >= e) & (l3 >= e)
        if not inside.any():
            continue
        z = l1 * za + l2 * zb + l3 * zc
        sub = zbuf[y0:y1 + 1, x0:x1 + 1]
        upd = inside & (z < sub)
        sub[upd] = z[upd]
        if ibuf is not None:
            ibuf[y0:y1 + 1, x0:x1 + 1][upd] = ids[k]


def box_mesh(M, c, h):
    """world vertices (8,3) and triangles (12,3) of an oriented box (centre c, half h) in frame M"""
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    V = np.asarray(c) + s * np.asarray(h)
    V = V @ M[:3, :3].T + M[:3, 3]
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return V, F


def cyl_mesh(p0, axis, L, r, n=24):
    """capped cylinder from p0 along unit axis, length L, radius r"""
    axis = np.asarray(axis, float)
    a = np.cross(axis, [0, 0, 1.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(axis, [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(axis, a)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.cos(t)[:, None] * a + np.sin(t)[:, None] * b
    V0 = p0 + r * ring
    V1 = p0 + axis * L + r * ring
    V = np.vstack([V0, V1, [p0], [p0 + axis * L]])
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
    return V, np.array(F)


def capsule_mesh(p0, p1, r, n=12, m=4):
    """capsule between world points p0, p1 (radius r): cylinder + hemispherical ends"""
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    ax = p1 - p0
    L = np.linalg.norm(ax)
    ax = ax / L if L > 1e-9 else np.array([0, 0, 1.0])
    a = np.cross(ax, [0, 0, 1.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(ax, [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(ax, a)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.cos(t)[:, None] * a + np.sin(t)[:, None] * b
    rings = []
    # bottom hemisphere (from pole to equator), then top hemisphere (equator to pole)
    for k in range(1, m + 1):
        ph = np.pi / 2 * k / m
        rings.append(p0 - ax * r * np.cos(ph) + ring * r * np.sin(ph))
    for k in range(m, 0, -1):
        ph = np.pi / 2 * k / m
        rings.append(p1 + ax * r * np.cos(ph) + ring * r * np.sin(ph))
    V = np.vstack(rings + [p0[None] - ax * r, p1[None] + ax * r])
    nr = len(rings)
    F = []
    for k in range(nr - 1):
        for i in range(n):
            j = (i + 1) % n
            F += [[k * n + i, k * n + j, (k + 1) * n + j], [k * n + i, (k + 1) * n + j, (k + 1) * n + i]]
    pb, pt = nr * n, nr * n + 1
    for i in range(n):
        j = (i + 1) % n
        F += [[pb, j, i], [pt, (nr - 1) * n + i, (nr - 1) * n + j]]
    return V, np.array(F)
