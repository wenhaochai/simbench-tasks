"""A small numpy ray caster: convex polyhedra, cylinders, capsules and spheres. No OpenGL needed.
Image convention: pixel j covers [j, j+1); u = fx*x/z + cx."""
import numpy as np


class Camera:
    def __init__(self, R, t, f, c, size):
        self.R = np.asarray(R, float)          # world -> camera
        self.t = np.asarray(t, float)
        self.f = np.asarray(f, float)
        self.c = np.asarray(c, float)
        self.size = (int(size), int(size)) if np.isscalar(size) else (int(size[0]), int(size[1]))  # (w, h)
        self.pos = -self.R.T @ self.t

    @staticmethod
    def look_at(eye, target, fov_deg, size, up=(0, 0, 1)):
        eye = np.asarray(eye, float)
        z = np.asarray(target, float) - eye
        z /= np.linalg.norm(z)
        x = np.cross(z, np.asarray(up, float))
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z])
        w, h = (size, size) if np.isscalar(size) else size
        f = (w / 2) / np.tan(np.radians(fov_deg) / 2)
        return Camera(R, -R @ eye, (f, f), (w / 2, h / 2), (w, h))

    def project(self, P):
        q = P @ self.R.T + self.t
        z = np.maximum(q[..., 2:], 1e-3)
        return q[..., :2] / z * self.f + self.c, q[..., 2]

    def rays(self, x0, y0, x1, y1, ss):
        """directions (h, w, 3) for supersampled pixels of the window [x0,x1) x [y0,y1); ray
        parameter t equals the camera depth"""
        u = x0 + (np.arange((x1 - x0) * ss) + 0.5) / ss
        v = y0 + (np.arange((y1 - y0) * ss) + 0.5) / ss
        d = np.empty((len(v), len(u), 3))
        d[..., 0] = (u[None, :] - self.c[0]) / self.f[0]
        d[..., 1] = (v[:, None] - self.c[1]) / self.f[1]
        d[..., 2] = 1.0
        return d @ self.R


class Prim:
    """kind 'poly': planes (n, d) with n.x <= d in the local frame; kind 'cyl': radius r, z in [-h, h];
    kind 'cap': capsule from a to b with radius r; 'sph': sphere of radius r at the local origin."""

    def __init__(self, kind, R=None, p=None, color=(0.5, 0.5, 0.5), tag=0, **kw):
        self.kind, self.tag = kind, tag
        self.R = np.eye(3) if R is None else np.asarray(R, float)
        self.p = np.zeros(3) if p is None else np.asarray(p, float)
        self.color = np.asarray(color, float)
        self.spec = kw.pop('spec', 0.0)
        self.emit = kw.pop('emit', 0.0)
        self.__dict__.update(kw)

    def bound_points(self):
        if self.kind == 'poly':
            v = self.verts
        elif self.kind == 'cyl':
            r, h = self.r, self.h
            v = np.array([[sx * r, sy * r, sz * h] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        elif self.kind == 'cap':
            pts = np.stack([self.a, self.b])
            v = np.concatenate([pts + self.r * np.array([sx, sy, sz])
                                for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        else:
            v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * self.r
        return v @ self.R.T + self.p


def _planes_from_verts_box(lo, hi):
    n = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    d = np.array([hi[0], -lo[0], hi[1], -lo[1], hi[2], -lo[2]], float)
    return n, d


def box(lo, hi, R=None, p=None, **kw):
    n, d = _planes_from_verts_box(lo, hi)
    v = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    return Prim('poly', R, p, n=n, d=d, verts=v, **kw)


def chamfer_box(lo, hi, c, R=None, p=None, **kw):
    """box whose four edges along local y... are cut: rounded outline in the x-z plane"""
    n, d = _planes_from_verts_box(lo, hi)
    xl, xh, zl, zh = lo[0], hi[0], lo[2], hi[2]
    s = np.sqrt(0.5)
    extra_n, extra_d = [], []
    for sx, sz in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        ex = xh if sx > 0 else xl
        ez = zh if sz > 0 else zl
        nn = np.array([sx * s, 0, sz * s])
        extra_n.append(nn)
        extra_d.append(nn @ np.array([ex, 0, ez]) - c * s)
    n = np.r_[n, extra_n]
    d = np.r_[d, extra_d]
    v = []
    for y in (lo[1], hi[1]):
        for x, z in ((xl + c, zl), (xh - c, zl), (xh, zl + c), (xh, zh - c),
                     (xh - c, zh), (xl + c, zh), (xl, zh - c), (xl, zl + c)):
            v.append((x, y, z))
    return Prim('poly', R, p, n=n, d=d, verts=np.array(v, float), **kw)


def hex_prism(w, z0, z1, R=None, p=None, scale=1.0, **kw):
    """vertices at 0, 60, ... degrees, w = width across the flats"""
    a = np.radians(30 + 60 * np.arange(6))
    n = np.r_[np.c_[np.cos(a), np.sin(a), np.zeros(6)], [[0, 0, 1], [0, 0, -1]]]
    d = np.r_[np.full(6, w * scale / 2), z1, -z0]
    r = w * scale / np.sqrt(3)
    b = np.radians(60 * np.arange(6))
    v = np.array([[r * np.cos(t), r * np.sin(t), z] for z in (z0, z1) for t in b])
    return Prim('poly', R, p, n=n, d=d, verts=v, **kw)


def intersect(prim, o, d):
    """o: (3,) origin, d: (N,3) directions, both world. Returns t (inf = miss) and unit normals."""
    ol = (o - prim.p) @ prim.R
    dl = d @ prim.R
    N = len(d)
    t = np.full(N, np.inf)
    nrm = np.zeros((N, 3))
    if prim.kind == 'poly':
        den = dl @ prim.n.T                                  # (N, K)
        num = prim.d - prim.n @ ol                           # (K,)
        with np.errstate(divide='ignore', invalid='ignore'):
            tt = num[None, :] / den
        enter = np.where(den < -1e-12, tt, -np.inf)
        leave = np.where(den > 1e-12, tt, np.inf)
        k = enter.argmax(1)
        te = enter[np.arange(N), k]
        tl = leave.min(1)
        hit = (te <= tl) & (te > 1e-4) & ~np.any((np.abs(den) <= 1e-12) & (num[None, :] < 0), axis=1)
        t[hit] = te[hit]
        nrm[hit] = prim.n[k[hit]]
    elif prim.kind == 'cyl':
        r, h = prim.r, prim.h
        a = dl[:, 0] ** 2 + dl[:, 1] ** 2
        b = ol[0] * dl[:, 0] + ol[1] * dl[:, 1]
        c = ol[0] ** 2 + ol[1] ** 2 - r * r
        disc = b * b - a * c
        ok = (disc > 0) & (a > 1e-12)
        ts = np.where(ok, (-b - np.sqrt(np.where(ok, disc, 0))) / np.where(ok, a, 1), np.inf)
        z = ol[2] + np.where(np.isfinite(ts), ts, 0) * dl[:, 2]
        hit = ok & (np.abs(z) <= h) & (ts > 1e-4)
        t[hit] = ts[hit]
        P = ol + ts[hit, None] * dl[hit]
        nrm[hit] = np.c_[P[:, 0] / r, P[:, 1] / r, np.zeros(hit.sum())]
        for s in (1.0, -1.0):
            with np.errstate(divide='ignore', invalid='ignore'):
                tc = (s * h - ol[2]) / dl[:, 2]
            x = ol[0] + tc * dl[:, 0]
            y = ol[1] + tc * dl[:, 1]
            hc = np.isfinite(tc) & (x * x + y * y <= r * r) & (tc > 1e-4) & (tc < t)
            t[hc] = tc[hc]
            nrm[hc] = (0, 0, s)
    elif prim.kind in ('cap', 'sph'):
        r = prim.r
        if prim.kind == 'cap':
            a0, b0 = np.asarray(prim.a, float), np.asarray(prim.b, float)
            L = np.linalg.norm(b0 - a0)
            ax = (b0 - a0) / max(L, 1e-9)
            rel = ol - a0
            dp = dl - (dl @ ax)[:, None] * ax
            op = rel - (rel @ ax) * ax
            A = (dp * dp).sum(1)
            B = dp @ op
            C = op @ op - r * r
            disc = B * B - A * C
            ok = (disc > 0) & (A > 1e-12)
            ts = np.where(ok, (-B - np.sqrt(np.where(ok, disc, 0))) / np.where(ok, A, 1), np.inf)
            s = (rel @ ax) + np.where(np.isfinite(ts), ts, 0) * (dl @ ax)
            hit = ok & (s >= 0) & (s <= L) & (ts > 1e-4)
            t[hit] = ts[hit]
            P = rel + ts[hit, None] * dl[hit]
            nrm[hit] = (P - (P @ ax)[:, None] * ax) / r
            ends = (a0, b0)
        else:
            ends = (np.zeros(3),)
        for e in ends:
            rel = ol - e
            A = (dl * dl).sum(1)
            B = dl @ rel
            C = rel @ rel - r * r
            disc = B * B - A * C
            ok = disc > 0
            ts = np.where(ok, (-B - np.sqrt(np.where(ok, disc, 0))) / A, np.inf)
            hit = ok & (ts > 1e-4) & (ts < t)
            t[hit] = ts[hit]
            nrm[hit] = (rel + ts[hit, None] * dl[hit]) / r
    return t, nrm @ prim.R.T


def trace(prims, cam, window, ss):
    """window = (x0, y0, x1, y1) in pixels. Returns rays d, depth t, primitive index (-1 = none),
    world normals; all at supersampled resolution."""
    x0, y0, x1, y1 = window
    d = cam.rays(x0, y0, x1, y1, ss)
    H, W = d.shape[:2]
    depth = np.full((H, W), np.inf)
    ids = np.full((H, W), -1, np.int16)
    normal = np.zeros((H, W, 3))
    for i, pr in enumerate(prims):
        uv, z = cam.project(pr.bound_points())
        if np.all(z < 0.01):
            continue
        if np.any(z < 0.05):
            a0, b0, a1, b1 = 0, 0, W, H
        else:
            a0 = max(int(np.floor((uv[:, 0].min() - x0) * ss)), 0)
            b0 = max(int(np.floor((uv[:, 1].min() - y0) * ss)), 0)
            a1 = min(int(np.ceil((uv[:, 0].max() - x0) * ss)) + 1, W)
            b1 = min(int(np.ceil((uv[:, 1].max() - y0) * ss)) + 1, H)
        if a1 <= a0 or b1 <= b0:
            continue
        sub = d[b0:b1, a0:a1].reshape(-1, 3)
        t, n = intersect(pr, cam.pos, sub)
        t = t.reshape(b1 - b0, a1 - a0)
        closer = t < depth[b0:b1, a0:a1]
        depth[b0:b1, a0:a1][closer] = t[closer]
        ids[b0:b1, a0:a1][closer] = i
        normal[b0:b1, a0:a1][closer] = n.reshape(b1 - b0, a1 - a0, 3)[closer]
    return d, depth, ids, normal
