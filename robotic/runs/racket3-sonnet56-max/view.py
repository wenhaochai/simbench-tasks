"""Camera model and a small numpy ray caster (spheres, capsules, boxes, discs), so no OpenGL is needed."""
import numpy as np

W, H = 640, 480


class Camera:
    """Pinhole camera with one radial distortion term. X_cam = R X_world + t."""

    def __init__(self, R, t, f, k1):
        self.R, self.t, self.f, self.k1 = np.asarray(R, float), np.asarray(t, float), float(f), float(k1)
        self.C = -self.R.T @ self.t
        v, u = np.mgrid[0:H, 0:W].astype(float)
        x, y = (u - 320) / self.f, (v - 240) / self.f
        xu, yu = x.copy(), y.copy()
        for _ in range(25):
            s = 1 + self.k1 * (xu * xu + yu * yu)
            xu, yu = x / s, y / s
        d = np.stack([xu, yu, np.ones_like(xu)], -1) @ self.R          # world directions
        self.rays = d / np.linalg.norm(d, axis=-1, keepdims=True)

    def project(self, X):
        Xc = np.asarray(X) @ self.R.T + self.t
        x, y = Xc[..., 0] / Xc[..., 2], Xc[..., 1] / Xc[..., 2]
        s = 1 + self.k1 * (x * x + y * y)
        return np.stack([320 + self.f * x * s, 240 + self.f * y * s], -1), Xc[..., 2]

    def bbox(self, pts, rad):
        """Pixel box (x0, x1, y0, y1) that contains the spheres (pts, rad), or None."""
        uv, z = self.project(pts)
        if np.all(z < 0.02):
            return None
        if np.any(z < 0.05):
            return 0, W, 0, H
        r = rad * self.f / z * 1.35 + 3
        x0, x1 = int(max(0, np.min(uv[:, 0] - r))), int(min(W, np.max(uv[:, 0] + r) + 1))
        y0, y1 = int(max(0, np.min(uv[:, 1] - r))), int(min(H, np.max(uv[:, 1] + r) + 1))
        if x1 <= x0 or y1 <= y0:
            return None
        return x0, x1, y0, y1


def _sphere(o, d, c, r):
    oc = o - c
    b = d @ oc
    disc = b * b - (oc @ oc - r * r)
    t = -b - np.sqrt(np.maximum(disc, 0))
    t[(disc < 0) | (t <= 0)] = np.inf
    n = o + d * np.where(np.isfinite(t), t, 0)[:, None] - c
    return t, n / r


def _capsule(o, d, a, b, r):
    ab = b - a
    L = np.linalg.norm(ab)
    if L < 1e-6:
        return _sphere(o, d, a, r)
    ax = ab / L
    oa = o - a
    dp = d - (d @ ax)[:, None] * ax
    op = oa - (oa @ ax) * ax
    A = np.einsum('ij,ij->i', dp, dp)
    B = dp @ op
    C = op @ op - r * r
    disc = B * B - A * C
    t = (-B - np.sqrt(np.maximum(disc, 0))) / np.maximum(A, 1e-12)
    s = oa @ ax + t * (d @ ax)
    t[(disc < 0) | (t <= 0) | (s < 0) | (s > L)] = np.inf
    s = np.clip(np.where(np.isfinite(t), s, 0), 0, L)
    n = o + d * np.where(np.isfinite(t), t, 0)[:, None] - (a + s[:, None] * ax)
    n = n / r
    for c in (a, b):
        t2, n2 = _sphere(o, d, c, r)
        m = t2 < t
        t[m], n[m] = t2[m], n2[m]
    return t, n


def _box(o, d, c, R, half):
    ol = (o - c) @ R
    dl = d @ R
    dl = np.where(np.abs(dl) < 1e-9, 1e-9, dl)
    t1, t2 = (-half - ol) / dl, (half - ol) / dl
    lo, hi = np.minimum(t1, t2), np.maximum(t1, t2)
    tn, tf = lo.max(1), hi.min(1)
    t = np.where((tn <= tf) & (tn > 0), tn, np.inf)
    k = lo.argmax(1)
    nl = np.zeros_like(dl)
    nl[np.arange(len(k)), k] = -np.sign(dl[np.arange(len(k)), k])
    return t, nl @ R.T


class Scene:
    """A list of primitives. Each is (kind, params, colour, alpha)."""

    def __init__(self):
        self.prims = []

    def sphere(self, c, r, col, tag=None):
        self.prims.append(('s', (np.asarray(c, float), float(r)), col, tag))

    def capsule(self, a, b, r, col, tag=None):
        self.prims.append(('c', (np.asarray(a, float), np.asarray(b, float), float(r)), col, tag))

    def box(self, c, R, half, col, tag=None):
        self.prims.append(('b', (np.asarray(c, float), np.asarray(R, float), np.asarray(half, float)), col, tag))


def _bounds(kind, p):
    if kind == 's':
        return p[0][None], p[1]
    if kind == 'c':
        return np.stack([p[0], p[1]]), p[2]
    c, R, h = p
    corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float) * h
    return c + corners @ R.T, 0.0


def cast(cam, scene, depth=None, rgb=None, ids=None, window=None):
    """Z-buffer the primitives of `scene` into depth (and colour / primitive index), restricted to `window`."""
    if depth is None:
        depth = np.full((H, W), np.inf)
    light = np.array([0.15, 0.25, 0.95])
    light /= np.linalg.norm(light)
    for n_prim, (kind, p, col, tag) in enumerate(scene.prims):
        pts, rad = _bounds(kind, p)
        bb = cam.bbox(pts, rad)
        if bb is None:
            continue
        x0, x1, y0, y1 = bb
        if window is not None:
            x0, x1, y0, y1 = max(x0, window[0]), min(x1, window[1]), max(y0, window[2]), min(y1, window[3])
            if x1 <= x0 or y1 <= y0:
                continue
        d = cam.rays[y0:y1, x0:x1].reshape(-1, 3)
        t, nrm = (_sphere if kind == 's' else _capsule if kind == 'c' else _box)(cam.C, d, *p)
        t = t.reshape(y1 - y0, x1 - x0)
        m = t < depth[y0:y1, x0:x1]
        if not m.any():
            continue
        depth[y0:y1, x0:x1][m] = t[m]
        if ids is not None:
            ids[y0:y1, x0:x1][m] = n_prim
        if rgb is not None:
            nrm = nrm.reshape(y1 - y0, x1 - x0, 3)[m]
            lam = 0.55 + 0.45 * np.clip(nrm @ light, 0, 1)
            rgb[y0:y1, x0:x1][m] = np.clip(np.asarray(col, float) * lam[:, None], 0, 255)
    return depth


def ball_mask(cam, centre, radius, occluders):
    """Visible part of the ball: ray-sphere hits that are nearer than every occluder."""
    out = np.zeros((H, W), bool)
    bb = cam.bbox(np.asarray(centre)[None], radius)
    if bb is None:
        return out
    x0, x1, y0, y1 = bb
    d = cam.rays[y0:y1, x0:x1].reshape(-1, 3)
    t, _ = _sphere(cam.C, d, np.asarray(centre, float), radius)
    t = t.reshape(y1 - y0, x1 - x0)
    hit = np.isfinite(t)
    if not hit.any():
        return out
    depth = np.full((H, W), np.inf)
    cast(cam, occluders, depth=depth, window=bb)
    out[y0:y1, x0:x1] = hit & (t < depth[y0:y1, x0:x1])
    return out
