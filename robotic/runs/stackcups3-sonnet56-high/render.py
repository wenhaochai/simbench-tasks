"""Small numpy z-buffer rasterizer (no OpenGL): convex parts -> triangles -> pixels."""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


class Camera:
    """pinhole camera with one radial distortion term; pixel centres at integer coordinates"""

    def __init__(self, R, t, f, cx, cy, k1=0.0, w=640, h=480):
        self.R, self.t = np.asarray(R, float), np.asarray(t, float)
        self.f, self.cx, self.cy, self.k1, self.w, self.h = f, cx, cy, k1, w, h

    @classmethod
    def from_params(cls, p, w=640, h=480):
        return cls(Rotation.from_rotvec(p[:3]).as_matrix(), p[3:6], p[6], p[7], p[8], p[9], w, h)

    @classmethod
    def look_at(cls, pos, target, f, w=640, h=480):
        pos, target = np.asarray(pos, float), np.asarray(target, float)
        z = target - pos
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z])
        return cls(R, -R @ pos, f, w / 2 - 0.5, h / 2 - 0.5, 0.0, w, h)

    def scaled(self, s):
        return Camera(self.R, self.t, self.f * s, (self.cx + 0.5) * s - 0.5, (self.cy + 0.5) * s - 0.5,
                      self.k1, int(self.w * s), int(self.h * s))

    @property
    def pos(self):
        return -self.R.T @ self.t

    def project(self, P):
        X = P @ self.R.T + self.t
        z = np.maximum(X[..., 2], 1e-3)
        x = X[..., :2] / z[..., None]
        r2 = np.minimum((x * x).sum(-1), 1.5)
        return x * (1 + self.k1 * r2)[..., None] * self.f + [self.cx, self.cy], X[..., 2]


def pixel_rays(cam, u, v):
    """world directions (not normalised: camera depth 1) through pixel coordinates"""
    xd = np.stack([(u - cam.cx) / cam.f, (v - cam.cy) / cam.f], -1)
    x = xd.copy()
    for _ in range(4):
        x = xd / (1 + cam.k1 * np.minimum((x * x).sum(-1, keepdims=True), 1.5))
    d = np.concatenate([x, np.ones(x.shape[:-1] + (1,))], -1)
    return d @ cam.R


def hull_faces(v):
    """outward oriented triangles of the convex hull of v"""
    hull = ConvexHull(v)
    tri = hull.simplices.copy()
    n = hull.equations[:, :3]
    e1, e2 = v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]
    flip = (np.cross(e1, e2) * n).sum(1) < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return tri


class Scene:
    """collects world triangles with colour and label"""

    def __init__(self):
        self.tri, self.col, self.lab, self.nrm = [], [], [], []

    def add(self, verts, faces, colour, label):
        t = verts[faces]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        self.tri.append(t)
        self.nrm.append(n)
        self.col.append(np.broadcast_to(np.asarray(colour, np.float32), (len(t), 3)))
        self.lab.append(np.full(len(t), label, np.int16))

    def arrays(self):
        return (np.concatenate(self.tri), np.concatenate(self.nrm),
                np.concatenate(self.col), np.concatenate(self.lab))


def rasterize(cam, tri, nrm, inv=None, idx=None):
    """draws front facing triangles; returns (inverse depth, triangle index or -1), flat arrays"""
    W, H = cam.w, cam.h
    if inv is None:
        inv = np.zeros(W * H, np.float32)
        idx = np.full(W * H, -1, np.int32)
    keep = ((tri[:, 0] - cam.pos) * nrm).sum(1) < 0
    ids = np.nonzero(keep)[0]
    uv, z = cam.project(tri[ids])
    ok = (z > 0.02).all(1)
    uv, z, ids = uv[ok], z[ok], ids[ok]
    lo = np.maximum(np.ceil(uv.min(1)), 0).astype(np.int64)
    hi = np.minimum(np.floor(uv.max(1)), [W - 1, H - 1]).astype(np.int64)
    size = np.maximum(hi - lo + 1, 0)
    n = size[:, 0] * size[:, 1]
    d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    area = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    sel = (n > 0) & (np.abs(area) > 1e-9)
    uv, z, ids, lo, size, n, d1, d2, area = [a[sel] for a in (uv, z, ids, lo, size, n, d1, d2, area)]
    if not len(n):
        return inv, idx
    k = np.repeat(np.arange(len(n)), n)
    off = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    px = lo[k, 0] + off % size[k, 0]
    py = lo[k, 1] + off // size[k, 0]
    qx, qy = px - uv[k, 0, 0], py - uv[k, 0, 1]
    b1 = (qx * d2[k, 1] - qy * d2[k, 0]) / area[k]
    b2 = (qy * d1[k, 0] - qx * d1[k, 1]) / area[k]
    inside = (b1 >= -1e-6) & (b2 >= -1e-6) & (b1 + b2 <= 1 + 1e-6)
    k, b1, b2 = k[inside], b1[inside], b2[inside]
    pix = py[inside] * W + px[inside]
    iz = 1.0 / z
    d = (iz[k, 0] + b1 * (iz[k, 1] - iz[k, 0]) + b2 * (iz[k, 2] - iz[k, 0])).astype(np.float32)
    front = d > inv[pix]
    pix, d, k = pix[front], d[front], k[front]
    order = np.argsort(d, kind='stable')          # nearest written last
    pix, d, k = pix[order], d[order], k[order]
    inv[pix] = d
    idx[pix] = ids[k]
    return inv, idx


def shade(nrm, col, view_pos, centres, light=(0.35, 0.1, 1.0), ambient=0.62, diffuse=0.45):
    l = np.asarray(light, float)
    l /= np.linalg.norm(l)
    s = ambient + diffuse * np.clip(nrm @ l, 0, 1)
    return np.clip(col * s[:, None], 0, 255)
