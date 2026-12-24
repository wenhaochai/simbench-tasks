"""Pinhole camera with one radial term, and a small numpy z-buffer rasteriser (no OpenGL needed)."""
import numpy as np


class Camera:
    def __init__(self, R, t, fx, fy, cx, cy, k1, width=224, height=224, scale=1):
        self.R, self.t = np.asarray(R, float), np.asarray(t, float)
        self.fx, self.fy, self.cx, self.cy, self.k1 = fx, fy, cx, cy, k1
        self.width, self.height, self.scale = width, height, scale

    def scaled(self, s):
        return Camera(self.R, self.t, self.fx, self.fy, self.cx, self.cy, self.k1, self.width, self.height, s)

    @property
    def shape(self):
        return (self.height * self.scale, self.width * self.scale)

    @property
    def centre(self):
        return -self.R.T @ self.t

    def project(self, P):
        """world points (N,3) -> pixel coords (N,2) at this camera's scale (pixel centres are integers), depth (N,)"""
        q = P @ self.R.T + self.t
        z = q[:, 2]
        zz = np.where(z > 1e-6, z, 1e-6)
        x, y = q[:, 0] / zz, q[:, 1] / zz
        r2 = np.minimum(x * x + y * y, 0.9)   # keeps the distortion monotonic far outside the image
        d = 1 + self.k1 * r2
        u = self.fx * x * d + self.cx
        v = self.fy * y * d + self.cy
        s = self.scale
        return np.stack([(u + 0.5) * s - 0.5, (v + 0.5) * s - 0.5], 1), z

    def rays(self):
        """unit-depth ray directions (world) of every pixel, shape (H,W,3)"""
        H, W = self.shape
        s = self.scale
        u = (np.arange(W) + 0.5) / s - 0.5
        v = (np.arange(H) + 0.5) / s - 0.5
        x = (u[None, :] - self.cx) / self.fx + 0 * v[:, None]
        y = (v[:, None] - self.cy) / self.fy + 0 * u[None, :]
        xu, yu = x.copy(), y.copy()
        for _ in range(6):
            d = 1 + self.k1 * np.minimum(xu * xu + yu * yu, 0.9)
            xu, yu = x / d, y / d
        return np.stack([xu, yu, np.ones_like(xu)], -1) @ self.R


class Buffer:
    """inverse depth, face index and world position per pixel"""

    def __init__(self, shape):
        self.invz = np.zeros(shape, np.float64)
        self.face = np.full(shape, -1, np.int64)

    def copy(self):
        b = Buffer.__new__(Buffer)
        b.invz, b.face = self.invz.copy(), self.face.copy()
        return b


def rasterise(cam, verts, faces, buf=None, face_offset=0, near=0.3):
    """draw triangles into buf; face indices are stored as face_offset + index"""
    H, W = cam.shape
    if buf is None:
        buf = Buffer((H, W))
    if len(faces) == 0:
        return buf
    uv, z = cam.project(verts)
    tri = uv[faces]                      # (M,3,2)
    tz = z[faces]
    ids = np.arange(len(faces))
    x0 = np.maximum(np.ceil(tri[:, :, 0].min(1)), 0).astype(np.int64)
    x1 = np.minimum(np.floor(tri[:, :, 0].max(1)), W - 1).astype(np.int64)
    y0 = np.maximum(np.ceil(tri[:, :, 1].min(1)), 0).astype(np.int64)
    y1 = np.minimum(np.floor(tri[:, :, 1].max(1)), H - 1).astype(np.int64)
    area = (tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1]) - \
           (tri[:, 1, 1] - tri[:, 0, 1]) * (tri[:, 2, 0] - tri[:, 0, 0])
    ok = (x1 >= x0) & (y1 >= y0) & (tz.min(1) > near) & (np.abs(area) > 1e-9)
    tri, tz, ids, x0, x1, y0, y1, area = [a[ok] for a in (tri, tz, ids, x0, x1, y0, y1, area)]
    if len(ids) == 0:
        return buf
    w = x1 - x0 + 1
    n = w * (y1 - y0 + 1)
    invz_flat, face_flat = buf.invz.reshape(-1), buf.face.reshape(-1)
    cum = np.cumsum(n)
    start = 0
    while start < len(ids):
        base = cum[start - 1] if start else 0
        end = max(np.searchsorted(cum, base + 1_500_000, 'right'), start + 1)
        sl = slice(start, end)
        nn = n[sl]
        total = int(nn.sum())
        k = np.repeat(np.arange(start, end), nn)
        local = np.arange(total) - np.repeat(np.cumsum(nn) - nn, nn)
        px = x0[k] + local % w[k]
        py = y0[k] + local // w[k]
        t = tri[k]
        a = area[k]
        b1 = ((px - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (py - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0])) / a
        b2 = ((t[:, 1, 0] - t[:, 0, 0]) * (py - t[:, 0, 1]) - (t[:, 1, 1] - t[:, 0, 1]) * (px - t[:, 0, 0])) / a
        b0 = 1 - b1 - b2
        inside = (b0 >= -1e-9) & (b1 >= -1e-9) & (b2 >= -1e-9)
        k, px, py, b0, b1, b2 = [q[inside] for q in (k, px, py, b0, b1, b2)]
        iz = b0 / tz[k, 0] + b1 / tz[k, 1] + b2 / tz[k, 2]
        idx = py * W + px
        np.maximum.at(invz_flat, idx, iz)
        win = iz >= invz_flat[idx]
        face_flat[idx[win]] = ids[k[win]] + face_offset
        start = end
    return buf
