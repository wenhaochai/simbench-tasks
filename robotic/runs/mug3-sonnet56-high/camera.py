"""Calibrated camera of the scene and a small vectorised z-buffer rasteriser (numpy only)."""
import numpy as np
from scipy.spatial.transform import Rotation

W, H = 640, 360
# calibration (fitted on screw heads and finger tips of the dev videos, 0.3 px median reprojection error)
RVEC = np.array([2.401440, -0.870486, 0.172764])
TVEC = np.array([0.328139, -0.557186, 1.200347])
F, CX, CY, K1 = 369.119, 317.966, 181.175, 0.0101
# the video lags the recorded robot motion: frame i shows the robot at t[i] - DELAY
DELAY = 0.20


class Camera:
    def __init__(self, R=None, t=None, f=F, cx=CX, cy=CY, k1=K1, w=W, h=H):
        self.R = Rotation.from_rotvec(RVEC).as_matrix() if R is None else R
        self.t = TVEC if t is None else t
        self.f, self.cx, self.cy, self.k1, self.w, self.h = f, cx, cy, k1, w, h

    @property
    def pos(self):
        return -self.R.T @ self.t

    def to_cam(self, X):
        return X @ self.R.T + self.t

    def project_cam(self, Xc):
        z = np.maximum(Xc[..., 2:3], 1e-6)
        p = Xc[..., :2] / z
        if self.k1:
            r2 = np.minimum((p * p).sum(-1, keepdims=True), 4.0)
            p = p * (1 + self.k1 * r2)
        return self.f * p + np.array([self.cx, self.cy])

    def project(self, X):
        return self.project_cam(self.to_cam(np.asarray(X, float)))

    def rays(self, uv):
        """Unit ray directions in the world frame through image points uv (N,2)."""
        p = (np.asarray(uv, float) - [self.cx, self.cy]) / self.f
        q = p.copy()
        for _ in range(5):
            q = p / (1 + self.k1 * (q * q).sum(-1, keepdims=True))
        d = np.concatenate([q, np.ones((len(q), 1))], 1) @ self.R
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def on_plane(self, uv, z):
        d = self.rays(uv)
        s = (z - self.pos[2]) / d[:, 2]
        return self.pos + s[:, None] * d


def look_at(eye, target, f=520.0, w=W, h=H):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return Camera(R, -R @ eye, f=f, cx=w / 2, cy=h / 2, k1=0.0, w=w, h=h)


def raster(uv, z, w, h):
    """uv: (T,3,2) screen corners, z: (T,3) camera depths. Returns (tri index or -1, depth) images."""
    ids = np.full(w * h, -1, np.int32)
    depth = np.full(w * h, np.inf)
    if len(uv) == 0:
        return ids.reshape(h, w), depth.reshape(h, w)
    lo = np.ceil(uv.min(1) - 0.5).astype(np.int64)
    hi = np.floor(uv.max(1) - 0.5).astype(np.int64)
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, [w - 1, h - 1])
    ok = (hi >= lo).all(1) & (z > 0.02).all(1)
    tri = np.nonzero(ok)[0]
    if len(tri) == 0:
        return ids.reshape(h, w), depth.reshape(h, w)
    a, b, c = uv[tri, 0], uv[tri, 1], uv[tri, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    keep = np.abs(area) > 1e-9
    tri, a, b, c, area = tri[keep], a[keep], b[keep], c[keep], area[keep]
    lo, hi = lo[tri], hi[tri]
    nx = hi[:, 0] - lo[:, 0] + 1
    ny = hi[:, 1] - lo[:, 1] + 1
    cnt = nx * ny
    # one entry per (triangle row) then per pixel of the row
    k = np.repeat(np.arange(len(tri)), cnt)
    off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    px = lo[k, 0] + off % nx[k]
    py = lo[k, 1] + off // nx[k]
    x = px + 0.5
    y = py + 0.5
    inv = 1.0 / area
    w0 = ((b[k, 0] - x) * (c[k, 1] - y) - (b[k, 1] - y) * (c[k, 0] - x)) * inv[k]
    w1 = ((c[k, 0] - x) * (a[k, 1] - y) - (c[k, 1] - y) * (a[k, 0] - x)) * inv[k]
    w2 = 1.0 - w0 - w1
    ins = (w0 >= -1e-7) & (w1 >= -1e-7) & (w2 >= -1e-7)
    k, px, py, w0, w1, w2 = k[ins], px[ins], py[ins], w0[ins], w1[ins], w2[ins]
    zt = z[tri]
    iz = w0 / zt[k, 0] + w1 / zt[k, 1] + w2 / zt[k, 2]
    pix = py * w + px
    order = np.argsort(iz, kind='stable')  # farthest first, so the nearest is written last
    ids[pix[order]] = tri[k[order]]
    depth[pix[order]] = 1.0 / iz[order]
    return ids.reshape(h, w), depth.reshape(h, w)
