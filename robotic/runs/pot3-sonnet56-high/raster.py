"""Small z-buffer rasteriser (numpy only) for the fitted pinhole camera or any other one."""
import numpy as np
import params as P


class Camera:
    def __init__(self, R=P.CAM_R, pos=P.CAM_POS, f=P.CAM_F, c=P.CAM_C, size=224, ss=1):
        self.R = np.asarray(R, float)
        self.pos = np.asarray(pos, float)
        self.f = f * ss
        self.c = np.asarray(c, float) * ss
        self.w = self.h = size * ss
        self.ss = ss

    @staticmethod
    def look_at(pos, target, f, size=224, ss=1):
        pos, target = np.array(pos, float), np.array(target, float)
        fwd = target - pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        return Camera(np.stack([right, down, fwd]), pos, f, (size/2, size/2), size, ss)

    def project(self, pts):
        X = (np.asarray(pts) - self.pos) @ self.R.T
        z = np.maximum(X[..., 2], 1e-3)
        return X[..., :2] / z[..., None] * self.f + self.c, X[..., 2]


def clip_near(tri, cam, near=0.2):
    """Clip a world triangle against the near plane; returns a list of triangles."""
    d = (tri - cam.pos) @ cam.R[2] - near
    if (d > 0).all():
        return [tri]
    if (d <= 0).all():
        return []
    poly = []
    for i in range(3):
        a, b, da, db = tri[i], tri[(i+1) % 3], d[i], d[(i+1) % 3]
        if da > 0:
            poly.append(a)
        if (da > 0) != (db > 0):
            poly.append(a + (b - a) * da / (da - db))
    return [np.array([poly[0], poly[i], poly[i+1]]) for i in range(1, len(poly)-1)]


def raster(cam, tris, depth, ids=None, index=None):
    """Draw world triangles (n,3,3) into `depth` (stores 1/z, larger = nearer).
    If `ids` is given, the triangle's entry of `index` is written where it wins."""
    if len(tris) == 0:
        return
    tris = np.asarray(tris, float)
    z = (tris - cam.pos) @ cam.R[2]
    if z.min() <= 0.2:
        out, idx = [], []
        for i, t in enumerate(tris):
            for c in clip_near(t, cam):
                out.append(c)
                idx.append(0 if index is None else index[i])
        if not out:
            return
        tris = np.array(out)
        index = np.array(idx) if index is not None else None
    uv, z = cam.project(tris)
    iz = 1.0 / z
    lo = np.floor(uv.min(1) - 0.5).astype(int)
    hi = np.ceil(uv.max(1) - 0.5).astype(int) + 1
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, [cam.w, cam.h])
    e1 = uv[:, 1] - uv[:, 0]
    e2 = uv[:, 2] - uv[:, 0]
    area = e1[:, 0]*e2[:, 1] - e1[:, 1]*e2[:, 0]
    keep = (hi > lo).all(1) & (np.abs(area) > 1e-9)
    if not keep.any():
        return
    xs_all = np.arange(cam.w) + 0.5
    ys_all = np.arange(cam.h) + 0.5
    for i in np.nonzero(keep)[0]:
        x0, y0 = lo[i]
        x1, y1 = hi[i]
        a = uv[i, 0]
        px = xs_all[x0:x1] - a[0]
        py = (ys_all[y0:y1] - a[1])[:, None]
        inv = 1.0 / area[i]
        l1 = (px*e2[i, 1] - py*e2[i, 0]) * inv
        l2 = (py*e1[i, 0] - px*e1[i, 1]) * inv
        inside = (l1 >= -1e-6) & (l2 >= -1e-6) & (l1 + l2 <= 1 + 1e-6)
        if not inside.any():
            continue
        d = iz[i, 0] + l1*(iz[i, 1]-iz[i, 0]) + l2*(iz[i, 2]-iz[i, 0])
        win = depth[y0:y1, x0:x1]
        m = inside & (d > win)
        win[m] = d[m]
        if ids is not None:
            ids[y0:y1, x0:x1][m] = 0 if index is None else index[i]
