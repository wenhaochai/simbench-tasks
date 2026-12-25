"""Camera model, block geometry and silhouettes."""
import cv2
import numpy as np
from scipy.optimize import least_squares


class Camera:
    def __init__(self, f, cx, cy, rvec, tvec):
        self.f, self.cx, self.cy = f, cx, cy
        self.R, self.t = cv2.Rodrigues(np.asarray(rvec, float))[0], np.asarray(tvec, float)
        self.C = -self.R.T @ self.t

    def project(self, P):
        Q = np.asarray(P, float) @ self.R.T + self.t
        return np.stack([self.f * Q[..., 0] / Q[..., 2] + self.cx, self.f * Q[..., 1] / Q[..., 2] + self.cy], -1)

    def on_plane(self, u, v, z=0.):
        d = self.R.T @ np.array([(u - self.cx) / self.f, (v - self.cy) / self.f, 1.])
        return (self.C + d * (z - self.C[2]) / d[2])[:2]


def block_boxes(geo, pose):
    """The T as two boxes, (2, 8, 3) corners: first the 4 lower ones, then the 4 upper ones."""
    L, W, S, Ws, H = geo
    a = np.array([[-L / 2, 0], [L / 2, 0], [L / 2, W], [-L / 2, W]])
    b = np.array([[-Ws / 2, -S], [Ws / 2, -S], [Ws / 2, W * .5], [-Ws / 2, W * .5]])
    c, s = np.cos(pose[2]), np.sin(pose[2])
    out = []
    for q in (a, b):
        p = np.c_[c * q[:, 0] - s * q[:, 1] + pose[0], s * q[:, 0] + c * q[:, 1] + pose[1]]
        out.append(np.vstack([np.c_[p, np.zeros(4)], np.c_[p, np.full(4, H)]]))
    return np.stack(out)


def hulls(cam, geo, pose):
    return [cv2.convexHull(cam.project(b).astype(np.float32))[:, 0].astype(float) for b in block_boxes(geo, pose)]


def signed_distance(hull, q):
    a, e = hull, np.roll(hull, -1, 0) - hull
    w = q[:, None] - a[None]
    t = np.clip((w * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-12), 0, 1)
    d = np.sqrt(((w - t[..., None] * e) ** 2).sum(-1)).min(1)
    cr = e[None, :, 0] * w[..., 1] - e[None, :, 1] * w[..., 0]
    return np.where((cr >= 0).all(1) | (cr <= 0).all(1), -d, d)


def outline_distance(cam, geo, pose, q):
    return np.minimum(*[signed_distance(h, q) for h in hulls(cam, geo, pose)])


def silhouette(cam, geo, pose, shape):
    """Pixels whose centre lies in the projected block."""
    m = np.zeros(shape, bool)
    for h in hulls(cam, geo, pose):
        x0, y0 = np.floor(h.min(0)).astype(int)
        x1, y1 = np.ceil(h.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, shape[1] - 1), min(y1, shape[0] - 1)
        if x1 < x0 or y1 < y0:
            continue
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        q = np.c_[xx.ravel(), yy.ravel()].astype(float)
        m[y0:y1 + 1, x0:x1 + 1] |= (signed_distance(h, q) <= 0).reshape(xx.shape)
    return m


def fit_pose(cam, geo, mask):
    """Start pose of the block: match its projected outline to the outline of the first mask."""
    m = mask.astype(bool)
    H, W = m.shape
    a, b = np.argwhere(m[:, 1:] != m[:, :-1]), np.argwhere(m[1:] != m[:-1])
    q = np.vstack([np.c_[a[:, 1] + .5, a[:, 0]], np.c_[b[:, 1], b[:, 0] + .5]]).astype(float)
    ys, xs = np.nonzero(m)
    w = cam.on_plane(xs.mean(), ys.mean(), geo[4] / 2)
    f = lambda p: outline_distance(cam, geo, p, q)
    starts = []
    for th in np.arange(0, 2 * np.pi, np.pi / 24):
        for r in (.011, .02):
            p = np.array([w[0] - np.sin(th) * r, w[1] + np.cos(th) * r, th])
            starts.append((np.abs(f(p)).mean(), tuple(p)))
    starts.sort()
    best = None
    for _, p in starts[:8]:
        r = least_squares(f, p, loss='soft_l1', f_scale=.5, x_scale=[.01, .01, .1], max_nfev=60)
        # the outline must also be covered from the other side (area)
        cost = r.cost + .02 * (silhouette(cam, geo, r.x, m.shape) ^ m).sum()
        if best is None or cost < best[0]:
            best = (cost, r.x)
    return best[1]
