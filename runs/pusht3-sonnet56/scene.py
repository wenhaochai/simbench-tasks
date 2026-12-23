"""Calibrated camera, block geometry, silhouettes and start-pose fit. Frame: robot x, y; z = 0 at the stick tip."""
import numpy as np, cv2
from scipy.optimize import minimize

# block seen by the camera: bar length, bar width, stem length, stem width, height, table height (m)
G = (0.16183, 0.04317, 0.11816, 0.04277, 0.03089, -0.022)


class Camera:
    def __init__(self, R, t, f, c=(160.0, 120.0)):
        self.R, self.t, self.f, self.c = np.asarray(R), np.asarray(t), f, np.asarray(c)
        self.pos = -self.R.T @ self.t

    @staticmethod
    def recorded():
        """fitted to the stick tip seen in the three dev videos (median error 0.9 px)"""
        R = cv2.Rodrigues(np.array([1.8080066, 1.8387692, -0.6557079]))[0]
        return Camera(R, [0.0862964, -0.3820631, 1.2486401], 296.6327)

    @staticmethod
    def look_at(pos, target, f):
        pos, fw = np.asarray(pos, float), np.asarray(target, float) - pos
        fw /= np.linalg.norm(fw)
        r = np.cross(fw, [0, 0, 1.0]); r /= np.linalg.norm(r)
        R = np.stack([r, np.cross(fw, r), fw])
        return Camera(R, -R @ pos, f)

    def view(self, X):
        return X @ self.R.T + self.t

    def project(self, X):
        Y = self.view(X)
        return self.f * Y[:, :2] / Y[:, 2:] + self.c

    def on_plane(self, uv, z):
        d = np.c_[(uv - self.c) / self.f, np.ones(len(uv))] @ self.R
        return self.pos[:2] + ((z - self.pos[2]) / d[:, 2])[:, None] * d[:, :2]


def outline():
    """the T as one 8-corner polygon, origin at the centre of the bar, stem towards -v"""
    L, W, S, Ws = G[:4]
    return np.array([[-L/2, W/2], [-L/2, -W/2], [-Ws/2, -W/2], [-Ws/2, -W/2-S],
                     [Ws/2, -W/2-S], [Ws/2, -W/2], [L/2, -W/2], [L/2, W/2]])


def place(q, pose):
    x, y, a = pose
    c, s = np.cos(a), np.sin(a)
    return q @ np.array([[c, s], [-s, c]]) + [x, y]


def coverage(cam, pose, S=4):
    """fraction of each pixel covered by the block (union of the hulls of its two boxes)"""
    h, z0 = G[4], G[5]
    q = outline()
    bar = q[[0, 1, 6, 7]]
    stem = np.array([q[2], q[3], q[4], q[5]])
    img = np.zeros((240 * S, 320 * S), np.uint8)
    for b in (bar, stem):
        w = place(b, pose)
        X = np.r_[np.c_[w, np.full(4, z0)], np.c_[w, np.full(4, z0 + h)]]
        uv = cam.project(X) * S + (S - 1) / 2
        cv2.fillConvexPoly(img, cv2.convexHull((uv * 16).astype(np.int32)), 255, 8, 4)
    return cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA) / 255.0


def silhouette(cam, pose):
    return coverage(cam, pose) > 0.5


def fit_start(cam, mask):
    """pose whose silhouette matches the first-frame mask: 36 headings, then Nelder-Mead on the best three"""
    if not mask.any():
        return np.array([0.5, 0.0, 0.0])
    m = mask.astype(float)
    loss = lambda p: np.abs(coverage(cam, p) - m).sum() / m.sum()
    y, x = np.nonzero(mask)
    c = cam.on_plane(np.array([[x.mean(), y.mean()]]), G[5] + G[4] / 2)[0]
    L, W, S, Ws = G[:4]
    off = np.array([0.0, -(Ws * S) * (W + S) / 2 / (L * W + Ws * S)])   # area centroid in the block frame
    starts = [np.r_[c - place(off[None], (0, 0, a))[0], a] for a in np.linspace(0, 2 * np.pi, 37)[:-1]]
    starts.sort(key=loss)
    best = None
    for p0 in starts[:3]:
        for step in ((0.02, 0.02, 0.2), (0.004, 0.004, 0.04)):
            step = np.array(step)
            r = minimize(lambda d: loss(p0 + d * step), np.zeros(3), method='Nelder-Mead',
                         options={'initial_simplex': np.vstack([np.zeros(3), np.eye(3)]),
                                  'maxiter': 200, 'xatol': 0.01, 'fatol': 1e-5})
            p0 = p0 + r.x * step
        if best is None or r.fun < best[1]:
            best = (p0, r.fun)
    return best[0]
