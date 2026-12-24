"""Ray caster for convex solids (no OpenGL)."""
import numpy as np
from scipy.spatial.transform import Rotation as R
import model as M


class Camera:
    def __init__(self, Rm=None, t=None, f=M.FOCAL, w=M.W, h=M.H):
        self.R = R.from_rotvec(M.CAM_RV).as_matrix() if Rm is None else Rm
        self.t = M.CAM_T if t is None else t
        self.f, self.w, self.h = f, w, h
        self.C = -self.R.T @ self.t
        x, y = np.meshgrid((np.arange(w) + .5 - w / 2) / f, (np.arange(h) + .5 - h / 2) / f)
        self.rays = np.stack([x, y, np.ones_like(x)], -1) @ self.R      # world directions, unit depth

    def project(self, X):
        Y = X @ self.R.T + self.t
        return self.f * Y[:, :2] / np.maximum(Y[:, 2:], 1e-3) + [self.w / 2, self.h / 2]

    def cast(self, s):
        """(slice, hit mask, depth, plane index) of one solid, or None."""
        uv = self.project(s.v)
        x0, y0 = np.floor(uv.min(0)).astype(int) - 1
        x1, y1 = np.ceil(uv.max(0)).astype(int) + 2
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, self.w), min(y1, self.h)
        if x0 >= x1 or y0 >= y1:
            return None
        sl = (slice(y0, y1), slice(x0, x1))
        D = self.rays[sl]
        den = D @ s.n.T
        num = s.d - s.n @ self.C
        with np.errstate(divide='ignore', invalid='ignore'):
            tt = num / den
        tin = np.where(den < 0, tt, -np.inf)
        tout = np.where(den > 0, tt, np.inf).min(-1)
        k = tin.argmax(-1)
        tin = tin.max(-1)
        hit = (tin < tout) & (tin > 0)
        return sl, hit, tin, k

    def depth(self, solids):
        z = np.full((self.h, self.w), np.inf)
        for s in solids:
            c = self.cast(s)
            if c:
                sl, hit, t, _ = c
                z[sl] = np.where(hit & (t < z[sl]), t, z[sl])
        return z

    def draw(self, img, z, solids, light=np.array([-.45, -.25, .86])):
        for s in solids:
            c = self.cast(s)
            if not c:
                continue
            sl, hit, t, k = c
            m = hit & (t < z[sl])
            shade = (.55 + .55 * np.clip(s.n @ light, 0, 1))[k[m]]
            img[sl][m] = np.clip(np.outer(shade, s.color), 0, 255)
            z[sl][m] = t[m]
