"""Small z-buffer rasteriser in numpy (no OpenGL needed)."""
import numpy as np


class Canvas:
    def __init__(self, cam, ss=2, window=None):
        """cam: dict f,R,t,cx,cy,size. window (x0,y0,x1,y1) in image pixels restricts drawing."""
        self.cam, self.ss = cam, ss
        H, W = cam['size']
        self.H, self.W = H * ss, W * ss
        self.iz = np.zeros(self.H * self.W, np.float32)        # inverse depth, larger is nearer
        self.ids = np.zeros(self.H * self.W, np.int16)         # object id, 0 = nothing
        self.col = np.zeros((self.H * self.W, 3), np.uint8)
        x0, y0, x1, y1 = window if window is not None else (0, 0, W, H)
        self.win = (max(x0, 0) * ss, max(y0, 0) * ss, min(x1, W) * ss, min(y1, H) * ss)

    def copy(self):
        c = Canvas.__new__(Canvas)
        c.__dict__.update(self.__dict__)
        c.iz, c.ids, c.col = self.iz.copy(), self.ids.copy(), self.col.copy()
        return c

    def draw(self, mesh, oid, R=None, t=None, light=(0.25, -0.35, 0.9), ambient=0.62):
        V, F, C = mesh
        if R is not None:
            V = V @ R.T + t
        cam = self.cam
        Xc = V @ cam['R'].T + cam['t']
        tri = Xc[F]
        keep = (tri[:, :, 2] > 0.03).all(1)
        if not keep.any():
            return
        tri, F, C = tri[keep], F[keep], C[keep]
        s = self.ss
        iz = 1.0 / tri[:, :, 2]
        u = (cam['f'] * tri[:, :, 0] * iz + cam['cx'] + 0.5) * s - 0.5
        v = (cam['f'] * tri[:, :, 1] * iz + cam['cy'] + 0.5) * s - 0.5
        wx0, wy0, wx1, wy1 = self.win
        x0 = np.clip(np.ceil(u.min(1)), wx0, wx1).astype(np.int64)
        x1 = np.clip(np.floor(u.max(1)) + 1, wx0, wx1).astype(np.int64)
        y0 = np.clip(np.ceil(v.min(1)), wy0, wy1).astype(np.int64)
        y1 = np.clip(np.floor(v.max(1)) + 1, wy0, wy1).astype(np.int64)
        area = (u[:, 1] - u[:, 0]) * (v[:, 2] - v[:, 0]) - (u[:, 2] - u[:, 0]) * (v[:, 1] - v[:, 0])
        sel = np.nonzero((x1 > x0) & (y1 > y0) & (np.abs(area) > 1e-9))[0]
        if not len(sel):
            return
        u, v, iz, area, F, C = u[sel], v[sel], iz[sel], area[sel], F[sel], C[sel]
        # flat shading
        P = V[F]
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        eye = -cam['R'].T @ cam['t']
        n *= np.sign(np.sum(n * (eye - P[:, 0]), axis=1, keepdims=True) + 1e-12)
        l = np.array(light, float)
        l /= np.linalg.norm(l)
        shade = ambient + (1.08 - ambient) * np.clip(n @ l, 0, 1)
        col = np.clip(C * shade[:, None], 0, 255).astype(np.uint8)
        x0, x1, y0, y1 = x0[sel], x1[sel], y0[sel], y1[sel]
        # barycentric weights as planes l = A x + B y + C
        A1, B1 = (v[:, 2] - v[:, 0]) / area, -(u[:, 2] - u[:, 0]) / area
        A2, B2 = -(v[:, 1] - v[:, 0]) / area, (u[:, 1] - u[:, 0]) / area
        C1 = -(u[:, 0] * A1 + v[:, 0] * B1)
        C2 = -(u[:, 0] * A2 + v[:, 0] * B2)
        # one entry per (triangle, row): the span of pixels inside the three edges
        bh = y1 - y0
        k = np.repeat(np.arange(len(sel)), bh)
        y = y0[k] + np.arange(int(bh.sum())) - np.repeat(np.cumsum(bh) - bh, bh)
        lo, hi = x0[k].astype(float), (x1[k] - 1).astype(float)
        for A, B, C in ((A1, B1, C1), (A2, B2, C2), (-A1 - A2, -B1 - B2, 1 - C1 - C2)):
            a, rest = A[k], -1e-7 - B[k] * y - C[k]
            with np.errstate(divide='ignore', invalid='ignore'):
                bound = rest / a
            lo = np.where(a > 1e-12, np.maximum(lo, bound), lo)
            hi = np.where(a < -1e-12, np.minimum(hi, bound), hi)
            hi = np.where((np.abs(a) <= 1e-12) & (rest > 0), -1e18, hi)
        lo = np.ceil(lo)
        n = np.maximum(np.floor(np.maximum(hi, lo - 1)) - lo + 1, 0).astype(np.int64)
        total = int(n.sum())
        if not total:
            return
        row = np.repeat(np.arange(len(k)), n)
        px = lo.astype(np.int64)[row] + np.arange(total) - np.repeat(np.cumsum(n) - n, n)
        k, py = k[row], y[row]
        l1 = A1[k] * px + B1[k] * py + C1[k]
        l2 = A2[k] * px + B2[k] * py + C2[k]
        z = (iz[k, 0] + l1 * (iz[k, 1] - iz[k, 0]) + l2 * (iz[k, 2] - iz[k, 0])).astype(np.float32)
        pix = py * self.W + px
        np.maximum.at(self.iz, pix, z)
        win = z >= self.iz[pix]
        pix, k = pix[win], k[win]
        self.ids[pix] = oid
        self.col[pix] = col[k]

    # ---- read out at image resolution ----
    def coverage(self, oid):
        s = self.ss
        m = (self.ids == oid).reshape(self.H // s, s, self.W // s, s)
        return m.sum((1, 3)) / float(s * s)

    def mask(self, oid):
        return self.coverage(oid) >= 0.5
