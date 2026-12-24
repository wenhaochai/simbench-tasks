"""Pinhole camera with small lens distortion, block silhouette, start pose from the first mask."""
import numpy as np, cv2

def rot(r): return cv2.Rodrigues(np.asarray(r, float).reshape(3, 1))[0]

class Camera:
    """v = f,cx,cy,k1, rotation vector(3), translation(3), k2,p1,p2,aspect ; world z up, table at z=0, metres"""
    def __init__(self, v):
        self.f, self.cx, self.cy, self.k1 = v[:4]; self.R = rot(v[4:7]); self.t = np.array(v[7:10]); self.k2, self.p1, self.p2, self.asp = v[10:14]
        self.C = -self.R.T @ self.t
    def to_cam(self, P): return np.asarray(P, float) @ self.R.T + self.t
    def pix(self, q):
        z = np.maximum(q[..., 2], 1e-6); x = q[..., 0] / z; y = q[..., 1] / z; r2 = np.minimum(x * x + y * y, 1.2); s = 1 + self.k1 * r2 + self.k2 * r2 * r2
        return np.stack([self.f * (x * s + 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x * x)) + self.cx,
                         self.f * self.asp * (y * s + self.p1 * (r2 + 2 * y * y) + 2 * self.p2 * x * y) + self.cy], -1)
    def project(self, P): return self.pix(self.to_cam(P))
    def unproject(self, uv, z=0.):
        """points of the plane z=const seen at pixels uv"""
        uv = np.asarray(uv, float); x = (uv[:, 0] - self.cx) / self.f; y = (uv[:, 1] - self.cy) / self.f / self.asp; d = np.c_[x, y]
        for _ in range(6): d = d - (self.pix(np.c_[d, np.ones(len(d))]) - uv) / [self.f, self.f * self.asp]
        r = np.c_[d, np.ones(len(d))] @ self.R; a = (z - self.C[2]) / r[:, 2]
        return self.C[:2] + a[:, None] * r[:, :2]

def tboxes(dims):
    L, W, S, V, H = dims
    b = np.array([[-L / 2, -W / 2], [L / 2, -W / 2], [L / 2, W / 2], [-L / 2, W / 2]]); s = np.array([[-V / 2, -W / 2 - S], [V / 2, -W / 2 - S], [V / 2, 0], [-V / 2, 0]])
    return [np.vstack([np.c_[q, np.zeros(4)], np.c_[q, np.full(4, H)]]) for q in (b, s)]

def outlines(pose, dims, cam):
    c, s = np.cos(pose[2]), np.sin(pose[2]); out = []
    for B in tboxes(dims):
        P = np.c_[c * B[:, 0] - s * B[:, 1] + pose[0], s * B[:, 0] + c * B[:, 1] + pose[1], B[:, 2]]
        out.append(cv2.convexHull(cam.project(P).astype(np.float32))[:, 0].astype(float))
    return out

def signed(pts, poly):
    """signed distance to a convex polygon, negative inside"""
    e = np.roll(poly, -1, 0) - poly; sg = 1 if np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]) > 0 else -1
    d = pts[:, None] - poly[None]; t = np.clip((d * e).sum(2) / ((e ** 2).sum(1) + 1e-12), 0, 1); q = d - t[..., None] * e
    dist = np.sqrt((q ** 2).sum(2)).min(1); inside = (sg * (e[:, 0] * d[..., 1] - e[:, 1] * d[..., 0]) >= 0).all(1)
    return np.where(inside, -dist, dist)

def sil(pts, pose, dims, cam): a, b = outlines(pose, dims, cam); return np.minimum(signed(pts, a), signed(pts, b))

def silhouette(pose, dims, cam, shape=(240, 320)):
    im = np.zeros(shape, bool)
    if cam.to_cam(np.array([[pose[0], pose[1], 0.]]))[0, 2] < .2: return im      # beside or behind the camera
    a = np.vstack(outlines(pose, dims, cam))
    x0, y0 = np.clip(np.floor(a.min(0)).astype(int) - 1, 0, [shape[1], shape[0]]); x1, y1 = np.clip(np.ceil(a.max(0)).astype(int) + 2, 0, [shape[1], shape[0]])
    if x1 <= x0 or y1 <= y0: return im
    X, Y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1)); im[y0:y1, x0:x1] = (sil(np.c_[X.ravel(), Y.ravel()].astype(float), pose, dims, cam) <= 0).reshape(X.shape)
    return im

def border(m):
    """sub-pixel border points of a mask"""
    m = m.astype(bool); y, x = np.nonzero(m[:, 1:] != m[:, :-1]); p = [np.c_[x + .5, y]]; y, x = np.nonzero(m[1:] != m[:-1]); p.append(np.c_[x, y + .5])
    p = np.vstack(p).astype(float); return p[(p[:, 0] > 1) & (p[:, 0] < m.shape[1] - 2) & (p[:, 1] > 1) & (p[:, 1] < m.shape[0] - 2)]

def fit_pose(mask, dims, cam):
    """start pose of the block: the T whose silhouette follows the border of the first mask (robust least squares)"""
    pts = border(mask); yx = np.argwhere(mask); ce = cam.unproject(yx[:, ::-1].astype(float), dims[4] / 2).mean(0); L, W, S, V, H = dims
    off = (W + S) / 2 * S * V / (S * V + L * W); cand = []
    def refine(p, n, sc):
        lam = 1e-3; cost = lambda r: np.sum(np.sqrt(1 + (r / sc) ** 2) - 1); r = sil(pts, p, dims, cam); c = cost(r); st = [1e-4, 1e-4, 1e-3]
        for _ in range(n):
            J = np.stack([(sil(pts, p + np.eye(3)[k] * st[k], dims, cam) - r) / st[k] for k in range(3)], 1); w = 1 / np.sqrt(1 + (r / sc) ** 2)
            A = J.T @ (w[:, None] * J); g = J.T @ (w * r)
            for _ in range(8):
                d = np.clip(-np.linalg.solve(A + lam * np.diag(np.diag(A)), g), [-.05, -.05, -.3], [.05, .05, .3]); r2 = sil(pts, p + d, dims, cam); c2 = cost(r2)
                if c2 < c: break
                lam *= 6
            else: return p, c
            done = c - c2 < 1e-7 * c; p, r, c, lam = p + d, r2, c2, max(lam / 6, 1e-7)
            if done: break
        return p, c
    for a in np.arange(0, 2 * np.pi, np.pi / 6): cand.append(refine(np.array([ce[0] - np.sin(a) * off, ce[1] + np.cos(a) * off, a]), 12, 4.))
    cand.sort(key=lambda z: z[1]); fin = [refine(p, 40, .5) for p, _ in cand[:3]]
    return min(fin, key=lambda z: z[1])[0]
