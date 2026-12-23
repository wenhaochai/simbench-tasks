"""Camera model, T-block geometry, silhouette rendering and pose fit from one mask."""
import numpy as np, cv2
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize

W, HH = 320, 240

class Camera:
    def __init__(self, rvec, tvec, f, cx=160, cy=120):
        self.R = Rotation.from_rotvec(rvec).as_matrix(); self.t = np.asarray(tvec, float)
        self.f, self.cx, self.cy = f, cx, cy
    @property
    def pos(self): return -self.R.T @ self.t
    def cam(self, X): return X @ self.R.T + self.t
    def project_cam(self, Xc): return self.f * Xc[..., :2] / Xc[..., 2:3] + [self.cx, self.cy]
    def project(self, X): return self.project_cam(self.cam(X))
    def ray_plane(self, uv, z):
        d = np.c_[(uv - [self.cx, self.cy]) / self.f, np.ones(len(uv))] @ self.R
        o = self.pos
        return o + d * ((z - o[2]) / d[:, 2])[:, None]

def t_polys(dim):
    """Two convex rectangles (CCW) of the T in the block frame; origin at its centre of area."""
    L, a, b, c = dim[:4]          # bar length, bar thickness, stem length, stem width
    yc = (L*a*(-a/2) + b*c*(-a - b/2)) / (L*a + b*c)
    rect = lambda x0, x1, y0, y1: np.array([[x0, y0-yc], [x1, y0-yc], [x1, y1-yc], [x0, y1-yc]])
    return [rect(-L/2, L/2, -a, 0), rect(-c/2, c/2, -a-b, -a)]

def place(poly, pose):
    x, y, th = pose; c, s = np.cos(th), np.sin(th)
    return poly @ np.array([[c, s], [-s, c]]) + [x, y]

def silhouette(cam, dim, pose, table_z, ss=4):
    """Coverage (0..1) per pixel of the extruded T."""
    H = dim[4]
    m = np.zeros((HH*ss, W*ss), np.uint8)
    for poly in t_polys(dim):
        p = place(poly, pose)
        V = np.r_[np.c_[p, np.full(4, table_z)], np.c_[p, np.full(4, table_z + H)]]
        uv = (cam.project(V) + 0.5) * ss - 0.5
        hull = cv2.convexHull(np.round(uv*16).astype(np.int32))
        cv2.fillConvexPoly(m, hull, 255, 8, 4)
    return cv2.resize(m, (W, HH), interpolation=cv2.INTER_AREA).astype(np.float32) / 255

def fit_pose(cam, dim, mask, table_z):
    """Pose (x, y, theta) of the block from one silhouette (brute force over angle, then refine)."""
    mask = mask.astype(np.float32)
    ys, xs = np.nonzero(mask > 0.5)
    c = cam.ray_plane(np.array([[xs.mean(), ys.mean()]]), table_z + dim[4]/2)[0, :2]
    loss = lambda q: float(np.sum((silhouette(cam, dim, q, table_z) - mask)**2))
    cand = sorted((loss((c[0], c[1], th)), th) for th in np.linspace(-np.pi, np.pi, 72, endpoint=False))[:4]
    best = None
    for _, th in cand:
        x0 = np.array([c[0], c[1], th])
        r = minimize(loss, x0, method='Nelder-Mead', options=dict(
            initial_simplex=x0 + np.r_[[[0, 0, 0]], np.diag([0.01, 0.01, 0.08])], xatol=1e-4, fatol=1e-3, maxiter=300))
        if best is None or r.fun < best.fun: best = r
    return best.x
