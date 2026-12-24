"""Fixed facts of the scene (camera, table, arm kinematics, shapes) and image -> start pose fits."""
import json, os
import numpy as np, cv2
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
PAR = json.load(open(os.path.join(HERE, 'params.json')))
W, H = 640, 480

# ---- SO-100 kinematics: (offset, quaternion wxyz, joint axis) of each link in its parent, metres
S2 = 0.7071068
LINKS = [('shoulder', (0, -0.0452, 0.0165), (S2, S2, 0, 0), (0, 1, 0)),
         ('upper', (0, 0.1025, 0.0306), (S2, S2, 0, 0), (1, 0, 0)),
         ('lower', (0, 0.11257, 0.028), (S2, -S2, 0, 0), (1, 0, 0)),
         ('wrist', (0, 0.0052, 0.1349), (S2, -S2, 0, 0), (1, 0, 0)),
         ('fixed', (0, -0.0601, 0), (S2, 0, S2, 0), (0, 1, 0)),
         ('moving', (-0.0202, -0.0244, 0), (0, 0, 1, 0), (0, 0, 1))]
SIGN = np.array([-1, -1, 1, 1, -1.0])   # recorded degrees -> model joint direction


def table_from_base():
    """Rotation Rt and height z0 of the table plane in the arm base frame: X_base = Rt X_world + [0,0,z0]."""
    z0, tx, ty = PAR['table']
    return Rot.from_rotvec([tx, ty, 0]).as_matrix(), z0


class Camera:
    def __init__(self, c=None):
        c = PAR['camera'] if c is None else c
        self.f, self.cx, self.cy, self.k1 = c[0], c[7], c[8], c[9]
        Rt, z0 = table_from_base()
        self.R = Rot.from_rotvec(c[1:4]).as_matrix() @ Rt          # world -> camera (x right, y down, z forward)
        self.pos = Rt.T @ (np.array(c[4:7]) - [0, 0, z0])

    def to_cam(self, X):
        return (np.asarray(X, float) - self.pos) @ self.R.T

    def project(self, X):
        Xc = self.to_cam(X); z = Xc[..., 2]
        x, y = Xc[..., 0] / z, Xc[..., 1] / z; d = 1 + self.k1 * (x * x + y * y)
        return np.stack([self.cx + self.f * x * d, self.cy + self.f * y * d], -1), z

    def ray_to_plane(self, uv, z):
        d = self.R.T @ np.array([(uv[0] - self.cx) / self.f, (uv[1] - self.cy) / self.f, 1.0])
        return self.pos + d * (z - self.pos[2]) / d[2]


CORNERS = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float) / 2


def fill_hull(uv, shape=(H, W), shift=4):
    """Filled convex outline of projected points (pixel centres at integer coordinates)."""
    m = np.zeros(shape, np.uint8); hull = cv2.convexHull(np.asarray(uv, np.float32))[:, 0]
    hull = np.clip(hull, -4000, 4000)
    cv2.fillConvexPoly(m, np.round(hull * 2 ** shift).astype(np.int32), 1, cv2.LINE_8, shift); return m


def cube_corners(pos, R, size): return CORNERS * size @ np.asarray(R).T + pos


def yawR(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def fit_cube(mask, size, cam, ignore=None):
    """x, y, yaw of a cube standing on the table from its silhouette. Returns (x, y, yaw), mismatch fraction."""
    ys, xs = np.nonzero(mask); UP = 4
    x0, x1, y0, y1 = max(0, xs.min() - 14), min(W, xs.max() + 15), max(0, ys.min() - 14), min(H, ys.max() + 15)
    big = cv2.resize(mask[y0:y1, x0:x1].astype(np.float32), None, fx=UP, fy=UP, interpolation=cv2.INTER_LINEAR)
    ig = np.zeros_like(big, bool) if ignore is None else cv2.resize(ignore[y0:y1, x0:x1].astype(np.uint8), None, fx=UP, fy=UP, interpolation=cv2.INTER_NEAREST) > 0
    area = big.sum()

    def cost(p):
        uv, _ = cam.project(cube_corners([p[0], p[1], size / 2], yawR(p[2]), size))
        m = fill_hull((uv - [x0, y0] + 0.5) * UP - 0.5, big.shape).astype(np.float32)
        return float(np.abs(m - big)[~ig].sum() / area)
    c = cam.ray_to_plane((xs.mean(), ys.mean()), size * 0.5); best = None
    for a in np.radians(np.arange(-45, 45, 15)):
        r = minimize(cost, [c[0], c[1], a], method='Nelder-Mead',
                     options=dict(initial_simplex=[[c[0], c[1], a], [c[0] + .006, c[1], a], [c[0], c[1] + .004, a], [c[0], c[1], a + .2]], xatol=1e-5, fatol=1e-5, maxiter=250))
        if best is None or r.fun < best.fun: best = r
    p = best.x; p[2] = (p[2] + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return p, best.fun


def find_black(img, red_mask):
    """Mask of the black cube on the table in the first frame, or None."""
    hsv_v = img.max(2).astype(np.uint8)
    dark = (hsv_v < 75).astype(np.uint8); dark[:250] = 0; dark[:, :190] = 0; dark[red_mask] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    if n < 2: return None
    k = 1 + int(np.argmax(st[1:, 4]))
    if st[k, 4] < 200: return None
    m = (lab == k).astype(np.uint8)
    ys, xs = np.nonzero(m); hull = cv2.convexHull(np.c_[xs, ys].astype(np.int32))
    out = np.zeros_like(m); cv2.fillConvexPoly(out, hull, 1); return out.astype(bool)
