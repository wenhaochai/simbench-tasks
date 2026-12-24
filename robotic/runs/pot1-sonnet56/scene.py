"""Calibrated camera, scene geometry and a small z-buffer rasteriser. Units: 0.1 m, robot frame."""
import numpy as np, cv2
from scipy.spatial.transform import Rotation as R

# camera fitted to six screws on the gripper housing plus the pot silhouettes (dev video)
CAM_RVEC = [1.98978, 0.29736, -0.18355]
CAM_T = [-4.06009, 0.73685, 11.33468]
CAM_F = 381.13
SCREWS = [[-0.335, -0.348, 1.316], [-0.395, -0.29, 1.127], [-0.348, -0.293, 0.813],
          [0.388, -0.478, 1.353], [0.51, -0.519, 1.198], [0.519, -0.433, 0.863]]
POT = dict(rt=0.6317, rb=0.5606, H=0.5572, hl=0.1009, hw=0.2314, ht=0.1581)
WALL = 0.05
H_COUNTER = 0.9616
H_SINK = 0.155
SINK = (4.25, 6.45, 1.50, 3.15)            # x0 x1 y0 y1 of the opening
COUNTER = (0.45, 6.95, 0.80, 4.25)
BASE_ORI = np.array([1.8, -0.2, 0.9])
ID_STATIC, ID_POT, ID_GRIP = 1, 2, 3


class Camera:
    def __init__(self, Rm, t, f):
        self.R, self.t, self.f = Rm, np.asarray(t, float), f

    @classmethod
    def recorded(cls):
        return cls(R.from_rotvec(CAM_RVEC).as_matrix(), CAM_T, CAM_F)

    @classmethod
    def look_at(cls, eye, target, f):
        z = np.subtract(target, eye).astype(float)
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        Rm = np.stack([x, np.cross(z, x), z])
        return cls(Rm, -Rm @ np.asarray(eye, float), f)

    def project(self, X):
        q = X @ self.R.T + self.t
        return self.f * q[:, :2] / q[:, 2:] + 112, q[:, 2]

    def unproject(self, u, v, z):
        d = self.R.T @ np.array([(u - 112) / self.f, (v - 112) / self.f, 1.0])
        o = -self.R.T @ self.t
        return o + d * (z - o[2]) / d[2]


class Raster:
    """z-buffer at S times 224 px; keeps inverse depth, object id and colour per pixel."""
    def __init__(self, cam, S):
        self.cam, self.S, n = cam, S, 224 * S
        self.iz = np.zeros((n, n))
        self.ids = np.zeros((n, n), np.uint8)
        self.col = np.zeros((n, n, 3), np.float32)

    def copy(self):
        r = Raster.__new__(Raster)
        r.cam, r.S = self.cam, self.S
        r.iz, r.ids, r.col = self.iz.copy(), self.ids.copy(), self.col.copy()
        return r

    def add(self, mesh):
        light = np.array([0.25, -0.55, 0.8])
        light /= np.linalg.norm(light)
        n = 224 * self.S
        eye = -self.cam.R.T @ self.cam.t
        for tris, ident, color in mesh:
            uv, z = self.cam.project(tris.reshape(-1, 3))
            uv = (uv * self.S).reshape(-1, 3, 2)
            z = z.reshape(-1, 3)
            nor = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            nor /= np.linalg.norm(nor, axis=1, keepdims=True) + 1e-12
            nor *= np.sign(((eye - tris[:, 0]) * nor).sum(1, keepdims=True)) + 1e-12
            shade = (0.74 if ident == ID_GRIP else 0.62) + 0.45 * np.clip(nor @ light, 0, 1)
            for k in range(len(tris)):
                if z[k].min() < 0.3:
                    continue
                (ax, ay), (bx, by), (cx, cy) = uv[k]
                x0 = max(int(min(ax, bx, cx)), 0)
                x1 = min(int(max(ax, bx, cx)) + 2, n)
                y0 = max(int(min(ay, by, cy)), 0)
                y1 = min(int(max(ay, by, cy)) + 2, n)
                den = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
                if x1 <= x0 or y1 <= y0 or abs(den) < 1e-9:
                    continue
                X = np.arange(x0, x1) + 0.5 - ax
                Y = (np.arange(y0, y1) + 0.5 - ay)[:, None]
                w1 = (X * (cy - ay) - Y * (cx - ax)) / den
                w2 = (Y * (bx - ax) - X * (by - ay)) / den
                w0 = 1 - w1 - w2
                iz = w0 / z[k, 0] + w1 / z[k, 1] + w2 / z[k, 2]
                sub = self.iz[y0:y1, x0:x1]
                m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & (iz > sub)
                sub[m] = iz[m]
                self.ids[y0:y1, x0:x1][m] = ident
                self.col[y0:y1, x0:x1][m] = np.asarray(color, np.float32) * shade[k]


# ------------------------------------------------------------------ mesh helpers
def quad(a, b, c, d):
    return np.array([[a, b, c], [a, c, d]], float)


def hull_prism(front, back):
    """Closed solid between two polygons with the same number of corners."""
    front, back = np.asarray(front, float), np.asarray(back, float)
    n = len(front)
    T = []
    for i in range(n):
        j = (i + 1) % n
        T += list(quad(front[i], front[j], back[j], back[i]))
    for poly in (front, back):
        T += [np.array([poly[0], poly[i], poly[i + 1]]) for i in range(1, n - 1)]
    return np.array(T)


def cuboid(x0, x1, y0, y1, z0, z1):
    return hull_prism([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
                      [[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]])


def ring(r, z, n=32):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)]


def band(a, b):
    n = len(a)
    return np.array([t for i in range(n) for t in quad(a[i], a[(i + 1) % n], b[(i + 1) % n], b[i])])


def tube(p0, p1, r, n=20):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    z = (p1 - p0) / np.linalg.norm(p1 - p0)
    x = np.cross(z, [0.3, 0.9, 0.1])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c = r * (np.cos(a)[:, None] * x + np.sin(a)[:, None] * y)
    cap = np.array([np.array([p1, p1 + c[i], p1 + c[(i + 1) % n]]) for i in range(n)])
    return np.concatenate([band(p0 + c, p1 + c), cap])


# ------------------------------------------------------------------ pot
def pot_hulls():
    rt, rb, H, hl, hw, ht = (POT[k] for k in ('rt', 'rb', 'H', 'hl', 'hw', 'ht'))
    body = np.r_[ring(rb, 0), ring(rt, H)]
    hs = [np.array([[s * (rt * 0.9 + u * (hl + rt * 0.1)), v * hw / 2, H - w * ht]
                    for u in (0, 1) for v in (-1, 1) for w in (0, 1)]) for s in (-1, 1)]
    return [body] + hs


POT_COLORS = dict(body=(118, 152, 156), band=(196, 172, 140))  # RGB


def pot_mesh(pos, Rm, colors=None):
    c = colors or POT_COLORS
    body, tan = np.array(c['body'], float), np.array(c['band'], float)
    rt, rb, H, hl, hw, ht = (POT[k] for k in ('rt', 'rb', 'H', 'hl', 'hw', 'ht'))
    r = lambda z: rb + (rt - rb) * z / H
    z0, z1 = H - 0.2, H - 0.05
    parts = [(band(ring(rb, 0), ring(r(z0), z0)), body), (band(ring(r(z0), z0), ring(r(z1), z1)), tan),
             (band(ring(r(z1), z1), ring(rt, H)), body * 1.05),
             (band(ring(rt, H), ring(rt - WALL, H)), body * 1.15),
             (band(ring(rt - WALL, H), ring(rb - WALL, 0.06)), body * 0.82),
             (band(ring(rb - WALL, 0.06), ring(1e-3, 0.06)), body * 0.8),
             (band(ring(rb, 0), ring(1e-3, 0)), body * 0.9)]
    for s in (-1, 1):
        x0, x1 = sorted([s * (rt * 0.96), s * (rt + hl)])
        parts.append((cuboid(x0, x1, -hw / 2, hw / 2, H - ht, H - 0.02), tan))
    return [(T @ Rm.T + pos, ID_POT, col) for T, col in parts]


# ------------------------------------------------------------------ gripper and arm
def gripper_rotations(state):
    base = R.from_euler('xyz', BASE_ORI)
    return [R.from_euler('xyz', s[3:6]) * base.inv() for s in state]


def gripper_mesh(tcp, rot, off, arm=True):
    white, black, steel = (232, 236, 242), (38, 42, 46), (160, 162, 165)
    poly = [(-0.45, 0.66), (0.45, 0.66), (0.60, 0.80), (0.56, 1.05), (0.42, 1.58), (-0.42, 1.58), (-0.56, 1.0), (-0.54, 0.75)]
    parts = [(hull_prism([[x, -0.42, z] for x, z in poly], [[x, 0.36, z] for x, z in poly]), white),
             (tube([0, 0, 1.55], [0, 0, 2.02], 0.40), steel),
             (cuboid(-0.42, 0.42, -0.25, 0.25, 0.52, 0.68), black)]
    for s in (-1, 1):
        x = s * off
        parts.append((cuboid(x - 0.04, x + 0.04, -0.1, 0.1, -0.03, 0.36), black))
        # knuckle: slanted link from the housing to the finger
        a, b = s * (off + 0.13), x
        parts.append((hull_prism([[a - 0.07, -0.13, 0.6], [a + 0.07, -0.13, 0.6], [b + 0.05, -0.13, 0.3], [b - 0.05, -0.13, 0.3]],
                                 [[a - 0.07, 0.13, 0.6], [a + 0.07, 0.13, 0.6], [b + 0.05, 0.13, 0.3], [b - 0.05, 0.13, 0.3]]), black))
    for sx, sy, sz in SCREWS:
        y = -0.425
        parts.append((quad([sx - 0.04, y, sz - 0.04], [sx + 0.04, y, sz - 0.04], [sx + 0.04, y, sz + 0.04], [sx - 0.04, y, sz + 0.04]), (90, 95, 100)))
    mesh = [(rot.apply(T.reshape(-1, 3)).reshape(-1, 3, 3) + tcp, ID_GRIP, c) for T, c in parts]
    if arm:  # visual only: wrist, forearm, upper arm to a fixed shoulder
        wrist = tcp + rot.apply([0, 0, 2.0])
        top = wrist + [0, 0, 0.9]
        elbow = np.array([0.45 * tcp[0] - 1.3, 3.5, 5.2])
        shoulder = np.array([-1.5, 3.8, 2.2])
        for a, b, r in ((wrist, top, 0.43), (top, elbow, 0.34), (elbow, shoulder, 0.42)):
            mesh.append((tube(a, b, r), ID_GRIP, white))
    return mesh


# ------------------------------------------------------------------ kitchen
def static_boxes():
    """Collision boxes (x0, x1, y0, y1, z0, z1)."""
    x0, x1, y0, y1 = COUNTER
    sx0, sx1, sy0, sy1 = SINK
    h, b, f = H_COUNTER, H_COUNTER - 0.2, H_SINK
    return [(x0, sx0, y0, y1, b, h), (sx1, x1, y0, y1, b, h), (sx0, sx1, y0, sy0, b, h), (sx0, sx1, sy1, y1, b, h),
            (sx0, sx1, sy0, sy1, f - 0.2, f),
            (sx0 - 0.1, sx0, sy0, sy1, f, b), (sx1, sx1 + 0.1, sy0, sy1, f, b),
            (sx0, sx1, sy0 - 0.1, sy0, f, b), (sx0, sx1, sy1, sy1 + 0.1, f, b),
            (x0, x1, y1, y1 + 0.3, h, h + 4.5), (x0 - 0.2, x0 + 0.05, 2.6, y1, h, h + 4.5)]


def static_mesh():
    x0, x1, y0, y1 = COUNTER
    sx0, sx1, sy0, sy1 = SINK
    h, f = H_COUNTER, H_SINK
    wood, dwood, white = (232, 200, 170), (170, 148, 128), (238, 242, 244)
    dark, metal, black = (48, 60, 68), (112, 118, 122), (35, 42, 50)
    M = []

    def add(T, c):
        M.append((np.asarray(T, float), ID_STATIC, c))

    def top(a, b, c, d, z, col):
        add(quad([a, c, z], [b, c, z], [b, d, z], [a, d, z]), col)
    top(x0, sx0, y0, y1, h, wood)
    top(sx1, x1, y0, y1, h, wood)
    top(sx0, sx1, y0, sy0, h, wood)
    top(sx0, sx1, sy1, y1, h, wood)
    top(sx0, sx1, sy0, sy1, f, metal)
    for a, b in (((sx0, sy0), (sx1, sy0)), ((sx0, sy1), (sx1, sy1)), ((sx0, sy0), (sx0, sy1)), ((sx1, sy0), (sx1, sy1))):
        add(quad([*a, f], [*b, f], [*b, h], [*a, h]), (90, 98, 104))
    top(0.72, 2.92, 1.5, 3.95, h + 0.004, black)                       # hob
    for cx, cy, r in ((1.6, 2.2, 0.5), (1.9, 3.35, 0.38)):
        add(band(ring(r, h + 0.008) + [cx, cy, 0], ring(r * 0.5, h + 0.008) + [cx, cy, 0]), (150, 45, 55))
    add(quad([x0, y0, h - 0.22], [x1, y0, h - 0.22], [x1, y0, h], [x0, y0, h]), wood)
    add(quad([x0, y0 + 0.08, h - 4.6], [x1, y0 + 0.08, h - 4.6], [x1, y0 + 0.08, h - 0.22], [x0, y0 + 0.08, h - 0.22]), white)
    for xa, xb in ((x0, x0), (x1, x1)):
        add(quad([xa, y0, h - 4.9], [xb, y1, h - 4.9], [xb, y1, h], [xa, y0, h]), dwood)
    add(quad([x0, y1, h], [x1, y1, h], [x1, y1, h + 5], [x0, y1, h + 5]), dark)
    add(cuboid(x0 - 0.15, x0 + 0.05, 2.6, y1, h, h + 5), dwood)          # left side panel
    add(tube([5.45, 3.7, h], [5.45, 3.7, h + 1.5], 0.17), metal)        # tap
    add(tube([5.45, 3.7, h + 1.5], [5.4, 3.0, h + 1.65], 0.13), metal)
    add(tube([5.45, 3.7, h + 0.55], [5.95, 3.65, h + 0.6], 0.09), metal)
    add(quad([-6, -4, h - 4.9], [14, -4, h - 4.9], [14, 9, h - 4.9], [-6, 9, h - 4.9]), (120, 112, 104))
    add(quad([-6, 4.6, h - 4.9], [14, 4.6, h - 4.9], [14, 4.6, h + 7], [-6, 4.6, h + 7]), (44, 55, 62))
    return M


def opening_mask(cam, S=3):
    x0, x1, y0, y1 = SINK
    z = H_COUNTER
    uv = cam.project(np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]))[0]
    m = np.zeros((224 * S, 224 * S), np.uint8)
    cv2.fillConvexPoly(m, (uv * S * 16).astype(np.int32), 255, 8, 4)
    return cv2.resize(m, (224, 224), interpolation=cv2.INTER_AREA) / 255.
