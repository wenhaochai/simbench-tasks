"""Calibrated geometry: camera, arm kinematics, arm/brush solids and a small software renderer."""
import os, json, numpy as np, cv2
from scipy.spatial.transform import Rotation as R
from scipy.spatial import ConvexHull
HERE = os.path.dirname(os.path.abspath(__file__))
C = np.load(os.path.join(HERE, 'calib.npz'))
P = C['p']
ARMS = ['left', 'right']
F, FY, CXY, K1 = P[6], P[33], P[34:36], P[20]
RC, TC = R.from_rotvec(P[:3]).as_matrix(), P[3:6]
CAM = -RC.T @ TC
RB = [np.eye(3), R.from_rotvec(P[13:16]).as_matrix()]
TB = [np.zeros(3), P[16:19]]
LAG = P[19]                 # video frame k shows the robot at log frame k+LAG
TABLE = P[36]               # table height in the left base frame

class Camera:
    def __init__(self, Rm=RC, t=TC, f=F, fy=FY, cxy=CXY, k1=K1, size=224):
        self.R, self.t, self.f, self.fy, self.cxy, self.k1, self.size = Rm, t, f, fy, cxy, k1, size
        self.pos = -Rm.T @ t
    def depth(self, X):
        return (X @ self.R.T + self.t)[..., 2]
    def project(self, X):
        Q = X @ self.R.T + self.t
        u = Q[..., :2] / np.maximum(Q[..., 2:], 0.03)
        r2 = np.minimum((u ** 2).sum(-1, keepdims=True), 1.5)
        v = self.f * u * (1 + self.k1 * r2)
        s = self.size / 224.0
        return (v * np.array([1, self.fy]) + 112 + self.cxy) * s
    def backproject(self, px, z):
        u = (np.asarray(px, float) * 224.0 / self.size - 112 - self.cxy) / [self.f, self.f * self.fy]
        un = u.copy()
        for _ in range(10):
            un = u / (1 + self.k1 * (un ** 2).sum(-1, keepdims=True))
        d = np.c_[un, np.ones(len(un))] @ self.R
        return self.pos + d * ((z - self.pos[2]) / d[:, 2])[:, None]

def look_at(pos, target, f, size):
    z = target - pos; z = z / np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    Rm = np.stack([x, y, z])
    return Camera(Rm, -Rm @ pos, f, 1.0, np.zeros(2), 0.0, size)

def interp_log(robot, name, t):
    a = robot[name]; n = len(a)
    t = min(max(t, 0.0), n - 1.0); i = int(t); j = min(i + 1, n - 1); w = t - i
    return (1 - w) * a[i] + w * a[j]

def hand_pose(robot, arm, t):
    """World pose of the hand of one arm at (fractional) log frame t."""
    n = ARMS[arm]
    h = interp_log(robot, 'hand_' + n, t)
    U, _, Vt = np.linalg.svd(interp_log(robot, 'hand_rot_' + n, t))
    return RB[arm] @ h + TB[arm], RB[arm] @ (U @ Vt)

def link_points(robot, arm, t):
    """World positions of points on the six joint axes."""
    p = C['fk_' + ARMS[arm]]
    q = interp_log(robot, 'joints_' + ARMS[arm], t)
    ax = p[:18].reshape(6, 3); pt = p[18:36].reshape(6, 3)
    T, tr, out = np.eye(3), np.zeros(3), []
    for j in range(6):
        a = ax[j] / np.linalg.norm(ax[j])
        Rj = R.from_rotvec(a * q[j]).as_matrix()
        out.append(RB[arm] @ (T @ pt[j] + tr) + TB[arm])
        tr = tr + T @ (pt[j] - Rj @ pt[j]); T = T @ Rj
    return out

# ---------- brush, in the hand frame: u = width, v = thickness, w = towards the tip ----------
def brush_frame(arm):
    a, b = P[21 + 6 * arm:24 + 6 * arm], P[24 + 6 * arm:27 + 6 * arm]
    tip = (a + b) / 2
    u = a - b
    if u[0] < 0: u = -u
    u /= np.linalg.norm(u)
    w = np.array([0, 0, 1.0]) - u * u[2]; w /= np.linalg.norm(w)
    v = np.cross(w, u)
    return tip, np.stack([u, v, w], 1), np.linalg.norm(a - b)

def box(c, hx, hy, hz):
    return np.array([[c[0] + i * hx, c[1] + j * hy, c[2] + k * hz] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])

def slab(w0, w1, hw0, hw1, hv):
    """Tapered plate along w."""
    return np.array([[s * hw, t * hv, w] for w, hw in ((w0, hw0), (w1, hw1)) for s in (-1, 1) for t in (-1, 1)])

def prism(a, b, r, n=10):
    d = b - a; L = np.linalg.norm(d)
    if L < 1e-6: d, L = np.array([0, 0, 1e-3]), 1e-3
    d = d / L
    x = np.cross(d, [0.3, 0.5, 0.8]); x /= np.linalg.norm(x); y = np.cross(d, x)
    th = np.arange(n) * 2 * np.pi / n
    ring = r * (np.cos(th)[:, None] * x + np.sin(th)[:, None] * y)
    return np.r_[a + ring, b + ring]

# sizes of the drawn robot parts (m), fitted to the robot silhouettes in the dev videos
GEO = dict(tipx=1.0, bw=1.0, fw=1.0, fe=0.043, fr=0.062, neck=0.092, hand_w=0.013, body_r=0.034, body_z=0.075,
           fl_x=0.047, fl_y=0.030, fl_z=0.085, fl_hz=0.014, wing_x=0.012, wing_y=0.047, wing_hy=0.022, wing_hz=0.009,
           yel_x=0.022, yel_y=0.024, yel_z=0.122, yel_hz=0.024, cam_x=-0.085, cam_z=0.043, cam_hx=0.016,
           cam_hy=0.034, cam_hz=0.018, r_fore=0.030, r_wrist=0.033, r_elbow=0.025)
_g = os.path.join(HERE, 'geo.json')
if os.path.exists(_g):
    GEO.update(json.load(open(_g)))

def brush_solids(arm):
    """(vertices in hand frame, rgb) from tip to handle."""
    g = GEO
    tip, B, W = brush_frame(arm)
    hw = W / 2 * g['bw']
    fw = hw * g['fw']
    cream, metal = (236, 232, 214), (180, 190, 200)
    brist = (232, 214, 166) if arm == 0 else (238, 236, 232)
    parts = [
        (slab(-g['fe'], 0.0, fw * 0.97, hw, 0.006), brist),
        (slab(-g['fr'], -g['fe'], fw, fw, 0.0075), metal),
        (slab(-g['fr'] + 0.001, -g['fr'] + 0.006, fw * 1.01, fw * 1.01, 0.0085), (150, 90, 130)),
        (slab(-g['neck'], -g['fr'], 0.016, fw * 0.95, 0.006), cream),
        (slab(-0.150, -g['neck'], 0.012, g['hand_w'], 0.006), cream),
    ]
    tip = tip * np.array([1, 1, g['tipx']])
    return [(tip + v @ B.T, c) for v, c in parts]

def gripper_solids():
    g = GEO
    black, yellow = (22, 22, 25), (240, 200, 20)
    return [(prism(np.array([0, 0, -0.01]), np.array([0, 0, g['body_z']]), g['body_r']), black),
            (box((0, 0, g['fl_z']), g['fl_x'], g['fl_y'], g['fl_hz']), black),
            (box((0, g['wing_y'], g['fl_z'] - 0.005), g['wing_x'], g['wing_hy'], g['wing_hz']), black),
            (box((0, -g['wing_y'], g['fl_z'] - 0.005), g['wing_x'], g['wing_hy'], g['wing_hz']), black),
            (prism(np.array([0, 0, g['body_z'] - 0.01]), np.array([0, -0.003, g['yel_z'] - g['yel_hz'] + 0.004]), 0.020), black),
            (box((0, -0.004, g['yel_z']), g['yel_x'], g['yel_y'], g['yel_hz']), yellow),
            (box((g['cam_x'], 0.004, g['cam_z']), g['cam_hx'], g['cam_hy'], g['cam_hz']), (232, 234, 236)),   # wrist camera
            (prism(np.array([-0.05, 0, 0.03]), np.array([g['cam_x'] + 0.01, 0, g['cam_z']]), 0.010), black)]

def robot_solids(robot, arm, t):
    """World-frame solids (vertices, rgb) of one arm."""
    h, H = hand_pose(robot, arm, t)
    Q = link_points(robot, arm, t)
    black, dark = (25, 25, 28), (45, 45, 50)
    base = RB[arm] @ np.zeros(3) + TB[arm]
    s = [(prism(base, Q[1], 0.045), dark), (prism(Q[1], Q[2], 0.024), black),
         (prism(Q[2], Q[3], 0.028), dark), (prism(Q[3], Q[4], GEO['r_elbow']), black),
         (prism(Q[4], Q[5], GEO['r_fore']), dark), (prism(Q[5], h, GEO['r_wrist']), black)]
    for v, c in gripper_solids() + brush_solids(arm)[::-1]:
        s.append((h + v @ H.T, c))
    return s

LIGHT = np.array([0.3, -0.2, 0.93]) / np.linalg.norm([0.3, -0.2, 0.93])

def draw_solids(img, cam, solids, shade=True, color=None, shift=4):
    """Painter's algorithm over convex solids."""
    order = sorted(solids, key=lambda s: -cam.depth(s[0].mean(0)))
    sc = 1 << shift
    for V, col in order:
        if (cam.depth(V) < 0.05).any(): continue
        uv = cam.project(V)
        if (uv.max(0) < 0).any() or (uv.min(0) > cam.size).any(): continue
        hull = cv2.convexHull((uv * sc).astype(np.int32))
        if color is not None:
            cv2.fillConvexPoly(img, hull, color, cv2.LINE_8, shift); continue
        cv2.fillConvexPoly(img, hull, tuple(int(c * 0.8) for c in col), cv2.LINE_AA, shift)
        if not shade: continue
        ce = V.mean(0)
        H = ConvexHull(V)
        for tri, eq in zip(H.simplices, H.equations):
            n = eq[:3]
            if n @ (cam.pos - V[tri[0]]) <= 0: continue
            k = 0.72 + 0.33 * max(0.0, n @ LIGHT)
            cv2.fillConvexPoly(img, (uv[tri] * sc).astype(np.int32), tuple(min(255, int(c * k)) for c in col), cv2.LINE_8, shift)
