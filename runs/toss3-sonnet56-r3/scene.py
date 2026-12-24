"""Constants of the fitted scene: camera, arm kinematics, shapes, first-frame fit."""
import numpy as np, cv2
from scipy.spatial.transform import Rotation as R
from scipy.spatial import ConvexHull
from scipy.optimize import least_squares

W, H = 640, 480
# camera (fitted): rotation vector and translation world->camera, focal length in px
CAM_RV = np.array([1.251589, -1.270668, 1.082576]); CAM_T = np.array([-0.369941, 0.122343, 0.529812]); FOC = 641.62
CAM_R = R.from_rotvec(CAM_RV).as_matrix(); CAM_O = -CAM_R.T @ CAM_T
SIZE = 0.03031       # cube edge, m
BLACK_SIZE = 0.019   # edge of the black cube, m
Z0 = 0.0006          # table height in the arm's base frame, m
ROLL = -0.085        # offset of the wrist roll, rad
FIX_TIP = np.array([0.0192, -0.1118, 0.0009]); PIVOT = np.array([-0.0121, -0.0264, -0.0050])
JAW_GAIN, JAW_OFF = -1.121, 0.172      # moving-jaw angle = GAIN*radians(gripper) + OFF

# arm kinematics (public SO-100 model; reproduces robot.npz 'hand' exactly)
SIGN = [-1, -1, 1, 1, 1]
_POS = [(0, -.0452, .0165), (0, .1025, .0306), (0, .11257, .028), (0, .0052, .1349), (0, -.0601, 0)]
_ROT = [('x', 90), ('x', 90), ('x', -90), ('x', -90), ('y', 90)]
_AX = [(0, 1, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0), (0, 1, 0)]

def mat(Rm, p):
    M = np.eye(4); M[:3, :3] = Rm; M[:3, 3] = p; return M

def fk(j):
    """frames of the 5 links (4x4); the last one is the gripper (fixed jaw)."""
    M = np.eye(4); out = []
    for k in range(5):
        a = np.radians(SIGN[k] * j[k]) + (ROLL if k == 4 else 0)
        M = M @ mat(R.from_euler(*_ROT[k], degrees=True).as_matrix(), _POS[k]) @ mat(R.from_rotvec(np.array(_AX[k]) * a).as_matrix(), (0, 0, 0))
        out.append(M)
    return out

def fk_many(J):
    """gripper frames for an (N, 5) array of joint angles."""
    J = np.atleast_2d(J); n = len(J); M = np.tile(np.eye(4), (n, 1, 1))
    for k in range(5):
        a = np.radians(SIGN[k] * J[:, k]) + (ROLL if k == 4 else 0)
        B = np.tile(np.eye(4), (n, 1, 1)); B[:, :3, :3] = R.from_rotvec(np.outer(a, _AX[k])).as_matrix()
        M = M @ mat(R.from_euler(*_ROT[k], degrees=True).as_matrix(), _POS[k]) @ B
    return M

def jaw_angle(g): return JAW_GAIN * np.radians(g) + JAW_OFF

def prism(sections, half, zc=0.0):
    """sections: (y, x_low, x_high); returns convex pieces (vertex arrays) along the finger."""
    out = []
    for (a, b), (ha, hb) in zip(zip(sections[:-1], sections[1:]), zip(half[:-1], half[1:])):
        v = []
        for (y, lo, hi), h in ((a, ha), (b, hb)):
            v += [(x, y, zc + s * h) for x in (lo, hi) for s in (-1, 1)]
        out.append(np.array(v, float))
    return out

def box(x0, x1, y0, y1, z0, z1):
    return np.array([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)

# finger shapes traced from the videos, gripper frame (fingers point to -y)
FIXED_SEC = [(-.040, .0130, .0415), (-.065, .0158, .0378), (-.090, .0167, .0312), (-.102, .0172, .0272), (-.112, .0200, .0232)]
FIXED_HALF = [.012, .010, .009, .007, .005]
# moving jaw, its own frame (origin at its pivot)
MOVING_SEC = [(.006, -.0110, .0095), (-.017, -.0123, .0084), (-.059, -.0064, .0072), (-.072, -.0030, .0074), (-.093, .0050, .0090)]
MOVING_HALF = [.010, .010, .009, .007, .005]

def fixed_parts(): return prism(FIXED_SEC, FIXED_HALF)
def moving_parts(): return prism(MOVING_SEC, MOVING_HALF)
def yoke(): return box(-.022, .040, -.040, -.004, -.016, .012)

def planes(v):
    q = ConvexHull(v).equations
    q = np.unique(q.round(9), axis=0)
    return q[:, :3], -q[:, 3]

def project(P, cam=None):
    Rm, t, f = cam or (CAM_R, CAM_T, FOC)
    Q = P @ Rm.T + t
    return f * Q[..., :2] / Q[..., 2:] + [W / 2, H / 2], Q[..., 2]

CUBE = np.array([[a, b, c] for a in (-.5, .5) for b in (-.5, .5) for c in (-.5, .5)])

def _segdist(P, poly):
    a = poly; d = np.roll(poly, -1, 0) - a
    t = np.clip(((P[:, None] - a) * d).sum(-1) / ((d * d).sum(-1) + 1e-9), 0, 1)
    v = P[:, None] - a - t[..., None] * d; dist = np.sqrt((v * v).sum(-1)).min(1)
    cr = d[:, 0] * (P[:, None, 1] - a[:, 1]) - d[:, 1] * (P[:, None, 0] - a[:, 0])
    inside = (cr >= 0).all(1) | (cr <= 0).all(1)
    return np.where(inside, -dist, dist)

def fit_cube(mask, partial=False, size=SIZE):
    """pose (x, y, yaw) of a cube lying on the table from its silhouette."""
    cs = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    c = max(cs, key=len)[:, 0]
    c = c[np.linspace(0, len(c) - 1, 48).astype(int)].astype(float)
    if partial:  # cut off by the image border: ignore the contour along the border
        c = c[(c[:, 0] < W - 2) & (c[:, 1] < H - 2) & (c[:, 0] > 1)]
    def res(p):
        P = (CUBE * size) @ R.from_euler('z', p[2]).as_matrix().T + [p[0], p[1], Z0 + size / 2]
        u = project(P)[0]
        return _segdist(c, cv2.convexHull(u.astype(np.float32))[:, 0].astype(float))
    u = c.mean(0); d = CAM_R.T @ np.r_[(u - [W / 2, H / 2]) / FOC, 1]
    q = CAM_O + (Z0 + size / 2 - CAM_O[2]) / d[2] * d
    best = min((least_squares(res, [q[0], q[1], y], loss='soft_l1', x_scale=[.01, .01, .3]) for y in (-.5, 0, .5)), key=lambda r: r.cost)
    x, y, yaw = best.x
    return np.array([x, y, (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4])

def find_black(img):
    """mask of the black cube in the first frame, or None."""
    g = img.max(axis=2)
    m = (g < 45).astype(np.uint8); m[:300] = 0; m[:, :220] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2: return None
    k = 1 + int(np.argmax(st[1:, 4]))
    return lab == k if st[k, 4] > 250 else None
