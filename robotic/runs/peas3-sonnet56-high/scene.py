"""Calibrated description of the scene: camera, arm, scoop, light, containers.
All numbers were fitted once on the development videos (see NOTES.md).
Coordinates are the base frame of the arm (x forward, y left, z up), metres."""
import numpy as np
from scipy.interpolate import PchipInterpolator

# ---------------------------------------------------------------- camera
CAM_R = np.array([[-0.0011688, 0.9997695, -0.0214374],
                  [0.8929058, -0.0086086, -0.4501613],
                  [-0.4502421, -0.0196678, -0.8926899]])
CAM_t = np.array([-0.2282724, -0.4053648, 0.6739008])
CAM_F, CAM_K1 = 393.3947, 0.040160
CAM_POS = -CAM_R.T @ CAM_t
W, H = 640, 480
TIME_OFFSET = -0.022          # video frame k shows the robot at t[k] + TIME_OFFSET

LIGHT = np.array([0.029, 0.501, 1.872])  # the main lamp, from the shadows

# ---------------------------------------------------------------- arm (YAM) kinematics
# axis directions / points on the axes at the zero pose; reproduces `hand` exactly.
# The roll of joint 6 (+x) does not move the hand point; its sign was taken from the video.
ARM_W = np.array([[0, 0, 1], [0, 1, 0], [0, -1, 0], [0, -1, 0], [0, 0, -1], [1, 0, 0]], float)
ARM_Q = np.array([[0, 0, 0], [0.02, 0, 0.104], [-0.244, 0, 0.104], [0.001, 0, 0.164],
                  [0.075, 0, 0], [0, 0, 0.164]], float)
ARM_HAND = np.array([0.245, 0, 0.164])

# ---------------------------------------------------------------- scoop, in the hand frame
# (positions relative to the hand point, axes = base axes at the zero pose)
SCOOP_V = np.array([
    [0.1518, -0.0002, -0.0306],   # 0 T  tip
    [0.0510, 0.0005, -0.0651],    # 1 K  keel (deepest point)
    [0.0338, 0.0619, -0.0322],    # 2 S  side corner
    [0.0338, -0.0623, -0.0322],   # 3 S2 side corner
    [-0.0249, -0.0019, -0.0363],  # 4 P  back point of the rim
])
SCOOP_TRIS = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 4], [1, 4, 3]], np.int32)
SCOOP_RIM = [0, 2, 4, 3]

# ---------------------------------------------------------------- static scene
TABLE_Z = -0.045
TABLE_X, TABLE_Y = (-0.10, 0.63), (-0.45, 0.70)  # edges of the plywood top
BOX_RIM_Z, BOX_FLOOR_Z = 0.075, -0.043
# rim corners: far-left, far-right, near-right, near-left (far = small x)
BOX_RIM = np.array([[0.2297, -0.1236], [0.2316, 0.0409], [0.4772, 0.0339], [0.4730, -0.1236]])
BOX_INSET = 0.006
TRAY_RIM_Z, TRAY_FLOOR_Z = 0.047, 0.009
# inner edge of the rim (the flange around it is about 8 mm wide)
TRAY_RIM = np.array([[0.2600, 0.1670], [0.2625, 0.2878], [0.4505, 0.2862], [0.4490, 0.1622]])
TRAY_INSET = 0.004


def _rot(w, th):
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def forward_kinematics(q):
    """Return (link transforms [(R, t)], hand rotation, hand position)."""
    R, t, links = np.eye(3), np.zeros(3), []
    for i in range(6):
        Ri = _rot(ARM_W[i], q[i])
        t = R @ (ARM_Q[i] - Ri @ ARM_Q[i]) + t
        R = R @ Ri
        links.append((R.copy(), t.copy()))
    return links, R, R @ ARM_HAND + t


class Trajectory:
    """Recorded joint motion, interpolated; time is video time."""

    def __init__(self, t, joints, hand=None):
        t = np.asarray(t, float)
        joints = np.asarray(joints, float)
        self.t0, self.t1 = t[0], t[-1]
        self.f = PchipInterpolator(t, joints, axis=0) if len(t) > 1 else (lambda x: joints[0])

    def joints(self, tv):
        return self.f(np.clip(tv + TIME_OFFSET, self.t0, self.t1))

    def scoop(self, tv):
        return self.in_hand(SCOOP_V, tv)

    def in_hand(self, verts, tv):
        """World position of points fixed in the hand frame."""
        _, R, h = forward_kinematics(self.joints(tv))
        return verts @ R.T + h


def project(X):
    """World points (n,3) -> pixel coordinates (n,2) and camera depth (n,)."""
    Xc = np.asarray(X, float) @ CAM_R.T + CAM_t
    z = Xc[..., 2]
    x, y = Xc[..., 0] / z, Xc[..., 1] / z
    d = 1 + CAM_K1 * (x * x + y * y)
    return np.stack([CAM_F * x * d + W / 2, CAM_F * y * d + H / 2], -1), z


def rays(px):
    """Pixel coordinates (n,2) -> world ray directions (n,3)."""
    p = (np.asarray(px, float) - [W / 2, H / 2]) / CAM_F
    u = p.copy()
    for _ in range(8):
        u = p / (1 + CAM_K1 * (u ** 2).sum(-1, keepdims=True))
    return np.concatenate([u, np.ones(u.shape[:-1] + (1,))], -1) @ CAM_R


def back_project(px, z):
    d = rays(px)
    return CAM_POS + d * ((z - CAM_POS[2]) / d[..., 2])[..., None]


def shadow_on_plane(X, z):
    """Project world points from the lamp onto the plane at height z."""
    X = np.asarray(X, float)
    s = (z - LIGHT[2]) / (X[..., 2] - LIGHT[2])
    return LIGHT + s[..., None] * (X - LIGHT)


def rounded_polygon(corners, c=0.018):
    """Cut each corner of a quadrilateral (chamfer), giving 8 points."""
    out = []
    n = len(corners)
    for i in range(n):
        p, a, b = corners[i], corners[i - 1], corners[(i + 1) % n]
        out.append(p + (a - p) * c / np.linalg.norm(a - p))
        out.append(p + (b - p) * c / np.linalg.norm(b - p))
    return np.array(out)


def inset_polygon(poly, d):
    cen = poly.mean(0)
    v = poly - cen
    return cen + np.sign(v) * np.maximum(np.abs(v) - d, 0)


def container_triangles(rim_xy, rim_z, floor_z, inset):
    """Walls (rim polygon down to the inset floor polygon) and floor of an open container."""
    top = rounded_polygon(rim_xy)
    bot = rounded_polygon(inset_polygon(rim_xy, inset))
    n = len(top)
    T = []
    for i in range(n):
        j = (i + 1) % n
        a, b = np.r_[bot[i], floor_z], np.r_[bot[j], floor_z]
        c, d = np.r_[top[j], rim_z], np.r_[top[i], rim_z]
        T.append([a, b, c])
        T.append([a, c, d])
    # floor: a fan over the chamfered outline
    for i in range(1, n - 1):
        T.append([np.r_[bot[0], floor_z], np.r_[bot[i], floor_z], np.r_[bot[i + 1], floor_z]])
    return np.array(T)
