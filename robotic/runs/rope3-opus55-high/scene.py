"""Fixed scene model: camera, SO-100 kinematics, gripper geometry.
All numbers here were fitted once to the dev videos (see NOTES.md); nothing is read from videos at run time."""
import numpy as np

# ---------------- camera (pinhole + one radial term), base frame of the arm -> pixels
CAM_F = 545.3768872651
CAM_C = np.array([320.0, 240.0])
CAM_K1 = 0.2863818862
CAM_R = np.array([[0.5126224394, -0.8545451379, 0.0834915671],
                  [-0.3548988292, -0.2994272269, -0.885658036],
                  [0.781834417, 0.4243771235, -0.4567701845]])
CAM_T = np.array([-0.21361315, -0.0723173482, 0.4435381681])
# video frame i shows the robot at time t_i + TIME_OFFSET
TIME_OFFSET = -0.0499
# letter paper on the table (x, y of one corner, angle, size as seen in robot units)
PAPER = (0.1439638801, -0.1654065604, -1.5271394488, 0.1862687107, 0.2566592877)


class Camera:
    def __init__(self, R, t, f, c, k1=0.0, w=640, h=480):
        self.R, self.t, self.f, self.c, self.k1, self.w, self.h = np.asarray(R, float), np.asarray(t, float), f, np.asarray(c, float), k1, w, h

    @property
    def center(self):
        return -self.R.T @ self.t

    def to_cam(self, X):
        return np.asarray(X, float) @ self.R.T + self.t

    def project(self, X):
        """X (...,3) world -> (uv (...,2), depth (...))"""
        Xc = self.to_cam(X)
        z = Xc[..., 2]
        x = Xc[..., :2] / np.maximum(z, 1e-6)[..., None]
        if self.k1:
            r2 = (x ** 2).sum(-1, keepdims=True)
            x = x * (1 + self.k1 * r2)
        return self.f * x + self.c, z

    def backproject_plane(self, uv, z0):
        x = (np.atleast_2d(uv) - self.c) / self.f
        if self.k1:
            xu = x.copy()
            for _ in range(30):
                r2 = (xu ** 2).sum(1, keepdims=True)
                xu = x / (1 + self.k1 * r2)
            x = xu
        d = np.concatenate([x, np.ones((len(x), 1))], 1) @ self.R
        C = self.center
        s = (z0 - C[2]) / d[:, 2]
        return C + s[:, None] * d


def main_camera():
    return Camera(CAM_R, CAM_T, CAM_F, CAM_C, CAM_K1)


def look_at_camera(eye, target, f=520.0, up=(0, 0, 1)):
    eye, target, up = np.asarray(eye, float), np.asarray(target, float), np.asarray(up, float)
    z = target - eye; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return Camera(R, -R @ eye, f, (320.0, 240.0), 0.0)


# ---------------- SO-100 kinematics (public model; joints in degrees as recorded)
def arm_angles(J):
    J = np.radians(np.atleast_2d(J))
    q0 = -J[:, 0] - np.pi / 2
    a1 = J[:, 1] - 0.24378
    a2 = a1 - J[:, 2] + 0.28231
    a3 = a2 - J[:, 3] - 0.038535
    rho = J[:, 4]
    return q0, a1, a2, a3, rho


def chain_points(J):
    """base, pan axis foot, shoulder, elbow, wrist, hand point: (N,6,3)"""
    q0, a1, a2, a3, _ = arm_angles(J)
    rs = [0.0306 + 0 * q0]; zs = [0.119 + 0 * q0]
    for L, a in [(0.116, a1), (0.135, a2), (0.1601, a3)]:
        rs.append(rs[-1] + L * np.cos(a)); zs.append(zs[-1] + L * np.sin(a))
    out = [np.stack([0 * q0, 0 * q0, 0 * q0], 1), np.stack([0 * q0, -0.0452 + 0 * q0, 0 * q0], 1)]
    for r, z in zip(rs, zs):
        out.append(np.stack([r * np.cos(q0), -0.0452 + r * np.sin(q0), z], 1))
    return np.stack(out, 1)


def hand_pose(J):
    """hand point (N,3) and rotation (N,3,3) of the gripper frame.
    gripper frame axes: x along the fingers (towards the tips), y, z (closing direction is -z... see JAW)."""
    q0, a1, a2, a3, rho = arm_angles(J)
    P = chain_points(J)[:, -1]
    er = np.stack([np.cos(q0), np.sin(q0), 0 * q0], 1)
    el = np.stack([-np.sin(q0), np.cos(q0), 0 * q0], 1)
    ez = np.array([0, 0, 1.0])
    d = np.cos(a3)[:, None] * er + np.sin(a3)[:, None] * ez
    n = -np.sin(a3)[:, None] * er + np.cos(a3)[:, None] * ez
    eb = np.cos(rho)[:, None] * n + np.sin(rho)[:, None] * el
    ec = -np.sin(rho)[:, None] * n + np.cos(rho)[:, None] * el
    R = np.stack([d, eb, -ec], 2)  # columns; right handed
    return P, R


def link_frames(J):
    """rotation matrices for upper arm / forearm links (x along link, y lateral)"""
    q0, a1, a2, a3, rho = arm_angles(J)
    er = np.stack([np.cos(q0), np.sin(q0), 0 * q0], 1)
    el = np.stack([-np.sin(q0), np.cos(q0), 0 * q0], 1)
    ez = np.array([0, 0, 1.0])
    out = []
    for a in (a1, a2):
        d = np.cos(a)[:, None] * er + np.sin(a)[:, None] * ez
        n = -np.sin(a)[:, None] * er + np.cos(a)[:, None] * ez
        out.append(np.stack([d, el, np.cross(d, el)], 2))
    return out, er, el


# ---------------- gripper (in the gripper frame: x to tips, y, z = -c)
# fitted green-strip tips: fixed finger, and the moving finger hinge model
FIXED_STRIP = np.array([-0.0048162538, 0.0060011036, 0.0077962088])
_piv = np.array([-0.0449757085, 0.2089524752, -0.0174101559])
_phi = 3.1181361345
_ax = np.array([0.0, np.cos(_phi), -np.sin(_phi)])
_v = np.array([0.0356827581, -0.2036251769, 0.0109135867])
JAW_K = -0.0124037036         # rad of jaw rotation (about JAW_AXIS) per unit of the recorded gripper value
# move the pivot along the axis so it sits in the finger plane
_s = (0.0055 - _piv[1]) / _ax[1]
JAW_PIVOT = _piv + _s * _ax
JAW_V = _v - _s * _ax + 0 * _ax
JAW_AXIS = _ax


def rotmat(axis, th):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def moving_strip(g):
    return JAW_PIVOT + rotmat(JAW_AXIS, JAW_K * g) @ JAW_V
