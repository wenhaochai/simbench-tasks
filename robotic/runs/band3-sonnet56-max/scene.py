"""The fitted static scene: camera, SO-101 kinematics and shapes, board, pegs, table."""
import json, os
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, 'scene.json')))


class Camera:
    def __init__(self, f, R, t, k1=0.0, cx=320.0, cy=240.0, size=(640, 480)):
        self.f, self.R, self.t, self.k1, self.c, self.size = f, np.asarray(R, float), np.asarray(t, float), k1, np.array([cx, cy]), size

    def centre(self):
        return -self.R.T @ self.t

    def project(self, X):
        """world (n,3) -> (n,3): pixel x, pixel y, depth"""
        Xc = X @ self.R.T + self.t
        z = Xc[:, 2]
        xy = Xc[:, :2] / np.maximum(z, 1e-6)[:, None]
        r2 = (xy ** 2).sum(1)
        uv = self.f * xy * (1 + self.k1 * np.minimum(r2, 0.9))[:, None] + self.c
        return np.c_[uv, z]

    def rays(self, uv):
        """world ray directions (unit camera depth) through pixels"""
        uv = np.atleast_2d(uv).astype(float)
        xyd = (uv - self.c) / self.f
        xy = xyd.copy()
        for _ in range(10):
            r2 = np.minimum((xy ** 2).sum(1, keepdims=True), 0.9)
            xy = xyd / (1 + self.k1 * r2)
        return np.c_[xy, np.ones(len(uv))] @ self.R


_c = S['camera']
CAM = Camera(_c['f'], cv2.Rodrigues(np.array(_c['rvec']))[0], _c['tvec'], _c['k1'], _c['cx'], _c['cy'])


# ---------------------------------------------------------------- kinematics (public SO-101 model)
def _T(xyz, rpy):
    cr, sr, cp, sp, cy, sy = np.cos(rpy[0]), np.sin(rpy[0]), np.cos(rpy[1]), np.sin(rpy[1]), np.cos(rpy[2]), np.sin(rpy[2])
    M = np.eye(4)
    M[:3, :3] = (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
                 @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))
    M[:3, 3] = xyz
    return M


CHAIN = [_T(*a) for a in [([0.0388353, 0, 0.0624], [np.pi, 0, -np.pi]),
                          ([-0.0303992, -0.0182778, -0.0542], [-np.pi / 2, -np.pi / 2, 0]),
                          ([-0.11257, -0.028, 0], [0, 0, np.pi / 2]),
                          ([-0.1349, 0.0052, 0], [0, 0, -np.pi / 2]),
                          ([0, -0.0611, 0.0181], [np.pi / 2, 0.0486795, np.pi])]]
JAW = _T([0.0202, 0.0188, -0.0234], [np.pi / 2, 0, 0])
NLINK = 7  # base, shoulder, upper arm, lower arm, wrist, gripper, moving jaw


def _rz(a):
    M = np.zeros((len(a), 4, 4))
    M[:, 0, 0] = M[:, 1, 1] = np.cos(a)
    M[:, 0, 1] = -np.sin(a); M[:, 1, 0] = np.sin(a)
    M[:, 2, 2] = M[:, 3, 3] = 1
    return M


def jaw_angle(gripper):
    return np.deg2rad(S['grip0_deg'] + S['grip_deg_per_unit'] * np.asarray(gripper, float))


def link_mats(joints, gripper):
    """joints (n,5) deg as recorded, gripper (n,) -> (n, NLINK, 4, 4), calibration offsets applied"""
    q = np.deg2rad(np.atleast_2d(joints) + np.array(S['joint_offset_deg']))
    n = len(q)
    out = np.zeros((n, NLINK, 4, 4))
    M = np.broadcast_to(np.eye(4), (n, 4, 4))
    out[:, 0] = M
    for k in range(5):
        M = M @ CHAIN[k] @ _rz(q[:, k])
        out[:, k + 1] = M
    out[:, 6] = M @ JAW @ _rz(jaw_angle(np.atleast_1d(gripper)))
    return out


def sample_motion(joints, gripper, times):
    """cubic (Catmull-Rom) interpolation of the recording at fractional frame indices"""
    a = np.c_[joints, gripper].astype(float)
    n = len(a)
    s = np.clip(times, 0, n - 1)
    i = np.minimum(np.floor(s).astype(int), max(n - 2, 0))
    u = (s - i)[:, None]
    at = lambda k: a[np.clip(k, 0, n - 1)]
    p0, p1, p2, p3 = at(i - 1), at(i), at(i + 1), at(i + 2)
    m1, m2 = (p2 - p0) / 2, (p3 - p1) / 2
    d = p2 - p1
    # monotone limiter: no overshoot when the arm stops
    for m in (m1, m2):
        m[m * d <= 0] = 0
        np.copyto(m, np.sign(m) * np.minimum(np.abs(m), 3 * np.abs(d)))
    u2, u3 = u * u, u * u * u
    r = (2 * u3 - 3 * u2 + 1) * p1 + (u3 - 2 * u2 + u) * m1 + (-2 * u3 + 3 * u2) * p2 + (u3 - u2) * m2
    return r[:, :5], r[:, 5]


# ---------------------------------------------------------------- shapes
SIGNS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
FACES = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
TRIS = np.array([t for f in FACES for t in ((f[0], f[1], f[2]), (f[0], f[2], f[3]))])


def box_verts(q):
    q = np.asarray(q, float)
    v = SIGNS * q[3:6]
    low = SIGNS[:, 2] < 0
    v[low, 0] *= q[9]; v[low, 1] *= q[10]
    return v @ cv2.Rodrigues(q[6:9])[0].T + q[:3]


def planes_of(v):
    """(6,4) outward planes n.x = d of a hexahedron with vertices in SIGNS order"""
    c = v.mean(0)
    out = np.zeros((6, 4))
    for k, f in enumerate(FACES):
        p = v[f]
        n = np.cross(p[2] - p[0], p[3] - p[1])
        n /= np.linalg.norm(n) + 1e-15
        m = p.mean(0)
        if n @ (m - c) < 0:
            n = -n
        out[k, :3] = n; out[k, 3] = n @ m
    return out


PARTS = [(p['name'], p['link'], box_verts(p['box'])) for p in S['parts']]


def finger_colliders(P):
    """Contact shapes of the two jaws (inner faces matter): vertices in link frames."""
    fx, gap, zt_, zb = P['finger_x'], P['finger_gap'], P['finger_tip_z'], -0.048

    def hexa(x0b, x1b, x0t, x1t, yb, yt):
        v = np.zeros((8, 3))
        for i, (sx, sy, sz) in enumerate(SIGNS):
            x0, x1, y = (x0t, x1t, yt) if sz < 0 else (x0b, x1b, yb)
            v[i] = (x0 if sx < 0 else x1, -0.001 + ((y[0] if sy < 0 else y[1]) + 0.001) * P['finger_w'], zt_ if sz < 0 else zb)
        return v

    fixed = hexa(fx - 0.018, fx, fx - 0.008, fx, (-0.011, 0.009), (-0.008, 0.004))
    closed = hexa(fx + gap + 0.003, fx + gap + 0.017, fx + gap, fx + gap + 0.008, (-0.011, 0.009), (-0.008, 0.004))
    # the moving jaw is drawn closed (gripper reading 1.3) and carried back into its own frame
    Mj = JAW @ _rz(np.atleast_1d(jaw_angle(1.3)))[0]
    mov = (closed - Mj[:3, 3]) @ Mj[:3, :3]
    return [('fixfinger', 5, fixed), ('movfinger', 6, mov)]


COLLIDE_BOXES = ('flange', 'servo', 'fixbase', 'camplate', 'camarm', 'yoke', 'movbase',
                 'wrist', 'wrist2', 'lower', 'lowerend', 'lowerbeg')


def colliders(P):
    skip = () if P.get('camera_collides', 1) else ('camplate', 'camarm')
    shapes = [p for p in PARTS if p[0] in COLLIDE_BOXES and p[0] not in skip] + finger_colliders(P)
    planes = np.array([planes_of(v) for _, _, v in shapes])
    bsph = np.array([np.r_[v.mean(0), np.linalg.norm(v - v.mean(0), axis=1).max()] for _, _, v in shapes])
    links = np.array([l for _, l, _ in shapes], np.int32)
    finger = np.array([{'fixfinger': 1, 'movfinger': 2}.get(n, 0) for n, _, _ in shapes], np.int32)
    return planes, bsph, links, finger


# ---------------------------------------------------------------- board and pegs
AXIS = np.array(S['board_normal'], float); AXIS /= np.linalg.norm(AXIS)   # from the arm towards the board
PEG_BASE = np.array(S['peg_base'], float)


def pegs(P):
    """peg bases on the board and the board's offset, with the fitted depth and height corrections"""
    return PEG_BASE + P['peg_dx'] * AXIS + np.array([0.0, 0.0, P['peg_dz']]), S['board_off'] + P['peg_dx']
