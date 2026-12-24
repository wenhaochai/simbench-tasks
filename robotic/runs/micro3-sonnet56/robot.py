"""Robot geometry: from robot.npz to capsules in the world frame (camera at the origin, X right, Y away from the camera, Z up)."""
import json, os
import numpy as np
from scipy.spatial.transform import Rotation

P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'params.json')))
F = P['f']
_s, _c = np.sin(P['pitch']), np.cos(P['pitch'])
RWC = np.array([[1, 0, 0], [0, -_s, -_c], [0, _c, -_s]])   # world -> camera
SIDES = ('left', 'right')
DARK, SILVER, BROWN, GREY = (28, 26, 26), (190, 188, 185), (25, 30, 75), (165, 163, 160)   # BGR


def fk(x, q):
    """Arm chain fitted to (joints, hand pose): 7 revolute joints. Returns the joint origins and axes."""
    R, p, O, A = np.eye(3), np.zeros(3), [], []
    for i in range(7):
        rv, t = x[6 * i:6 * i + 3], x[6 * i + 3:6 * i + 6]
        p = p + R @ t
        R = R @ Rotation.from_rotvec(rv).as_matrix()
        O.append(p)
        A.append(R[:, 2])
        c, s = np.cos(q[i]), np.sin(q[i])
        R = R @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return O, A


def _meet(o1, d1, o2, d2):
    n = np.cross(d1, d2)
    if np.linalg.norm(n) < 1e-6:
        return o1
    c = np.linalg.solve(np.stack([d1, -d2, n], 1), o2 - o1)
    return (o1 + c[0] * d1 + o2 + c[1] * d2) / 2


def to_world(side, p):
    a = P['arms'][side]
    return (np.asarray(p) @ np.array(a['R']).T + np.array(a['t'])) @ RWC


def capsules(rob, i, side):
    """List of (name, p0, p1, radius, colour), world frame, for frame i (i may be an already interpolated row)."""
    a = P['arms'][side]
    s = 1 if side == 'left' else -1
    hand = rob['hand_' + side][i]
    R = Rotation.from_rotvec(rob['hand_rot_' + side][i]).as_matrix()
    grip = np.clip(rob['gripper_' + side][i] / 1000.0, 0, 1)
    tool = np.array(a['tool'])
    L = tool[2]

    def H(x, y, z):
        return to_world(side, hand + R @ np.array([tool[0] * max(z, 0) / L + x, tool[1] * max(z, 0) / L + y, z]))

    out = []
    for k, sg in (('a', 1), ('b', -1)):          # two fingers, spread along the hand x axis
        tip = 0.007 + 0.033 * grip
        base = 0.014 + 0.014 * grip
        out.append(('finger' + k, H(sg * base, 0, L - 0.055), H(sg * tip, 0, L - 0.008), 0.0085, DARK))
    out += [
        ('knuckle', H(-0.014 - 0.012 * grip, 0, L - 0.063), H(0.014 + 0.012 * grip, 0, L - 0.063), 0.017, DARK),
        ('palm', H(0, 0, 0.025), H(0, 0, L - 0.07), 0.033, DARK),
        ('flange', H(-0.022, 0, L - 0.085), H(0.022, 0, L - 0.085), 0.022, DARK),
        ('wrist', H(0, 0, -0.055), H(0, 0, 0.012), 0.034, SILVER),
        ('bracket', H(0, s * 0.035, -0.025), H(0, s * 0.092, -0.002), 0.015, GREY),
        ('wcam', H(-0.008, s * 0.105, -0.004), H(-0.008, s * 0.105, 0.040), 0.022, GREY),
        ('wcam2', H(0.008, s * 0.105, -0.004), H(0.008, s * 0.105, 0.040), 0.022, GREY),
    ]
    O, A = fk(np.array(a['kin']), rob['joints_' + side][i])
    sh = to_world(side, _meet(O[0], A[0], O[1], A[1]))
    el = to_world(side, _meet(O[2], A[2], O[3], A[3]))
    wr = to_world(side, _meet(O[4], A[4], O[5], A[5]))
    ax = to_world(side, _meet(O[4], A[4], O[5], A[5]) + 0.04 * A[5]) - wr
    out += [
        ('wjoint', H(0, 0, -0.055), wr, 0.036, BROWN),
        ('wmotor', wr - ax, wr + ax, 0.033, BROWN),
        ('forearm', wr, el, 0.043, BROWN),
        ('upper', el, sh, 0.048, BROWN),
    ]
    return out


def project(W):
    q = np.atleast_2d(W) @ RWC.T
    return F * q[:, :2] / q[:, 2:] + [320, 240], q[:, 2]


def capsule_mask(img, p0, p1, r, value):
    import cv2
    a, b = p0 @ RWC.T, p1 @ RWC.T
    if a[2] < 0.06 and b[2] < 0.06:
        return
    if a[2] < 0.06 or b[2] < 0.06:          # clip at the near plane
        t = (0.06 - a[2]) / (b[2] - a[2])
        m = a + t * (b - a)
        a, b = (m, b) if a[2] < 0.06 else (a, m)
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    circ = np.c_[np.cos(ang), np.sin(ang)]
    pts = np.concatenate([F * c[:2] / c[2] + [320, 240] + circ * F * r / c[2] for c in (a, b)])
    pts = np.clip(pts, -3000, 3000)
    hull = cv2.convexHull((pts * 16).astype(np.int32))
    cv2.fillConvexPoly(img, hull, value, 8, 4)


def silhouette(rob, i):
    m = np.zeros((480, 640), np.uint8)
    for side in SIDES:
        for _, p0, p1, r, _c in capsules(rob, i, side):
            capsule_mask(m, p0, p1, r, 1)
    return m > 0
