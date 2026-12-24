"""Scene model: camera, arm kinematics, robot shape, foam piece shape.

World frame: origin on the floor under the camera, x to the right in the image,
y away from the camera, z up.  z = 0 is the plane of the two arm bases.
All numbers here were fitted once to the three example videos (see NOTES.md).
"""
from functools import lru_cache

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rot

# ---------------------------------------------------------------- camera
CAM = dict(
    f=417.92, cx=315.61, cy=243.49, k1=-0.03413,
    R=np.array([[0.999774, -0.009321, -0.019105],
                [-0.016637, -0.902548, -0.430267],
                [-0.013233, 0.430487, -0.9025]]),
    C=np.array([0.0, 0.0, 1.0572]))


def project(P, cam=CAM):
    """world points (...,3) -> pixels (...,2) and depth (...)"""
    Xc = (P - cam['C']) @ cam['R'].T
    n = Xc[..., :2] / Xc[..., 2:]
    n = n * (1 + cam['k1'] * (n ** 2).sum(-1, keepdims=True))
    return cam['f'] * n + [cam['cx'], cam['cy']], Xc[..., 2]


def backproject(uv, z, cam=CAM):
    """pixel -> world point on the horizontal plane at height z"""
    uv = np.asarray(uv, float)
    n = (uv - [cam['cx'], cam['cy']]) / cam['f']
    m = n.copy()
    for _ in range(4):
        m = n / (1 + cam['k1'] * (m ** 2).sum(-1, keepdims=True))
    d = np.concatenate([m, np.ones(m.shape[:-1] + (1,))], -1) @ cam['R']
    s = (z - cam['C'][2]) / d[..., 2]
    return cam['C'] + s[..., None] * d


# ---------------------------------------------------------------- robot
# status lights on the right wrist (link 6, zero pose, relative to the hand point)
LEDS = np.array([[-0.181, 0.025, 0.077], [-0.132, 0.021, -0.003], [-0.189, 0.024, 0.000]])
BASE = {'left': (np.array([-0.4458, 0.3279, 0.0]), -0.0464),
        'right': (np.array([0.4492, 0.3243, 0.0]), 3.1661)}
CAM_OFFSET = {'left': np.array([-0.0864, -0.0747, 0.0158]),
              'right': np.array([-0.0824, 0.0660, -0.0061])}
# joint axes and a point on each, at zero angles, in the arm base frame
# (fitted to the recorded joints -> hand data, error < 1e-5 m)
AXES = np.array([(0, 0, 1), (0, 1, 0), (0, -1, 0), (0, -1, 0), (0, 0, -1), (1, 0, 0)], float)
PTS = np.array([(0, 0, 0.057), (0.02, 0, 0.1035), (-0.244, 0, 0.1035),
                (0.001, 0, 0.1635), (0.06875, 0, 0.1635), (0.08, 0, 0.1635)], float)
HAND0 = np.array([0.25376, 0, 0.1635])


def link_poses(q):
    """q (6,) -> [(R,t)] for links 0..6: a zero-pose point x moves to R x + t"""
    T, t = np.eye(3), np.zeros(3)
    out = [(T, t)]
    for i in range(6):
        Ri = Rot.from_rotvec(AXES[i] * q[i]).as_matrix()
        t = t + T @ (PTS[i] - Ri @ PTS[i])
        T = T @ Ri
        out.append((T, t))
    return out


def base_pose(side, contact=None):
    """position and heading of an arm base.  `contact` (the fitted parameters)
    gives the base as the contact model has it, without it the camera fit."""
    pos, yaw = BASE[side]
    if contact is not None:
        pos = pos + np.array(contact['dbase_' + side])
        yaw = yaw + contact['dyaw_' + side]
    return pos, yaw


def base_matrix(side, contact=None):
    pos, yaw = base_pose(side, contact)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), pos


def box_verts(cx, cy, cz, hx, hy, hz):
    return np.array([[cx + sx * hx, cy + sy * hy, cz + sz * hz]
                     for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)


def bar_verts(p0, p1, hy, hz):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    d = p1 - p0
    d /= np.linalg.norm(d)
    y = np.array([0, 1.0, 0])
    z = np.cross(d, y)
    z /= np.linalg.norm(z)
    return np.array([p + sy * hy * y + sz * hz * z for p in (p0, p1) for sy in (-1, 1) for sz in (-1, 1)])


def cyl_verts(c, axis, r, h, n=12):
    a = np.array(axis, float)
    a /= np.linalg.norm(a)
    u = np.cross(a, [0, 0, 1] if abs(a[2]) < 0.9 else [1, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    return np.array([np.array(c) + s * h * a + r * (np.cos(t) * u + np.sin(t) * v)
                     for s in (-1, 1) for t in np.arange(n) * 2 * np.pi / n])


def finger_verts(sign, opening, tip_dz=0.0, hz_scale=1.0, width=0.0):
    """one finger as a wedge ending at the hand point"""
    o = opening / 2
    pts = []
    for x, y0, y1, hz in ((-0.062, 0.004, 0.024 + width, 0.012),
                          (-0.040, 0.002, 0.020 + width, 0.011),
                          (0.0, 0.001, 0.0045 + width / 3, 0.004)):
        for y in (y0, y1):
            for z in (-hz * hz_scale, hz * hz_scale):
                pts.append([HAND0[0] + x, HAND0[1] + sign * (y + o), HAND0[2] + z + tip_dz])
    return np.array(pts)


def finger_shape(V, contact):
    """a finger as the contact model has it: fitted width, thickness, height and length"""
    V = V.copy()
    V[:, 1] = HAND0[1] + (V[:, 1] - HAND0[1]) * contact.get('finger_wy', 1.0)
    V[:, 2] = HAND0[2] + (V[:, 2] - HAND0[2]) * contact['finger_hz'] + contact['finger_dz']
    tip = V[:, 0].max()
    V[V[:, 0] > tip - 1e-6, 0] += contact['finger_len']
    return V


@lru_cache(maxsize=None)
def robot_parts(side, opening):
    """[(link, vertices at zero pose in the base frame, colour BGR, collides)]
    (cached: do not change the arrays in place)"""
    hx, hy, hz = HAND0
    K, G = (26, 28, 30), (52, 54, 58)
    P = [(0, cyl_verts((0, 0, 0.028), (0, 0, 1), 0.048, 0.028), K, False),
         (1, cyl_verts((0.008, 0, 0.085), (0, 0, 1), 0.036, 0.028), K, False),
         (1, cyl_verts((0.02, 0, 0.1035), (0, 1, 0), 0.033, 0.042), K, True)]
    for s in (-1, 1):
        P.append((2, bar_verts((0.02, s * 0.028, 0.1035), (-0.244, s * 0.028, 0.1035), 0.008, 0.022), K, True))
    P += [(2, bar_verts((0.0, 0, 0.1035), (-0.22, 0, 0.1035), 0.022, 0.012), G, True),
          (3, cyl_verts((-0.244, 0, 0.1035), (0, 1, 0), 0.033, 0.038), K, True),
          (3, bar_verts((-0.244, 0, 0.1035), (-0.215, 0, 0.1635), 0.024, 0.022), K, True),
          (3, bar_verts((-0.22, 0, 0.1635), (-0.02, 0, 0.1635), 0.022, 0.022), K, True),
          (4, cyl_verts((0.001, 0, 0.1635), (0, 1, 0), 0.030, 0.036), K, True),
          (4, bar_verts((0.001, 0, 0.1635), (0.045, 0, 0.1635), 0.028, 0.02), K, True),
          (5, cyl_verts((0.06875, 0, 0.1635), (0, 0, 1), 0.029, 0.036), K, True),
          (6, box_verts(hx - 0.150, 0, hz, 0.026, 0.032, 0.030), K, True),
          (6, box_verts(hx - 0.105, 0, hz, 0.022, 0.043, 0.030), K, True),
          (6, box_verts(hx - 0.073, 0, hz, 0.012, 0.048 + opening / 2, 0.014), G, True)]
    for s in (-1, 1):
        P.append((6, finger_verts(s, opening), K, True))
    cx, cy, cz = HAND0 + CAM_OFFSET[side]
    P.append((6, box_verts(cx, cy, cz, 0.013, 0.022, 0.022), K, True))
    P.append((6, bar_verts((cx - 0.012, cy, cz), (hx - 0.105, np.sign(cy) * 0.035, hz), 0.009, 0.006), G, False))
    return P


# ---------------------------------------------------------------- foam piece
# size fitted for a table 3 cm below the arm bases
FOAM_SIZE = np.array([0.317, 0.310, 0.121])   # across, front-back, thick
FOAM_ZREF = -0.030


def foam_cuboids(W, L, T, inner=(1.0, 1.0, 1.0)):
    """the piece as cuboids (cx,cy,cz,hx,hy,hz) in its own frame, lying flat:
    base plate with two through slots, raised middle, side walls, one end wall,
    and a notch in the left wall.  `inner` scales the three depths one camera
    cannot see well: base plate, raised middle and notch floor."""
    base, plat = 0.052 * T / 0.12 * inner[0], 0.078 * T / 0.12 * inner[1]
    notch_z = 0.045 * T / 0.12 * inner[2]
    plat = min(max(plat, base + 0.004), T)

    def X(px):
        return (px - 45) / 1500 * (W / 0.329) - W / 2

    def Y(py):
        return L / 2 - (py - 45) / 1500 * (L / 0.308)

    def c(x0, x1, y0, y1, z0, z1):
        return ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2 - T / 2,
                (x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2)

    n0, n1 = Y(303), Y(253)
    return [c(-W / 2, X(130), -L / 2, L / 2, 0, notch_z),
            c(X(158), X(415), -L / 2, L / 2, 0, base),
            c(X(440), W / 2, -L / 2, L / 2, 0, base),
            c(X(130), X(158), -L / 2, Y(385), 0, base),
            c(X(130), X(158), Y(303), L / 2, 0, base),
            c(X(415), X(440), -L / 2, Y(385), 0, base),
            c(X(415), X(440), Y(303), L / 2, 0, base),
            c(-W / 2, X(118), -L / 2, n0, notch_z, T),
            c(-W / 2, X(118), n1, L / 2, notch_z, T),
            c(X(470), W / 2, -L / 2, L / 2, base, T),
            c(X(118), X(470), -L / 2, Y(440), base, T),
            c(X(165), X(415), Y(385), Y(45), base, plat)]


def table_scaled(z_table):
    """One camera cannot tell the size of the piece from the table height: a
    lower table means a larger piece.  Returns the size for this table height."""
    s = (CAM['C'][2] - z_table) / (CAM['C'][2] - FOAM_ZREF)
    return FOAM_SIZE * s


# ---------------------------------------------------------------- faces
BOX_FACES = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]


def hull_faces(V):
    """outward-oriented faces of the convex hull of V"""
    if len(V) == 8:
        faces = BOX_FACES
    else:
        h = ConvexHull(V)
        faces = [list(s) for s in h.simplices]
    mid = V.mean(0)
    out = []
    for f in faces:
        a, b, c = V[f[0]], V[f[1]], V[f[2]]
        n = np.cross(b - a, c - a)
        out.append(f if np.dot(n, V[f].mean(0) - mid) > 0 else f[::-1])
    return out
