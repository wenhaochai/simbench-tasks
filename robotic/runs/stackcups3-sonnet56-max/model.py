"""Calibrated constants: arm kinematics, camera, table, cups, hand shapes.

Everything here was fitted once on the three dev recordings (see NOTES.md). Frames: base frame of the
arm (z up, metres). Camera: OpenCV convention."""
import numpy as np
from scipy.spatial.transform import Rotation

# ---------------------------------------------------------------- AgileX Piper, modified DH
_A = np.array([0, 0, 0.28503, -0.02198, 0, 0]) + [0, 0, -0.00006, -0.00005, 0.00020, -0.00001]
_AL = np.array([0, -np.pi / 2, 0, np.pi / 2, -np.pi / 2, np.pi / 2])
_TH = np.array([0, -174.22, -100.78, 0, 0, 0]) * np.pi / 180 + [0, 0.03490, -0.03544, 0, 0.00056, 0]
_D = np.array([0.123, 0, 0, 0.25075, 0, 0.091]) + [-0.00005, -0.00003, 0, 0.00010, 0.00003, -0.00016]


def fk_links(q):
    """q (n,6) -> list of 6 arrays (n,4,4): pose of each joint frame; the last one is the recorded hand pose."""
    q = np.atleast_2d(q)
    n = len(q)
    T = np.tile(np.eye(4), (n, 1, 1))
    out = []
    for i in range(6):
        c, s = np.cos(q[:, i] + _TH[i]), np.sin(q[:, i] + _TH[i])
        ca, sa = np.cos(_AL[i]), np.sin(_AL[i])
        M = np.zeros((n, 4, 4))
        M[:, 0, 0] = c; M[:, 0, 1] = -s; M[:, 0, 3] = _A[i]
        M[:, 1, 0] = s * ca; M[:, 1, 1] = c * ca; M[:, 1, 2] = -sa; M[:, 1, 3] = -sa * _D[i]
        M[:, 2, 0] = s * sa; M[:, 2, 1] = c * sa; M[:, 2, 2] = ca; M[:, 2, 3] = ca * _D[i]
        M[:, 3, 3] = 1
        T = T @ M
        out.append(T)
    return out


# ---------------------------------------------------------------- camera (fitted to the wrist-camera screws)
CAM = dict(
    fx=605.777, fy=608.721, cx=328.035, cy=217.668, k1=0.10098, k2=-0.03210,
    pos=np.array([0.58919, -0.00686, 0.58235]),
    R=np.array([[9.3758e-04, 9.99955501e-01, 9.3871e-03],
                [9.01950278e-01, 3.2081e-03, -4.31827981e-01],
                [-4.31838879e-01, 8.8716e-03, -9.01907134e-01]]),
)
W, H = 640, 480
TAU = -0.0043          # robot time = video time + TAU


class Camera:
    """Pinhole + two radial terms. R: world -> camera rows (right, down, forward)."""

    def __init__(self, R=None, pos=None, fx=None, fy=None, cx=None, cy=None, k1=None, k2=None):
        g = lambda v, k: CAM[k] if v is None else v
        U, _, Vt = np.linalg.svd(g(R, 'R'))
        self.R = U @ Vt
        self.pos = np.asarray(g(pos, 'pos'), float)
        self.fx, self.fy, self.cx, self.cy = g(fx, 'fx'), g(fy, 'fy'), g(cx, 'cx'), g(cy, 'cy')
        self.k1, self.k2 = g(k1, 'k1'), g(k2, 'k2')

    def project(self, X):
        """world (...,3) -> (...,3): u, v, depth"""
        Pc = (np.asarray(X) - self.pos) @ self.R.T
        z = Pc[..., 2]
        zs = np.where(z > 1e-3, z, 1e-3)
        x, y = Pc[..., 0] / zs, Pc[..., 1] / zs
        r2 = np.minimum(x * x + y * y, 2.0)
        g = 1 + self.k1 * r2 + self.k2 * r2 * r2
        return np.stack([self.fx * x * g + self.cx, self.fy * y * g + self.cy, z], -1)

    def rays(self, uv):
        """pixels (n,2) -> ray directions in the world (n,3), origin self.pos"""
        uv = np.atleast_2d(uv)
        xd, yd = (uv[:, 0] - self.cx) / self.fx, (uv[:, 1] - self.cy) / self.fy
        x, y = xd.copy(), yd.copy()
        for _ in range(12):
            r2 = np.minimum(x * x + y * y, 2.0)
            g = 1 + self.k1 * r2 + self.k2 * r2 * r2
            x, y = xd / g, yd / g
        return np.c_[x, y, np.ones(len(x))] @ self.R

    def hit_z(self, uv, z):
        d = self.rays(uv)
        t = (z - self.pos[2]) / d[:, 2]
        return self.pos + d * t[:, None]


# ---------------------------------------------------------------- table and cups
Z_TABLE = -0.010
CUP_RB, CUP_RT, CUP_H = 0.04384, 0.02950, 0.1060       # mouth (bottom) radius, closed-end radius, height


def cup_shell_inertia(rb, rt, h, lip=0.15):
    """Thin shell: side wall, closed end, and a rolled lip at the mouth holding a fraction `lip` of the mass.
    Returns COM height above the mouth and Ixx, Izz per unit mass."""
    zs = (np.arange(400) + 0.5) / 400 * h
    r = rb + (rt - rb) * zs / h
    wall = r * np.hypot(h, rb - rt) / 400 * 2 * np.pi
    end = np.pi * rt ** 2
    area = np.r_[wall, end]
    z = np.r_[zs, h]
    ring_r2 = np.r_[r ** 2, rt ** 2 / 2]
    m = area / area.sum() * (1 - lip)
    m = np.r_[m, lip]; z = np.r_[z, 0.0]; ring_r2 = np.r_[ring_r2, rb ** 2]
    zc = (m * z).sum()
    Izz = (m * ring_r2).sum()
    Ixx = (m * (ring_r2 / 2 + (z - zc) ** 2)).sum()
    return zc, Ixx, Izz


def cup_points(rb=CUP_RB, rt=CUP_RT, h=CUP_H):
    """Contact sample points on the cup surface, cup frame (origin at mouth centre)."""
    pts = []

    def ring(r, z, n, ph=0.0):
        a = np.linspace(0, 2 * np.pi, n, endpoint=False) + ph
        pts.append(np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)])

    eps = 2e-5  # strictly inside the cone at both ends
    ring(rb - eps, eps, 48)
    ring(rt - eps, h - eps, 36)
    ring(rt * 0.66, h - eps, 18, 0.05)
    ring(rt * 0.33, h - eps, 9, 0.1)
    ring(0.0, h - eps, 1)
    for i, f in enumerate((0.12, 0.3, 0.45, 0.6, 0.75, 0.88)):
        ring(rb + (rt - rb) * f - eps, h * f, 32, 0.1 * i)
    return np.vstack(pts)


def cup_outline3d(pos, R, rb=CUP_RB, rt=CUP_RT, h=CUP_H, n=40):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c = np.c_[np.cos(a), np.sin(a), np.zeros(n)]
    p = np.r_[c * [rb, rb, 0], c * [rt, rt, 0] + [0, 0, h]]
    return p @ R.T + pos


# ---------------------------------------------------------------- hand (frame: recorded hand pose, z = finger direction)
FINGER_TIP_Z = 0.1390
FINGER_X = -0.0119        # centre of the finger pads
FINGER_YC = -0.0058       # centre between the fingers


def hull_planes(poly_yz, x0, x1):
    """Convex prism: polygon in (y,z), extruded over x. Returns planes (n,d), inside where n.p < d."""
    pl = [[-1, 0, 0, -x0], [1, 0, 0, x1]]
    P = np.asarray(poly_yz, float)
    c = P.mean(0)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        e = b - a
        n = np.array([e[1], -e[0]]) / np.linalg.norm(e)
        if n @ (c - a) > 0:
            n = -n
        pl.append([0, n[0], n[1], n @ a])
    return np.array(pl, float)


def box_planes(lo, hi):
    pl = []
    for i in range(3):
        n = np.zeros(3); n[i] = 1
        pl.append(np.r_[n, hi[i]])
        pl.append(np.r_[-n, -lo[i]])
    return np.array(pl)


def box_points(lo, hi, step=0.012):
    lo, hi = np.array(lo, float), np.array(hi, float)
    ax = [np.linspace(lo[i], hi[i], max(2, int((hi[i] - lo[i]) / step) + 1)) for i in range(3)]
    g = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
    surf = ((np.abs(g - lo) < 1e-9) | (np.abs(g - hi) < 1e-9)).any(1)
    return g[surf]


def finger_shape(sign, P):
    """Finger on side `sign` (+1 / -1 in hand y), in a frame whose y=0 is the inner pad face."""
    zt, zb = P['tip_z'], P['tip_z'] - 0.070
    wt, wb = P['finger_wt'], P['finger_wb']
    poly = [(0.0, zb), (0.0, zt), (sign * wt, zt), (sign * wb, zb)]
    x0, x1 = FINGER_X - P['finger_wx'] / 2, FINGER_X + P['finger_wx'] / 2
    planes = hull_planes(poly, x0, x1)
    pts = []
    for z in np.linspace(zb + 0.004, zt, 14):
        for x in np.linspace(x0, x1, 5):
            pts.append((x, 0.0, z))                                   # pad
    for f in np.linspace(0, 1, 6):
        for x in (x0, (x0 + x1) / 2, x1):
            pts.append((x, sign * (wt + (wb - wt) * f), zt + (zb - zt) * f))   # outer face
    for x in (x0, x1):
        pts.append((x, sign * wt / 2, zt))
    return planes, np.array(pts)


RAIL = ((-0.022, FINGER_YC - 0.076, 0.055), (0.016, FINGER_YC + 0.076, 0.073))
HOUSING = ((-0.045, FINGER_YC - 0.040, -0.005), (0.028, FINGER_YC + 0.040, 0.062))
CAMBOX = ((-0.087, -0.078, -0.006), (-0.056, 0.008, 0.043))


def rot_from_q(q):
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
