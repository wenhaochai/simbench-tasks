"""Constants fitted on the three dev videos, and triangle meshes of everything in the scene.
World = base frame of the arm (z up). A mesh is (V (n,3), F (m,3), C (m,3) BGR)."""
import numpy as np


def rodrigues(r):
    a = np.linalg.norm(r)
    if a < 1e-12:
        return np.eye(3)
    k = r / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def rotz(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


# ---------------- recorded camera (pinhole, pixel centres at integers) ----------------
CAMERA = dict(f=362.599, R=rodrigues(np.array([2.4000716, -0.8724368, 0.1759328])),
              t=np.array([0.3230905, -0.5570099, 1.1873093]), cx=320.0, cy=180.0, size=(360, 640))

# ---------------- video frame i shows the robot at time t[i] + LAG + PHASE[i % 4] ----------------
LAG = -0.22207
PHASE = np.array([-0.03652, 0.04479, -0.00423, -0.00404])

# ---------------- gripper, in the flange frame (x = closing axis, z = out of the flange) --------
X0 = 0.0018                  # centre of the closing axis
FINGER = dict(z0=0.127, u0=0.0466, u1=0.0326, u2=0.0049, zm=0.1951, w=0.0165, tip=0.2348)
MOUNT = [(0.0, 0.104), (0.043, 0.104), (0.043, 0.152), (0.035, 0.1605), (0.028, 0.158), (0.0, 0.126)]
MOUNT_W = 0.0326
SCREWS = [(0.0341, 0.1180), (0.0060, 0.1175), (0.0349, 0.1514)]   # (u, z) on the front face

# ---------------- table, mug, mug tree ----------------
ZT = 0.01234                 # top of the foam mat
MUG = dict(Rt=0.04248, Rb=0.03943, H=0.08924, D=0.0264, z1=0.8607, z2=0.5206, z3=0.1754,
           th=0.006, w=0.0247, wall=0.003, floor=0.006)
TREE = dict(s=0.0750, hb=0.0170, rp=0.0130, rpeg=0.0057, hpost=0.36, peg_dx=[0.0, -0.0035, 0.0, 0.0],
            pegs=[(0.2978, -3.2440, 0.3408, 0.1002), (0.2010, -1.5170, 0.2400, 0.0990),
                  (0.1441, -0.0652, 0.3408, 0.1002), (0.1398, -3.2649, 0.3408, 0.1002)])   # z, azimuth, elevation, length

# colours (BGR)
C_MUG = (92, 204, 150)
C_WOOD = (135, 190, 232)
C_PEG = (160, 205, 238)
C_ORANGE = (30, 115, 232)
C_WHITE = (228, 232, 235)
C_BLACK = (62, 60, 60)
C_SILVER = (170, 170, 172)
C_GREY = (115, 112, 110)
C_CAP = (222, 196, 150)
C_GREEN = (85, 150, 70)


# ====================== mesh primitives ======================
def merge(meshes):
    V, F, C, n = [], [], [], 0
    for v, f, c in meshes:
        V.append(v)
        F.append(f + n)
        C.append(c)
        n += len(v)
    return np.vstack(V), np.vstack(F), np.vstack(C)


def _mesh(V, faces, color):
    F = []
    for q in faces:
        for i in range(1, len(q) - 1):
            F.append((q[0], q[i], q[i + 1]))
    F = np.array(F)
    return np.asarray(V, float), F, np.tile(np.array(color, float), (len(F), 1))


def box(c, h, color, R=np.eye(3)):
    s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    V = np.asarray(c) + (s * h) @ R.T
    faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    return _mesh(V, faces, color)


_CYL_FACES = {}


def cylinder(p0, p1, r, color, n=20, r1=None):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    r1 = r if r1 is None else r1
    d = p1 - p0
    d /= np.linalg.norm(d)
    a = np.cross(d, [0, 0, 1] if abs(d[2]) < 0.9 else [1, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(d, a)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.outer(np.cos(th), a) + np.outer(np.sin(th), b)
    V = np.vstack([p0 + r * ring, p1 + r1 * ring])
    if n not in _CYL_FACES:
        faces = [[i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)]
        faces += [list(range(n))[::-1], list(range(n, 2 * n))]
        _CYL_FACES[n] = _mesh(V, faces, color)[1]
    F = _CYL_FACES[n]
    return V, F, np.tile(np.array(color, float), (len(F), 1))


def prism(profile, y0, y1, color, sx=1.0, x0=0.0):
    """convex polygon in (u,z), mapped to x = x0 + sx*u, extruded along y"""
    n = len(profile)
    V = [(x0 + sx * u, y0, z) for u, z in profile] + [(x0 + sx * u, y1, z) for u, z in profile]
    faces = [[i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)]
    faces += [list(range(n))[::-1], list(range(n, 2 * n))]
    return _mesh(V, faces, color)


# ====================== mug ======================
def handle_bars(p=MUG):
    """bars of the handle in the (x,z) plane of the handle: (centre, half sizes, rotation)"""
    Rt, Rb, H, D, th, w = p['Rt'], p['Rb'], p['H'], p['D'], p['th'], p['w']
    R = lambda z: Rb + (Rt - Rb) * z / H
    z1, z2, z3 = p['z1'] * H, p['z2'] * H, p['z3'] * H
    xo = R(z1) + D - th / 2
    spine = [(xo, z1), (xo, z2), (R(z3) + 0.62 * D, z3 + 0.35 * (z2 - z3)),
             (R(z3) + 0.30 * D, z3 + 0.08 * (z2 - z3)), (R(z3) - 0.002, z3)]
    segs = [((R(z1) - 0.002, z1), (xo + th / 2, z1)), ((R(z2) - 0.002, z2), (xo, z2))]
    segs += list(zip(spine[:-1], spine[1:]))
    out = []
    for a, b in segs:
        a = np.array([a[0], 0, a[1]])
        b = np.array([b[0], 0, b[1]])
        d = b - a
        L = np.linalg.norm(d)
        d /= L
        n = np.array([-d[2], 0, d[0]])
        out.append(((a + b) / 2, np.array([L / 2 + th * 0.25, w / 2, th / 2]), np.c_[d, [0, 1, 0], n]))
    return out


def mug_mesh(p=MUG, n=40, color=C_MUG):
    """origin at the centre of the bottom, z up, handle along +x"""
    Rt, Rb, H, wall, floor = p['Rt'], p['Rb'], p['H'], p['wall'], p['floor']
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = lambda r, z: np.c_[r * np.cos(th), r * np.sin(th), np.full(n, z)]
    V = np.vstack([ring(Rb, 0), ring(Rt, H), ring(Rt - wall, H), ring(Rb - wall, floor)])
    band = lambda a, b: [[a * n + i, a * n + (i + 1) % n, b * n + (i + 1) % n, b * n + i] for i in range(n)]
    faces = band(0, 1) + band(1, 2) + band(2, 3)
    faces += [list(range(n))[::-1], [3 * n + i for i in range(n)]]
    parts = [_mesh(V, faces, color)]
    parts += [box(c, h, color, R) for c, h, R in handle_bars(p)]
    return merge(parts)


# ====================== mug tree ======================
def tree_peg(k, t=TREE):
    """axis end points of peg k in the tree frame (origin on the table under the post)"""
    z, az, el, length = t['pegs'][k]
    d = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
    a = np.array([t['peg_dx'][k], 0, z])
    return a, a + d * length


def tree_mesh(t=TREE):
    s, hb, rp = t['s'], t['hb'], t['rp']
    parts = [box((0, 0, hb / 2), (s, s, hb / 2), C_WOOD),
             box((0, 0, hb + t['hpost'] / 2), (rp, rp, t['hpost'] / 2), C_WOOD)]
    for k in range(len(t['pegs'])):
        a, b = tree_peg(k, t)
        parts.append(cylinder(a, b, t['rpeg'], C_PEG, n=14))
    return merge(parts)


# ====================== gripper ======================
def finger_mesh(sx):
    """finger of side sx (+1 / -1) with its inner face at x = 0; the slide joint moves it along x"""
    F = FINGER
    w = F['w'] / 2
    upper = [(0, F['z0']), (F['u0'], F['z0']), (F['u1'], F['zm']), (0, F['zm'])]
    lower = [(0, F['zm']), (F['u1'], F['zm']), (F['u2'], F['tip']), (0, F['tip'])]
    parts = [prism(upper, -w, w, C_ORANGE, sx), prism(lower, -w, w, C_ORANGE, sx),
             prism(MOUNT, -MOUNT_W / 2, MOUNT_W / 2, C_WHITE, sx)]
    for u, z in SCREWS:
        parts.append(cylinder((sx * u, -MOUNT_W / 2 - 0.0012, z), (sx * u, -MOUNT_W / 2, z), 0.0026, C_BLACK, n=8))
    return merge(parts)


def body_mesh():
    """gripper body and wrist adapter, in the flange frame"""
    parts = [cylinder((0, 0, 0.0), (0, 0, 0.022), 0.0455, C_SILVER, n=28),
             cylinder((0, 0, 0.022), (0, 0, 0.040), 0.040, C_BLACK, n=28),
             box((0.0, 0.0, 0.0725), (0.074, 0.024, 0.0325), C_BLACK)]
    for i in range(5):
        parts.append(cylinder((0.012 + 0.012 * i, -0.0252, 0.090), (0.012 + 0.012 * i, -0.024, 0.090),
                              0.0024, C_SILVER, n=8))
    for x in (-0.058, -0.044):
        parts.append(cylinder((x, -0.031, 0.035), (x, -0.031, 0.075), 0.0065, C_GREEN, n=10))
        path = [(x, -0.031, 0.036), (x - 0.008, -0.045, -0.02), (x + 0.002, -0.060, -0.09), (x + 0.022, -0.055, -0.17)]
        for a, b in zip(path[:-1], path[1:]):
            parts.append(cylinder(a, b, 0.0032, C_BLACK, n=8))
    return merge(parts)


# ====================== UR5 arm ======================
DH = [(0, 0.089159, np.pi / 2), (-0.425, 0, 0), (-0.39225, 0, 0), (0, 0.10915, np.pi / 2),
      (0, 0.09465, -np.pi / 2), (0, 0.0823, 0)]


def fk(q):
    T = np.eye(4)
    out = [T]
    for (a, d, al), th in zip(DH, q):
        ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
        T = T @ np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st],
                          [0, sa, ca, d], [0, 0, 0, 1]])
        out.append(T)
    return out


def arm_capsules(q):
    """(p0, p1, radius, colour) of the links, excluding the flange itself"""
    T = fk(q)
    p = [t[:3, 3] for t in T]
    z = [t[:3, 2] for t in T]
    sh, el = 0.1358 * z[1], 0.0162 * z[1]
    return [((0, 0, 0.0), (0, 0, 0.02), 0.0745, C_SILVER),
            ((0, 0, 0.02), (0, 0, 0.10), 0.060, C_GREY),
            (p[1] - 0.06 * z[1], p[1] + sh + 0.065 * z[1], 0.060, C_GREY),
            (p[1] + sh, p[2] + sh, 0.0425, C_SILVER),
            (p[2] + el - 0.05 * z[1], p[2] + sh + 0.065 * z[1], 0.058, C_GREY),
            (p[2] + el, p[3] + el, 0.039, C_SILVER),
            (p[3] - 0.045 * z[3], p[3] + 0.16 * z[3], 0.045, C_GREY),
            (p[4] - 0.045 * z[4], p[4] + 0.125 * z[4], 0.044, C_GREY),
            (p[5] - 0.035 * z[5], p[5] + 0.0823 * z[5], 0.044, C_SILVER)]


def arm_mesh(q):
    T = fk(q)
    parts = [cylinder(a, b, r, c, n=18) for a, b, r, c in arm_capsules(q)]
    # light blue caps on the joint housings
    p = [t[:3, 3] for t in T]
    z = [t[:3, 2] for t in T]
    sh, el = 0.1358 * z[1], 0.0162 * z[1]
    for base, ax, lo, hi, r in ((p[1], z[1], -0.06, 0.2008, 0.061), (p[2], z[2], -0.034, 0.2, 0.059),
                                (p[3], z[3], -0.045, 0.16, 0.046), (p[4], z[4], -0.045, 0.125, 0.045)):
        parts.append(cylinder(base + lo * ax, base + (lo - 0.012) * ax, r, C_CAP, n=18))
        parts.append(cylinder(base + hi * ax, base + (hi + 0.012) * ax, r, C_CAP, n=18))
    return merge(parts)
