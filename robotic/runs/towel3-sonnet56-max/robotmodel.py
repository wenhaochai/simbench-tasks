"""Clean parametric meshes of the two YAM arms for the pictures (links in zero-configuration coords).
The scored silhouettes use the carved hull (robot_mesh.npz); these shapes are only drawn."""
import numpy as np
import engine as E

WHITE = (214, 214, 212)
BLACK = (34, 32, 31)
DARK = (58, 55, 54)
SILVER = (178, 174, 170)
GREEN = (62, 88, 12)
LEDGREEN = (150, 255, 90)


def box(lo, hi, col):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c = np.array([[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
                  [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]]])
    V, F = [], []
    for q in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
        n = len(V)
        V += [c[i] for i in q]
        F += [[n, n + 1, n + 2], [n, n + 2, n + 3]]
    return np.array(V), np.array(F), col


def cyl(p0, p1, r, col, n=24):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    a = (p1 - p0) / np.linalg.norm(p1 - p0)
    b = np.cross(a, (0, 0, 1) if abs(a[2]) < 0.9 else (1, 0, 0))
    b /= np.linalg.norm(b)
    c = np.cross(a, b)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = r * (np.cos(th)[:, None] * b + np.sin(th)[:, None] * c)
    # rounded rim: a second, slightly smaller ring at each cap
    V = np.concatenate([p0 + ring, p1 + ring, p0 + ring * 0.98, p1 + ring * 0.98, [p0 - a * 0.001, p1 + a * 0.001]])
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, n + j], [i, n + j, n + i], [4 * n, 2 * n + j, 2 * n + i], [4 * n + 1, 3 * n + i, 3 * n + j]]
    return V, np.array(F), col


def extrude(poly, z0, z1, col):
    """convex polygon in (x,y) extruded along z"""
    poly = np.asarray(poly, float)
    n = len(poly)
    V, F = [], []
    for z in (z0, z1):
        m = len(V)
        V += [[x, y, z] for x, y in poly]
        F += [[m, m + i, m + i + 1] for i in range(1, n - 1)]
    for i in range(n):
        j = (i + 1) % n
        m = len(V)
        V += [[*poly[i], z0], [*poly[j], z0], [*poly[j], z1], [*poly[i], z1]]
        F += [[m, m + 1, m + 2], [m, m + 2, m + 3]]
    return np.array(V, float), np.array(F), col


# drawing offset of each wrist camera in the hand frame, read off the videos (the two mounts differ slightly)
CAM_OFFSET = {'left': (0.0, 0.020, 0.014), 'right': (0.0, 0.0045, 0.006)}


def wrist_camera():
    x, y, z = E.P0
    return [box((x - 0.078, y - 0.029, z + 0.048), (x - 0.038, y + 0.025, z + 0.077), DARK),
                 box((x - 0.038, y - 0.029, z + 0.048), (x - 0.031, y + 0.025, z + 0.077), SILVER),
                 box((x - 0.062, y - 0.027, z + 0.0782), (x - 0.038, y + 0.023, z + 0.0795), SILVER),
                 cyl((x - 0.049, y - 0.009, z + 0.0795), (x - 0.049, y - 0.009, z + 0.082), 0.0062, GREEN, 12)]


def arm_links():
    """static parts per link: {link: [(V, F, colour), ...]}"""
    L = {i: [] for i in range(7)}
    # base and shoulder yaw
    L[0] += [cyl((0, 0, 0.0), (0, 0, 0.062), 0.052, BLACK)]
    L[1] += [cyl((0, 0, 0.062), (0, 0, 0.102), 0.044, BLACK), cyl((0.02, -0.045, 0.104), (0.02, 0.045, 0.104), 0.040, BLACK)]
    # upper arm, shoulder -> elbow
    L[2] += [box((-0.215, -0.040, 0.078), (-0.004, 0.040, 0.138), WHITE),
             cyl((0.02, -0.050, 0.104), (0.02, -0.040, 0.104), 0.040, BLACK),
             cyl((0.02, -0.041, 0.104), (0.02, 0.041, 0.104), 0.037, WHITE),
             cyl((0.02, 0.040, 0.104), (0.02, 0.050, 0.104), 0.040, BLACK)]
    # elbow motor and forearm, elbow -> wrist
    L[3] += [cyl((-0.248, -0.076, 0.108), (-0.248, -0.042, 0.108), 0.050, BLACK),
             cyl((-0.248, 0.042, 0.108), (-0.248, 0.076, 0.108), 0.050, BLACK),
             cyl((-0.244, -0.043, 0.106), (-0.244, 0.043, 0.106), 0.043, DARK),
             box((-0.262, -0.040, 0.110), (-0.205, 0.040, 0.172), WHITE)]
    a, b = np.array([-0.215, 0, 0.162]), np.array([-0.020, 0, 0.172])
    V, F, col = box((0, -0.040, -0.028), (1, 0.040, 0.028), WHITE)
    d = b - a
    z = np.array([-d[2], 0, d[0]]) / np.linalg.norm(d)
    V = a + V[:, :1] * d + V[:, 1:2] * np.array([0, 1, 0]) + V[:, 2:] * z
    L[3] += [(V, F, col), box((-0.030, -0.040, 0.146), (0.000, 0.040, 0.198), BLACK)]
    # wrist pitch and yaw motors
    L[4] += [cyl((0.001, -0.048, 0.164), (0.001, 0.048, 0.164), 0.035, BLACK),
             box((0.0, -0.030, 0.136), (0.064, 0.030, 0.150), BLACK)]
    L[5] += [cyl((0.075, 0, 0.126), (0.075, 0, 0.206), 0.034, BLACK), box((0.075, -0.028, 0.142), (0.104, 0.028, 0.186), BLACK)]
    # wrist roll motor, bracket, jaw rail, wrist camera
    x, y, z = E.P0
    L[6] += [cyl((x - 0.155, y, z), (x - 0.082, y, z), 0.040, BLACK),
             box((x - 0.085, y - 0.042, z - 0.030), (x - 0.064, y + 0.042, z + 0.030), BLACK),
             box((x - 0.072, y - 0.086, z - 0.018), (x - 0.047, y + 0.086, z + 0.018), BLACK),
             box((x - 0.146, y - 0.027, z + 0.022), (x - 0.092, y + 0.027, z + 0.100), BLACK),
             box((x - 0.094, y - 0.018, z + 0.020), (x - 0.064, y + 0.018, z + 0.050), BLACK)]

    led = np.array(E.CAL['led'])
    L[6] += [cyl(led - (0.003, 0, 0), led + (0.003, 0, 0), 0.0035, LEDGREEN, 10)]
    return L


def finger(sign, xb, xt, zf):
    """hollow triangular finger with the gripping face at y=0; sign = side of the jaw"""
    xb = min(xb, -0.048)
    parts = []
    w0, w1, t = 0.030, 0.007, 0.0055
    P = lambda pts: [(x, sign * y) for x, y in pts]
    z0, z1 = zf - 0.010, zf + 0.010
    parts.append(extrude(P([(xb, 0), (xt, 0), (xt, t), (xb, t)]), z0, z1, BLACK))                   # gripping face
    parts.append(extrude(P([(xb, w0 - t), (xt - 0.004, w1 - t), (xt, w1), (xb, w0)]), z0, z1, BLACK))  # back
    parts.append(extrude(P([(xb - 0.008, -0.001), (xb + 0.007, -0.001), (xb + 0.007, w0), (xb - 0.008, w0)]), z0 - 0.002, z1 + 0.002, BLACK))
    mid = xb + 0.55 * (xt - xb)
    wm = w0 + (w1 - w0) * 0.55
    parts.append(extrude(P([(mid - 0.002, 0), (mid + 0.002, 0), (mid + 0.002, wm), (mid - 0.002, wm)]), z0 + 0.003, z1 - 0.003, DARK))
    return parts


class RobotModel:
    def __init__(self, p):
        self.p = p
        self.links = arm_links()
        self.camera = wrist_camera()
        self.fingers = {s: finger(s, p['xb'], p['xt'], p['zf']) for s in (1, -1)}

    def mesh(self, robot, frame):
        """world vertices, faces, per-vertex colours of both arms at a video frame"""
        p = self.p
        VV, FF, CC = [], [], []
        n = 0
        for arm in ('left', 'right'):
            q, g = E.robot_at(robot, arm, [frame], p['dt_frames'])
            T = E.base_matrix(arm) @ E.fk(q)[0]
            gap = p['a_closed'] + (p['a_open'] - p['a_closed']) * np.clip(1 - g[0], 0, 1)
            parts = [(link, V, F, col) for link, lst in self.links.items() for V, F, col in lst]
            parts += [(6, V, F, BLACK) for V, F in E.cables(arm)]
            parts += [(6, V + CAM_OFFSET[arm], F, col) for V, F, col in self.camera]
            for s in (1, -1):
                off = E.P0 + (0, s * gap, p.get('dz_' + arm, 0.0))
                parts += [(6, V + off, F, col) for V, F, col in self.fingers[s]]
            for link, V, F, col in parts:
                M = T[link]
                VV.append(V @ M[:3, :3].T + M[:3, 3])
                FF.append(F + n)
                CC.append(np.tile(np.asarray(col, float), (len(V), 1)))
                n += len(V)
        return np.concatenate(VV), np.concatenate(FF).astype(np.int32), np.concatenate(CC)
