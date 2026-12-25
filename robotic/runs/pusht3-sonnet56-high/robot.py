"""Visual model of the UR5e arm with its stick, posed by inverse kinematics from the tip.

The recorded motion only moves the arm. The arm above the stick never touches the block
(it is far above it), so the physics uses the stick alone; this file is for the pictures.
"""
import numpy as np

# fitted to hand-marked points in the dev frames: base position, flange height above
# the stick tip, cap positions, and the two wrist offsets
BASE = np.array([-0.0851, -0.0034, -0.0499])
ZF = 0.1769
H_TOP, H_SIDE, H_BACK, L_BAND = 0.0428, 0.030, 0.0592, 0.131
D1, A2, A3, D4, D5, D6 = 0.1625, 0.425, 0.3922, 0.110, 0.1018, 0.0996
Z = np.array([0.0, 0.0, 1.0])

# colours are RGB, then specular strength
GREY = ((92, 90, 88), 0.20)
SILVER = ((172, 172, 174), 0.80)
BLUE = ((122, 166, 186), 0.25)
BLACK = ((20, 20, 22), 0.15)
ROD = ((34, 40, 54), 0.20)


def joints(x, y):
    """Joint positions for the stick at (x, y), tool pointing straight down (elbow up)."""
    p5 = np.array([x, y, ZF + D6])
    q = p5[:2] - BASE[:2]
    D = max(np.linalg.norm(q), D4 + 1e-3)
    th = np.arctan2(q[1], q[0]) + np.arcsin(np.clip(D4 / D, -1, 1))
    er = np.array([np.cos(th), np.sin(th), 0.0])
    n = np.array([np.sin(th), -np.cos(th), 0.0])
    p4 = p5 - D5 * er
    p3 = p4 - D4 * n
    S = BASE + [0, 0, D1]
    rho = np.sqrt(max(D * D - D4 * D4, 0)) - D5
    h = p3[2] - S[2]
    L = np.clip(np.hypot(rho, h), abs(A2 - A3) + 1e-3, A2 + A3 - 1e-4)
    al = np.arccos(np.clip((A2 * A2 + L * L - A3 * A3) / (2 * A2 * L), -1, 1))
    phi = np.arctan2(h, rho) + al
    p2 = S + A2 * (np.cos(phi) * er + np.sin(phi) * Z)
    return S, p2, p3, p4, p5, er, n


class Mesh:
    """Triangle soup with per-corner normals, colours and specular weights."""

    def __init__(self):
        self.v, self.n, self.c, self.s, self.m = [], [], [], [], []

    def add(self, v, n, colour, mat=0):
        v = np.asarray(v, float).reshape(-1, 3, 3)
        k = len(v)
        self.v.append(v)
        self.n.append(np.broadcast_to(np.asarray(n, float), v.shape))
        self.c.append(np.tile(np.array(colour[0], float), (k, 1)))
        self.s.append(np.full(k, colour[1]))
        self.m.append(np.full(k, mat, np.int8))

    def arrays(self):
        return (np.concatenate(self.v), np.concatenate(self.n), np.concatenate(self.c),
                np.concatenate(self.s), np.concatenate(self.m))

    def quad(self, a, b, c, d, colour, normal=None, mat=0):
        if normal is None:
            normal = np.cross(np.subtract(b, a), np.subtract(d, a))
            normal = normal / (np.linalg.norm(normal) + 1e-12)
        self.add([[a, b, c], [a, c, d]], normal, colour, mat)

    def cylinder(self, a, b, r, colour, seg=18, rb=None, caps=True):
        a, b = np.asarray(a, float), np.asarray(b, float)
        rb = r if rb is None else rb
        d = b - a
        L = np.linalg.norm(d)
        if L < 1e-6:
            return
        d /= L
        e1 = np.cross(d, [0, 0, 1] if abs(d[2]) < 0.9 else [1, 0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(d, e1)
        t = np.linspace(0, 2 * np.pi, seg + 1)
        ring = np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2
        p, q = a + r * ring, b + rb * ring
        v = np.concatenate([np.stack([p[:-1], p[1:], q[1:]], 1),
                            np.stack([p[:-1], q[1:], q[:-1]], 1)])
        n = np.concatenate([np.stack([ring[:-1], ring[1:], ring[1:]], 1),
                            np.stack([ring[:-1], ring[1:], ring[:-1]], 1)])
        self.add(v, n, colour)
        if caps:
            for c, pts, nn in ((a, p, -d), (b, q, d)):
                cap = np.stack([np.broadcast_to(c, (seg, 3)), pts[:-1], pts[1:]], 1)
                self.add(cap, nn, colour)

    def sphere(self, c, r, colour, seg=14):
        th = np.linspace(0, np.pi, seg // 2 + 1)
        ph = np.linspace(0, 2 * np.pi, seg + 1)
        g = np.stack([np.sin(th)[:, None] * np.cos(ph), np.sin(th)[:, None] * np.sin(ph),
                      np.cos(th)[:, None] * np.ones_like(ph)], -1)
        v, n = [], []
        for i in range(len(th) - 1):
            for j in range(seg):
                a, b, cc, d = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
                for tri in ((a, b, cc), (a, cc, d)):
                    n.append(tri)
                    v.append([c + r * t for t in tri])
        self.add(v, n, colour)


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def _cable(mesh, p0, p1, p2, p3, r=0.0042, k=18):
    t = np.linspace(0, 1, k)[:, None]
    pts = ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1
           + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3)
    for a, b in zip(pts[:-1], pts[1:]):
        mesh.cylinder(a, b, r, BLACK, seg=6, caps=False)


def cap(mesh, a, b, r):
    """Pale blue joint cover from a to its outer face b: rounded edge and two screws."""
    d = _unit(b - a)
    edge = b - d * 0.008
    mesh.cylinder(a, edge, r, BLUE, seg=24, caps=False)
    mesh.cylinder(edge, b - d * 0.003, r, BLUE, seg=24, rb=r * 0.93, caps=False)
    mesh.cylinder(b - d * 0.003, b, r * 0.93, BLUE, seg=24, rb=r * 0.78)
    e = _unit(np.cross(d, [0, 0, 1] if abs(d[2]) < 0.9 else [0, 1, 0]))
    for sign in (-1, 1):
        c = b + e * sign * r * 0.52
        mesh.cylinder(c - d * 0.001, c + d * 0.0012, 0.0045, SILVER, seg=8)


def add_stick(mesh, x, y):
    tip = np.array([x, y, 0.0])
    mesh.cylinder(tip + [0, 0, 0.004], tip + [0, 0, ZF - 0.015], STICK_R_VIS, ROD, seg=14)
    mesh.cylinder(tip, tip + [0, 0, 0.004], STICK_R_VIS * 0.75, ROD, seg=14, rb=STICK_R_VIS)


STICK_R_VIS = 0.0119


def build(mesh, x, y):
    """Add the whole arm (pedestal excluded) for stick position (x, y)."""
    S, p2, p3, p4, p5, er, n = joints(x, y)
    add_stick(mesh, x, y)

    # tool: adapter disc, silver ring, wrist 3 and the blue cap on top
    f = np.array([x, y, ZF])
    mesh.cylinder(f + [0, 0, -0.018], f + [0, 0, 0.008], 0.047, BLACK, seg=22)
    mesh.cylinder(f + [0, 0, 0.008], f + [0, 0, 0.028], 0.0455, SILVER, seg=22)
    mesh.cylinder(f + [0, 0, 0.028], p5 + [0, 0, -0.012], 0.0435, GREY, seg=22)
    cap(mesh, p5 + [0, 0, -0.012], p5 + [0, 0, H_TOP + 0.002], 0.047)
    # small clamp and pale lead on the adapter
    side = -n
    mesh.cylinder(f + side * 0.046 + [0, 0, -0.02], f + side * 0.058 + [0, 0, 0.022], 0.006,
                  SILVER, seg=8)

    # wrist 2 (axis er) and the neck down to wrist 3
    mesh.cylinder(p4 - er * 0.043, p4 + er * 0.046, 0.0455, GREY, seg=22)
    cap(mesh, p4 - er * 0.043, p4 - er * (H_BACK + 0.004), 0.046)
    mesh.sphere(p4 + er * 0.046, 0.044, GREY)
    mesh.cylinder(p4 + er * 0.046, p5 - er * 0.02, 0.0425, GREY, seg=20)
    mesh.sphere(p5, 0.0445, GREY)

    # wrist 1 (axis n) from the forearm end to wrist 2
    mesh.cylinder(p3 - n * 0.026, p4 - n * 0.038, 0.0455, GREY, seg=22)
    cap(mesh, p3 - n * 0.026, p3 - n * (H_SIDE + 0.016), 0.047)
    mesh.cylinder(p3 + n * 0.030, p3 + n * 0.035, 0.0468, SILVER, seg=22, caps=False)
    mesh.sphere(p4 - n * 0.008, 0.045, GREY)

    # forearm with its grey collar, silver tube and black band
    fa = _unit(p2 - p3)
    mesh.cylinder(p3 - fa * 0.035, p3 + fa * 0.085, 0.046, GREY, seg=22)
    mesh.cylinder(p3 + fa * 0.085, p3 + fa * (L_BAND - 0.028), 0.0445, SILVER, seg=22)
    mesh.cylinder(p3 + fa * (L_BAND - 0.028), p3 + fa * (L_BAND + 0.022), 0.0465, BLACK, seg=22)
    mesh.cylinder(p3 + fa * (L_BAND + 0.022), p2 - fa * 0.06, 0.042, SILVER, seg=22)

    # elbow, upper arm (offset sideways) and shoulder
    off = n * 0.135
    mesh.cylinder(p2 - n * 0.055, p2 + off + n * 0.055, 0.060, GREY, seg=22)
    mesh.cylinder(p2 - n * 0.075, p2 - n * 0.055, 0.061, BLUE, seg=22)
    mesh.cylinder(p2 + off + n * 0.055, p2 + off + n * 0.075, 0.061, BLUE, seg=22)
    mesh.cylinder(S + off, p2 + off, 0.052, SILVER, seg=22)
    mesh.cylinder(S - n * 0.07, S + off + n * 0.06, 0.070, GREY, seg=24)
    mesh.cylinder(S - n * 0.092, S - n * 0.07, 0.071, BLUE, seg=24)
    mesh.cylinder(S + off + n * 0.06, S + off + n * 0.08, 0.071, BLUE, seg=24)
    mesh.cylinder(BASE + [0, 0, 0.015], S, 0.068, GREY, seg=24)

    # tool cable looping from the adapter up to the wrist
    c0 = f + er * 0.02 - n * 0.047 + [0, 0, 0.022]
    c3 = p3 + fa * 0.04 - n * 0.045
    _cable(mesh, c0, c0 - n * 0.13 + [0, 0, -0.005], c3 - n * 0.12 + [0, 0, -0.10], c3)


def add_pedestal(mesh):
    b = BASE
    mesh.cylinder([b[0], b[1], -0.75], b - [0, 0, 0.018], 0.062, ((34, 34, 36), 0.1), seg=24)
    mesh.cylinder(b - [0, 0, 0.018], b + [0, 0, 0.016], 0.085, SILVER, seg=26)
