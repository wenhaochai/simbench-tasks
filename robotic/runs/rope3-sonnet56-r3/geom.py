"""Shapes for drawing: robot links and jaws as convex solids, rope as thick segments."""
import numpy as np
from scipy.spatial import ConvexHull
from calib import *
from kin import frames
import physics as ph

WHITE, BLACK, GREENC, ROPE, BEADC = (215, 220, 222), (30, 30, 32), (40, 135, 105), (140, 200, 215), (38, 42, 45)

def hull(pts):
    h = ConvexHull(pts)
    tri = []
    for s, eq in zip(h.simplices, h.equations):
        a, b, c = pts[s]
        if np.dot(np.cross(b - a, c - a), eq[:3]) < 0:
            s = s[[0, 2, 1]]
        tri.append(s)
    return np.array(tri)

def box(x0, x1, y0, y1, z0, z1):
    return np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)

def finger(sign):
    sec = [(0.0, 0.004, 0.007), (-0.018, 0.009, 0.012), (-0.05, 0.017, 0.018), (-0.080, 0.022, 0.022)]
    return np.array([[x, sign * y, z * w / 2] for x, t, w in sec for y in (0, t) for z in (-1, 1)])

def patch(sign):
    """green triangle on the outer face of a jaw"""
    return np.array([[-0.009, sign * 0.0075, 0], [-0.052, sign * 0.0182, -0.007], [-0.052, sign * 0.0182, 0.007]])

PARTS_JAW = {
    0: [(finger(-1), WHITE), (box(-0.112, -0.076, -0.030, 0.016, -0.017, 0.017), WHITE),
        (box(-0.106, -0.082, 0.010, 0.030, -0.0185, -0.010), BLACK),
        (box(-0.160, -0.112, -0.020, 0.012, -0.013, 0.013), WHITE)],
    1: [(finger(1), WHITE)],
}
_cache = {}
def solid(pts, key):
    if key not in _cache:
        _cache[key] = hull(pts)
    return _cache[key]

def arm_parts(joints, jaws, f):
    """list of (world vertices, triangles, colour) of the robot at frame f"""
    out = []
    def add(world, key, local, col):
        out.append((world, solid(local, key), col))
    for j in (0, 1):
        T, R = jaws[j]
        for k, (pts, col) in enumerate(PARTS_JAW[j]):
            add(pts @ R[f].T + T[f], ('j', j, k), pts, col)
        pc = patch(-1 if j == 0 else 1)
        v = pc @ R[f].T + T[f] + R[f][:, 1] * ((-1 if j == 0 else 1) * 0.0008)
        out.append((v, np.array([[0, 1, 2], [0, 2, 1]]), GREENC))
    q = np.radians(joints)
    H, a, n, s, d = frames(joints[None], DJ, ROLL0)
    H, a, s = H[0], a[0], s[0]
    r = np.cross(s, [0, 0, 1.0])
    a1 = q[1] + -0.2438 * 1 + DJ[1]
    a1 = np.radians(joints[1]) - 0.2438 + DJ[1]
    a2 = a1 - np.radians(joints[2]) + 0.2823 + DJ[2]
    up = np.array([0, 0, 1.0])
    d1 = r * np.cos(a1) + up * np.sin(a1); d2 = r * np.cos(a2) + up * np.sin(a2)
    S = np.array([0, -0.0452, 0]) + r * 0.0306 + up * 0.119
    E = S + 0.116 * d1; W = E + 0.135 * d2
    def link(P0, P1, half_w, half_h, key, col, ext=0.015):
        t = P1 - P0; L = np.linalg.norm(t); t = t / L
        u = np.cross(t, s); 
        M = np.stack([t, s, u], 1)
        pts = box(-ext, L + ext, -half_w, half_w, -half_h, half_h)
        add(pts @ M.T + P0, key, box(-1, 1, -1, 1, -1, 1), col)
    link(S, E, 0.020, 0.017, 'u', WHITE)
    link(S + d1 * 0.04, S + d1 * 0.08, 0.023, 0.020, 'um', BLACK, 0)
    link(E, W, 0.019, 0.015, 'l', WHITE)
    link(W, W + a * 0.04, 0.022, 0.018, 'w', WHITE, 0.012)
    link(S - up * 0.035, S - up * 0.012, 0.022, 0.022, 'sh', WHITE, 0)
    return out

def base_parts():
    out = []
    for i, (b, col) in enumerate(((box(-0.045, 0.045, -0.095, 0.02, 0, 0.022), WHITE),
                                  (box(-0.028, 0.028, -0.075, -0.015, 0.022, 0.055), WHITE),
                                  (box(-0.05, 0.05, -0.005, 0.045, 0, 0.012), (60, 150, 40)))):
        out.append((b, solid(b, ('b', i)), col))
    return out

def rope_prims(nodes, state, f, p):
    """spheres/segments: (A, B, radius, colour) and the bead as a solid"""
    rots, bpos, bR = state
    rots = rots[f]
    prims = []
    l = p['length'] / ph.NSEG
    for i in range(ph.NSEG):
        A, B = nodes[i], nodes[i + 1]
        M = (A + B) / 2
        prims.append((A, M, p['r'], ROPE)); prims.append((M, B, p['r'], ROPE))
    sc = p['length'] / 0.225
    for k in ph.KNOTS:
        i = min(int(k * sc / l), ph.NSEG - 1)
        c = nodes[i] + rots[i][:, 0] * (k * sc - i * l)
        prims.append((c, c, p['rknot'], ROPE))
    ang = np.linspace(0, 2 * np.pi, 7)[:-1]
    R = p['rin'] + 0.0058
    loc = np.array([[x, R * np.cos(t), R * np.sin(t)] for x in (-0.0042, 0.0042) for t in ang])
    bead = (loc @ bR[f].T + bpos[f], solid(loc, ('bead', round(R, 5))), BEADC)
    return prims, bead
