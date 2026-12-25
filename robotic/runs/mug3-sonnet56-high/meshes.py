"""Triangle meshes and convex parts of the objects (all dimensions in metres)."""
import numpy as np
from scipy.spatial import ConvexHull


def hull(points):
    """Convex hull -> (vertices, faces) with outward winding."""
    P = np.asarray(points, float)
    h = ConvexHull(P)
    idx = np.unique(h.simplices)
    remap = -np.ones(len(P), int)
    remap[idx] = np.arange(len(idx))
    V = P[idx]
    F = remap[h.simplices]
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = (n * h.equations[:, :3]).sum(1) < 0
    F[flip] = F[flip][:, ::-1]
    return V, F


def merge(parts):
    V, F, n = [], [], 0
    for v, f in parts:
        V.append(v)
        F.append(f + n)
        n += len(v)
    return np.concatenate(V), np.concatenate(F)


def box(cx, cy, cz, hx, hy, hz):
    s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    return hull(s * [hx, hy, hz] + [cx, cy, cz])


def cylinder(p0, p1, r0, r1=None, n=20):
    r1 = r0 if r1 is None else r1
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    d /= np.linalg.norm(d)
    a = np.cross(d, [0, 0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(d, a)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.cos(th)[:, None] * a + np.sin(th)[:, None] * b
    return hull(np.concatenate([p0 + r0 * ring, p1 + r1 * ring]))


def prism_xz(poly, y0, y1):
    """Convex polygon in the x-z plane extruded along y."""
    poly = np.asarray(poly, float)
    P = [[x, y, z] for x, z in poly for y in (y0, y1)]
    return hull(P)


# ---------------------------------------------------------------- mug
MUG = dict(H=0.0902, Rt=0.0424, Rb=0.0408, fil=0.006, wall=0.0026, floor=0.004,
           zt=0.0822, xh=0.0692, zm=0.0430, zl=0.0450, dl=0.008, zb=0.0050, wh=0.0180, th=0.0052, corner=0.006)
# MUG is the shape as it is seen (fitted to the outline in the first frames) and is what gets drawn. The handle of
# the collision shape differs by a few millimetres: these values were fitted so that the simulated hanging matches
# the three example videos (collision geometry and visual geometry are separate, as usual in simulators).
MUG_CONTACT = dict(MUG, zt=0.08697, xh=0.07306, zm=0.04315, zl=0.04514, th=0.00445)


def mug_radius(p, z):
    return p['Rb'] + (p['Rt'] - p['Rb']) * np.clip(z / p['H'], 0, 1)


def mug_profile(p):
    """Closed (r, z) profile of the body, from the outer bottom centre to the inner bottom centre."""
    H, fil, w, fl = p['H'], p['fil'], p['wall'], p['floor']
    pts = [(0.0, 0.0)]
    for a in np.linspace(-np.pi / 2, 0, 5):
        pts.append((mug_radius(p, fil) - fil + fil * np.cos(a), fil + fil * np.sin(a)))
    pts.append((mug_radius(p, H), H))
    pts.append((mug_radius(p, H) - w, H))
    pts.append((mug_radius(p, fl + 0.003) - w, fl + 0.003))
    pts.append((mug_radius(p, fl) - w - 0.003, fl))
    pts.append((0.0, fl))
    return np.array(pts)


def handle_path(p):
    """Centre line of the handle in the (r, z) half plane: (outer loop, middle strut)."""
    r = lambda z: mug_radius(p, z) - 0.5 * p['wall']
    xh, zt, zm, zl, zb, c = p['xh'], p['zt'], p['zm'], p['zl'], p['zb'], p['corner']
    loop = [(r(zt), zt), (xh - c, zt), (xh - 0.3 * c, zt - 0.3 * c), (xh, zt - c), (xh, zm), (xh, zl),
            (xh - p['dl'], 0.55 * zl + 0.45 * zb), (r(zb), zb)]
    strut = [(r(zm), zm), (xh, zm)]
    return np.array(loop), np.array(strut)


def handle_segments(p):
    """Each handle bar segment as 8 corner points of a box (handle in the +x half plane)."""
    loop, strut = handle_path(p)
    segs = []
    for path, t in ((loop, p['th']), (strut, 0.8 * p['th'])):
        for i in range(len(path) - 1):
            a, b = path[i], path[i + 1]
            d = b - a
            L = np.linalg.norm(d)
            if L < 1e-6:
                continue
            d = d / L
            n = np.array([-d[1], d[0]])
            ext = 0.5 * t
            ea = a - d * (ext if i > 0 else 0)
            eb = b + d * (ext if i < len(path) - 2 else 0)
            P = [[q[0], y, q[1]] for q in (ea + n * t / 2, ea - n * t / 2, eb + n * t / 2, eb - n * t / 2)
                 for y in (-p['wh'] / 2, p['wh'] / 2)]
            segs.append(np.array(P))
    return segs


def mug_mesh(p=MUG, n=36):
    """Render mesh; origin at the centre of the bottom, handle along +x."""
    prof = mug_profile(p)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = np.concatenate([np.stack([r * np.cos(th), r * np.sin(th), np.full(n, z)], 1) for r, z in prof])
    F = []
    for i in range(len(prof) - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            c, d = a + n, b + n
            F.append((a, b, d))
            F.append((a, d, c))
    parts = [(V, np.array(F))] + [hull(s) for s in handle_segments(p)]
    return merge(parts)


# ---------------------------------------------------------------- gripper
def finger_parts(s):
    """Finger of side s (+1/-1) in the hand frame at opening 0: (white link parts, orange fin)."""
    X = lambda poly: [(s * x, z) for x, z in poly]
    link = [prism_xz(X([(0.000, 0.092), (0.030, 0.090), (0.043, 0.103), (0.043, 0.120), (0.000, 0.122)]), -0.0214, 0.0214),
            prism_xz(X([(0.043, 0.118), (0.043, 0.132), (0.036, 0.157), (0.029, 0.157), (0.008, 0.120)]), -0.0214, 0.0214)]
    fin = prism_xz(X([(0.000, 0.115), (0.0485, 0.1106), (0.0209, 0.2184), (-0.0010, 0.234)]), -0.0109, 0.0115)
    return link, fin


def gripper_body_parts():
    """Parts fixed to the flange: (name, (V, F))."""
    return [('metal', cylinder((0, 0, -0.002), (0, 0, 0.022), 0.043)),
            ('black', box(-0.004, 0.0, 0.052, 0.078, 0.025, 0.030)),
            ('black', box(-0.004, 0.0, 0.028, 0.052, 0.040, 0.008))]


# ---------------------------------------------------------------- mug tree (square plate, square post, four pegs)
TREE = dict(plate=0.1511, thick=0.0152, post=0.0272, height=0.36, peg=0.0856, r=0.0045,
            h=[0.2861, 0.2061, 0.1349, 0.1275], az=[175.0, -90.7, -0.5, 173.6], el=[19.6, 13.0, 15.7, 20.1])


def tree_pegs(p=TREE):
    """(root, tip) of each peg in the tree frame: z = 0 on the table."""
    out = []
    for h, az, el in zip(p['h'], p['az'], p['el']):
        a, e = np.radians(az), np.radians(el)
        d = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
        root = np.array([0, 0, p['thick'] + h])
        start = root + d * (p['post'] / 2 / np.cos(e))
        out.append((start, start + d * p['peg']))
    return out


def tree_parts(p=TREE):
    """Convex parts (name, (V, F)) in the tree frame."""
    s, t, a = p['plate'] / 2, p['thick'], p['post'] / 2
    out = [('plate', box(0, 0, t / 2, s, s, t / 2)), ('post', box(0, 0, t + p['height'] / 2, a, a, p['height'] / 2))]
    for k, (a0, a1) in enumerate(tree_pegs(p)):
        d = (a1 - a0) / np.linalg.norm(a1 - a0)
        out.append((f'peg{k}', cylinder(a0 - 0.6 * p['post'] * d, a1, p['r'], n=12)))
    return out


# ---------------------------------------------------------------- UR5 arm (cylinders around the DH chain)
def arm_parts(frames):
    """Parts (name, (V, F)) of the arm; frames = the seven transforms of physics.fk_all."""
    O = [T[:3, 3] for T in frames]
    Z = [T[:3, 2] for T in frames]
    z1 = Z[1]
    out = []

    def cyl(name, a, b, r, cap=False):
        d = (b - a) / np.linalg.norm(b - a)
        out.append((name, cylinder(a, b, r)))
        if cap:
            out.append(('cap', cylinder(b, b + 0.012 * d, 0.92 * r)))

    out.append(('metal', cylinder((0, 0, 0.0), (0, 0, 0.035), 0.075)))
    out.append(('grey', cylinder((0, 0, 0.035), (0, 0, 0.145), 0.058)))
    cyl('grey', O[1] - 0.060 * z1, O[1] + 0.180 * z1, 0.058, True)
    cyl('grey', O[1] + 0.136 * z1, O[2] + 0.136 * z1, 0.045)
    cyl('grey', O[2] + 0.190 * z1, O[2] - 0.030 * z1, 0.058)
    out.append(('cap', cylinder(O[2] + 0.190 * z1, O[2] + 0.202 * z1, 0.053)))
    cyl('grey', O[2] + 0.016 * z1, O[3] + 0.016 * z1, 0.038)
    # wrist 1 (blue cap on its back end), wrist 2, wrist 3 (domed blue cap on top)
    cyl('grey', O[3] - 0.025 * Z[3], O[3] + 0.150 * Z[3], 0.045)
    out.append(('cap', cylinder(O[3] - 0.052 * Z[3], O[3] - 0.022 * Z[3], 0.047)))
    cyl('grey', O[4] - 0.045 * Z[4], O[4] + 0.105 * Z[4], 0.045)
    cyl('grey', O[5] - 0.020 * Z[5], O[6], 0.044)
    out.append(('cap', cylinder(O[5] - 0.048 * Z[5], O[5] - 0.004 * Z[5], 0.047)))
    out.append(('cap', cylinder(O[5] - 0.060 * Z[5], O[5] - 0.048 * Z[5], 0.036, 0.047)))
    return out
