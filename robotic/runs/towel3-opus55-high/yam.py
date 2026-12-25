"""YAM arm: kinematics (product of exponentials fitted to joints->hand) and coarse link geometry.
All link geometry is given in the home configuration (all joints 0) in the arm base frame."""
import numpy as np

# joint axes (unit) and a point on each axis, home configuration, base frame
W = np.array([[0, 0, 1], [0, 1, 0], [0, -1, 0], [0, -1, 0], [0, 0, -1], [1, 0, 0]], float)
Rp = np.array([[0, 0, 0], [0.02, 0, 0.104], [-0.244, 0, 0.104], [0.001, 0, 0.164], [0.075, 0, 0.164], [0.0, 0, 0.164]], float)
P0 = np.array([0.245, 0.0, 0.164])  # hand point (between finger tips)
FINGER_OPEN = 0.032   # half opening when gripper = 0  (m)
FINGER_CLOSED = 0.000  # half opening when gripper = 1


def rod(w, th):
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def link_frames(q):
    """7 transforms (R,t): home-config base coords of link i -> base coords. i=0 base, i=6 gripper."""
    T = [(np.eye(3), np.zeros(3))]
    R = np.eye(3); t = np.zeros(3)
    for i in range(6):
        Ri = rod(W[i], q[i]); ti = Rp[i] - Ri @ Rp[i]
        t = R @ ti + t; R = R @ Ri
        T.append((R.copy(), t.copy()))
    return T


def hand(q):
    R, t = link_frames(q)[-1]
    return R @ P0 + t


# ---- primitive geometry --------------------------------------------------------------
# each primitive: (link, kind, params, color)
# kind 'box': center(3), half sizes(3), R(3x3) ; kind 'cyl': p0(3), p1(3), radius
BLACK = (40, 40, 40); WHITE = (225, 225, 225); DARK = (25, 25, 25); GREY = (120, 120, 120)


def _box(link, c, h, color, R=None):
    return (link, 'box', (np.array(c, float), np.array(h, float), np.eye(3) if R is None else R), color)


def _cyl(link, p0, p1, r, color):
    return (link, 'cyl', (np.array(p0, float), np.array(p1, float), r), color)


def primitives():
    P = []
    # base and J1 motor
    P.append(_cyl(0, [0, 0, 0.0], [0, 0, 0.055], 0.050, BLACK))
    P.append(_cyl(1, [0, 0, 0.055], [0, 0, 0.085], 0.045, BLACK))
    P.append(_box(1, [0.01, 0, 0.095], [0.035, 0.035, 0.02], BLACK))
    # shoulder motor (J2, axis y)
    P.append(_cyl(1, [0.02, -0.045, 0.104], [0.02, 0.045, 0.104], 0.042, BLACK))
    # upper arm (J2 -> J3), white
    P.append(_box(2, [-0.112, 0, 0.104], [0.11, 0.032, 0.036], WHITE))
    # elbow motor (J3)
    P.append(_cyl(2, [-0.244, -0.045, 0.104], [-0.244, 0.045, 0.104], 0.042, BLACK))
    # forearm (J3 -> J4), white, tilted
    a = np.array([-0.244, 0, 0.104]); b = np.array([0.001, 0, 0.164])
    d = b - a; L = np.linalg.norm(d); ex = d / L; ez = np.cross(ex, [0, 1, 0]); ez /= np.linalg.norm(ez); ey = np.cross(ez, ex)
    Rf = np.stack([ex, ey, ez], 1)
    P.append(_box(3, (a + b) / 2 - 0.0 * ez, [L / 2 - 0.03, 0.028, 0.026], WHITE, Rf))
    # wrist motor J4 (axis y)
    P.append(_cyl(3, [0.001, -0.035, 0.164], [0.001, 0.035, 0.164], 0.032, BLACK))
    P.append(_box(4, [0.04, 0, 0.164], [0.035, 0.028, 0.028], BLACK))
    # wrist motor J5 (axis z)
    P.append(_cyl(5, [0.075, 0, 0.13], [0.075, 0, 0.198], 0.032, BLACK))
    # gripper body
    P.append(_box(7, [0.135, 0, 0.164], [0.03, 0.06, 0.03], DARK))  # link 7 = compliant hand on link 6
    return P


FINGER_X = 0.207
FINGER_Z = 0.164


FINGER_TIP = 0.245     # x of the finger tip (= hand point)
FINGER_LEN = 0.075     # tip -> base along the tool axis
FINGER_HALF_H = 0.02   # half height of the finger base (triangular plate)
FINGER_T = 0.008       # plate thickness
FINGER_TIP_HALF_H = 0.0  # half height of the finger at its tip (0 = pointed triangle)


def finger_vertices(sgn):
    """triangular finger plate (prism) of finger 'a' (sgn=+1) or 'b' (sgn=-1) in gripper home coords at
    finger joint position 0; the inner face lies in the plane y=0."""
    x0, x1, z, hz = FINGER_TIP - FINGER_LEN, FINGER_TIP, P0[2], FINGER_HALF_H
    th = FINGER_TIP_HALF_H
    tri = [(x1, z - th), (x1, z + th), (x0, z + hz), (x0, z - hz)] if th > 0 else [(x1, z), (x0, z + hz), (x0, z - hz)]
    V = []
    for y in (0.0, sgn * FINGER_T):
        for (x, zz) in tri:
            V.append((x, y, zz))
    return np.array(V)


def pad_vertices(sgn, inset=0.0015, proud=0.0005, depth=0.001):
    """high-friction pad on the inner face of a finger: same outline as the plate, shortened at the tip by
    'inset', standing 'proud' out of the inner face (towards the other finger)."""
    V = finger_vertices(sgn)
    n = len(V) // 2
    cap = V[:n].copy()
    cap[:, 0] = np.minimum(cap[:, 0], FINGER_TIP - inset)
    out = []
    for y in (-sgn * proud, sgn * depth):
        c = cap.copy(); c[:, 1] = y; out.append(c)
    return np.concatenate(out)


def prism_faces(n):
    """faces of a prism whose two caps are n-gons (vertices 0..n-1 and n..2n-1)."""
    F = []
    for i in range(1, n - 1):
        F.append([0, i, i + 1]); F.append([n, n + i + 1, n + i])
    for i in range(n):
        j = (i + 1) % n
        F.append([i, n + i, n + j]); F.append([i, n + j, j])
    return np.array(F)


VIS_PRIMS = []  # extra visual-only gripper geometry fitted to the videos (replaces the housing box in images)
CABLE_R = 0.0045


def arc_points(p, n=16):
    """points on a circular arc: p = centre(3), radius, normal polar/azimuth angles, start/end angle."""
    c = np.asarray(p[:3], float); rad = abs(p[3]); th, ph, a0, a1 = p[4:8]
    nrm = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    e1 = np.cross(nrm, [0, 0, 1.0]); e1 /= np.linalg.norm(e1) + 1e-12; e2 = np.cross(nrm, e1)
    t = np.linspace(a0, a1, n)
    return c + rad * (np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2)


def vis_prims(arm=None):
    out = []
    for item in VIS_PRIMS:
        kind, p = item[0], np.asarray(item[1:], float)
        if kind[-1] in 'LR' and kind[-1] != arm:
            continue
        if kind.startswith('box'):
            out.append((7, 'box', (p[:3], np.abs(p[3:6]), np.eye(3)), DARK))
        else:  # cable: chain of cylinders along an arc
            pts = arc_points(p)
            for a, b in zip(pts[:-1], pts[1:]):
                out.append((7, 'cyl', (a, b, CABLE_R), DARK))
    return out


def apply_params(P):
    """set geometric constants from the parameter dict (keys optional)."""
    g = globals()
    if 'vis_prims' in P:
        g['VIS_PRIMS'] = list(P['vis_prims'])
    for k in ('FINGER_OPEN', 'FINGER_TIP_HALF_H', 'FINGER_HALF_H', 'FINGER_T', 'FINGER_LEN'):
        if k.lower() in P:
            g[k] = float(P[k.lower()])


def finger_prims(qa, qb, xa=0.0, xb=0.0):
    out = []
    for q, x, sgn in ((qa, xa, 1), (qb, xb, -1)):
        V = finger_vertices(sgn) + np.array([x, sgn * q, 0])
        out.append((7, 'mesh', (V, prism_faces(len(V) // 2)), DARK))
    return out


def half_open(g):
    return FINGER_OPEN + (FINGER_CLOSED - FINGER_OPEN) * np.clip(g, 0, 1)


# ---- triangle meshes -------------------------------------------------------------------
_BOX_F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
_BOX_V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


def prim_tris(kind, params, n=12):
    if kind == 'mesh':
        V, Fc = params
        return V[Fc]
    if kind == 'box':
        c, h, R = params
        V = (_BOX_V * h) @ R.T + c
        return V[_BOX_F]
    p0, p1, r = params
    d = p1 - p0; ex = d / np.linalg.norm(d)
    tmp = np.array([1, 0, 0]) if abs(ex[0]) < 0.9 else np.array([0, 1, 0])
    e1 = np.cross(ex, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(ex, e1)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = r * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)
    A = p0 + ring; B = p1 + ring
    T = []
    for i in range(n):
        j = (i + 1) % n
        T += [[A[i], A[j], B[j]], [A[i], B[j], B[i]], [p0, A[j], A[i]], [p1, B[i], B[j]]]
    return np.array(T)


def arm_tris(q, g, base_R, base_t, finger_q=None, wrist=0.0, finger_ax=(0.0, 0.0), skip_housing=False, arm=None):
    """world triangles (N,3,3) and colors (N,3) of one arm. wrist = compliant hand slide (m, along tool axis)."""
    T = link_frames(q)
    R6, t6 = T[6]
    T.append((R6, t6 + R6 @ np.array([wrist, 0.0, 0.0])))
    tris = []; cols = []
    if finger_q is None:
        finger_q = (half_open(g), half_open(g))
    vis = vis_prims(arm)
    skip_housing = skip_housing or bool(vis)
    base = [pr for pr in primitives() if not (skip_housing and pr[0] == 7)]
    for link, kind, params, col in base + finger_prims(*finger_q, *finger_ax) + vis:
        tr = prim_tris(kind, params, n=8 if kind == 'cyl' and params[2] < 0.01 else 12)
        R, t = T[link]
        tr = tr @ R.T + t
        tr = tr @ base_R.T + base_t
        tris.append(tr); cols.append(np.repeat([col], len(tr), 0))
    return np.concatenate(tris), np.concatenate(cols)
