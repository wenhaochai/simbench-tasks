"""Small software renderer (numpy z-buffer) that uses exactly the calibrated camera, so masks and video agree."""
import numpy as np
import cv2
import scene

DOOR = 1
OCCLUDER = 2


# ---------------------------------------------------------------- meshes
def prism(poly, lo, hi, axis):
    """Extrude a convex 2-D polygon along `axis` (0, 1, 2) between lo and hi -> (verts, tris)."""
    n = len(poly)
    other = [i for i in range(3) if i != axis]
    V = np.zeros((2 * n, 3))
    for k, c in enumerate((lo, hi)):
        V[k * n:(k + 1) * n, other[0]] = [p[0] for p in poly]
        V[k * n:(k + 1) * n, other[1]] = [p[1] for p in poly]
        V[k * n:(k + 1) * n, axis] = c
    T = []
    for i in range(1, n - 1):
        T += [(0, i, i + 1), (n, n + i + 1, n + i)]
    for i in range(n):
        j = (i + 1) % n
        T += [(i, j, n + j), (i, n + j, n + i)]
    return V, np.array(T)


def box_mesh(lo, hi):
    return prism([(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])], lo[2], hi[2], 2)


def hull2d(pts):
    h = cv2.convexHull(np.array(pts, np.float32))[:, 0, :]
    return [tuple(map(float, p)) for p in h]


def tube(a, b, rad, sides=6):
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    d /= np.linalg.norm(d)
    e1 = np.cross(d, [0, 0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    ang = np.arange(sides) * 2 * np.pi / sides
    ring = np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2
    V = np.vstack([a - d * rad * 0.5 + rad * ring, b + d * rad * 0.5 + rad * ring])
    T = []
    for i in range(sides):
        j = (i + 1) % sides
        T += [(i, j, sides + j), (i, sides + j, sides + i)]
    for i in range(1, sides - 1):
        T += [(0, i + 1, i), (sides, sides + i, sides + i + 1)]
    return V, np.array(T)


def outward(V, T):
    """Wind the triangles of a convex mesh so that their normals point out of it."""
    P = V[T]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    flip = np.einsum('ij,ij->i', n, P.mean(1) - V.mean(0)) < 0
    T = T.copy()
    T[flip] = T[flip][:, [0, 2, 1]]
    return T


class Part:
    def __init__(self, body, mesh, color, oid=OCCLUDER, tex=None, group='robot'):
        self.body, (self.V, self.T), self.color = body, mesh, np.array(color, float)
        self.T = outward(self.V, self.T)
        self.oid, self.tex, self.group = oid, tex, group


def merge(parts):
    """Concatenate meshes so that a frame is transformed and rasterised in one go."""
    V, T, pid, nv = [], [], [], 0
    for i, p in enumerate(parts):
        V.append(p.V)
        T.append(p.T + nv)
        pid.append(np.full(len(p.T), i))
        nv += len(p.V)
    vbody = np.concatenate([np.full(len(p.V), -1 if p.body is None else scene.BODIES.index(p.body)) for p in parts])
    return np.vstack(V), np.vstack(T), np.concatenate(pid), vbody


# ---------------------------------------------------------------- the scene objects
def loop_parts(P, body, pts, anchor, rad, oid=OCCLUDER, color=(172, 172, 174)):
    return [Part(body, tube(pts[i] - anchor, pts[i + 1] - anchor, rad), color, oid, group='cord')
            for i in range(len(pts) - 1)]


def object_parts(P, full=False):
    """Tea box, bin door and cord loops, each in the frame of the MuJoCo body that carries it."""
    B = scene.BOX
    W, H, D, t = B['W'], B['H'], B['D'], B['t']
    ph, zh = B['ph'], B['zhinge']
    u0, u1, z0, z1 = B['u0'], B['u1'], B['z0'], B['z1']
    parts = []

    def add(body, lo, hi, color, oid=OCCLUDER, tex=None):
        parts.append(Part(body, box_mesh(lo, hi), color, oid, tex, 'box'))

    wood, inner, brown, edge = (105, 135, 160), (45, 62, 82), (35, 55, 90), (55, 80, 112)
    add('box', (-D, 0, 0.0), (0, u0 - 0.001, H), wood, tex='box')  # near side wall (the face the camera sees)
    add('box', (-D, u1 + 0.001, 0.0), (0, W, H), wood, tex='box')
    add('box', (-D, u0 - 0.001, 0.0), (0, u1 + 0.001, 0.014), wood, tex='box')
    add('box', (-D, u0 - 0.001, B['zshelf'] - 0.008), (-0.013, u1 + 0.001, B['zshelf']), inner)
    add('box', (-0.013, u0 - 0.001, B['zshelf'] - 0.005), (-0.0005, u1 + 0.001, B['zshelf']), wood, tex='box')
    add('box', (-D, u0 - 0.001, H - 0.010), (0, u1 + 0.001, H), wood, tex='box')
    add('box', (-D, u0 - 0.001, 0.014), (-D + 0.008, u1 + 0.001, H - 0.01), inner)
    add('box', (-0.010, u0 - 0.001, 0.014), (-0.0008, u1 + 0.001, B['zshelf'] - 0.005), (190, 160, 70), tex='box')
    # bin door: front panel (the object of interest), then the quarter-round side walls and floor behind it
    add('door', (-t - ph, u0, z0 - zh), (-ph, u1, z1 - zh), edge, DOOR, tex='door')
    if full:
        R = z1 - zh - 0.003
        ang = np.linspace(0, np.pi / 2, 10)
        sector = [(-t - ph, 0.0)] + [(-t - ph - R * np.sin(a), R * np.cos(a)) for a in ang]
        for u in (u0 + 0.004, u1 - 0.010, (u0 + u1) / 2):
            parts.append(Part('door', prism(sector, u, u + 0.006, 1), brown, OCCLUDER, None, 'box'))
        add('door', (-t - ph - R, u0 + 0.004, -0.004), (-t - ph, u1 - 0.004, 0.002), brown)
    pts = scene.loop_points(P) - np.array([ph, 0, zh])
    anchor = np.array([-ph, 0, P['loop_za'] - zh])
    parts += loop_parts(P, 'loop', pts, anchor, P['loop_r'] * (0.75 if full else 0.9))   # thin in the videos
    if full:  # the handle of the lower door, fixed to the box
        q = dict(P, loop_za=0.092, loop_u=0.12, loop_p=0.025, loop_droop=0.004, loop_w=0.045)
        parts += loop_parts(P, 'box', scene.loop_points(q), np.zeros(3), 0.0022)
    return parts


def robot_parts(full=False):
    """The arm (Moss): servo blocks and U brackets in black, orange jaws. +y of a link faces the camera."""
    r = scene.ROBOT
    black, black2, orange = (20, 18, 17), (29, 26, 24), (32, 72, 205)
    metal, label = (125, 122, 118), (40, 78, 96)
    parts = []

    def box(body, lo, hi, color=black):
        parts.append(Part(body, box_mesh(lo, hi), color))

    def disc(body, x, z, y, rad, color=metal, thick=0.0012):
        ang = np.linspace(0, 2 * np.pi, 9)[:-1]
        parts.append(Part(body, prism([(x + rad * np.cos(a), z + rad * np.sin(a)) for a in ang], y - thick, y, 1), color))

    def cluster(body, x, z, y):  # four screws round a centre hole, as on every bracket
        for dx, dz in ((-0.0065, 0), (0.0065, 0), (0, -0.0065), (0, 0.0065)):
            disc(body, x + dx, z + dz, y, 0.0018)

    def horn(body, x, z, y):  # white servo horn with its screws
        disc(body, x, z, y, 0.0088, (150, 146, 142))
        for dx, dz in ((0, 0), (0.0055, 0.001), (-0.001, 0.0058), (-0.0045, -0.002)):
            disc(body, x + dx, z + dz, y + 0.0014, 0.0021, (105, 100, 95))

    jaw_p, fix_p = scene.gripper_pieces(0.0)
    piv = np.array([r['pu'], r['pw'], r['pv']])
    for body, pieces, off in (('jaw', jaw_p, piv), ('hand', fix_p, np.zeros(3))):
        for outline, hw, wc in pieces:
            poly = hull2d([(u - off[0], v - off[2]) for u, v in outline])
            parts.append(Part(body, prism(poly, wc - hw - off[1], wc + hw - off[1], 1), orange))
    box('hand', (-0.033, -0.010, -0.004), (-0.004, 0.022, 0.021), black2)     # wrist-roll servo
    box('hand', (0.006, -0.013, 0.002), (0.040, 0.015, 0.020), (15, 15, 15))  # gripper servo seen through the jaw
    # wrist link
    box('wrist', (-0.014, -0.019, -0.006), (0.008, 0.015, 0.030))
    box('wrist', (-0.017, -0.017, 0.030), (0.011, 0.013, 0.052), black2)
    # forearm: servo at the elbow, two side plates, a cross piece
    box('fore', (-0.012, -0.018, -0.014), (0.044, 0.012, 0.014), black2)
    for y in (-0.019, 0.011):
        box('fore', (0.040, y, -0.0135), (r['L3'] * 0.66, y + 0.006, 0.0135))
        box('fore', (r['L3'] * 0.66, y + 0.0005, -0.0125), (r['L3'] + 0.011, y + 0.0055, 0.0125), black2)
    box('fore', (0.072, -0.018, -0.011), (0.082, 0.015, 0.011))
    # upper arm
    for y in (-0.020, 0.012):
        box('upper', (-0.011, y, -0.0135), (r['L2'] * 0.62, y + 0.006, 0.0135))
    box('upper', (r['L2'] * 0.60, -0.019, -0.015), (r['L2'] + 0.012, 0.015, 0.015), black2)
    box('upper', (0.040, -0.019, -0.011), (0.052, 0.015, 0.011))
    # turret with the shoulder servo, and the fixed base with its two clamps
    box('turret', (r['r2'] - 0.020, -0.022, 0.043), (r['r2'] + 0.018, 0.015, r['h2'] + 0.016), black2)
    box('turret', (-0.018, -0.026, 0.033), (0.040, 0.022, 0.043))
    base = np.array([r['Rx'], r['Ry'], -0.005])   # the clamped base shows slightly below the table line
    for lo, hi in (((-0.028, -0.020, 0.0), (0.026, 0.020, 0.033)), ((0.030, -0.018, 0.0), (0.056, -0.004, 0.012)),
                   ((0.046, -0.020, 0.0), (0.060, 0.006, 0.030)), ((-0.047, -0.016, 0.0), (-0.034, 0.010, 0.038)),
                   ((-0.040, -0.022, 0.026), (-0.028, 0.010, 0.032))):
        parts.append(Part(None, box_mesh(base + lo, base + hi), black))
    if full:
        for du, dv in ((-0.0045, 0.0045), (0.0045, 0.0045), (-0.0045, -0.0045), (0.0045, -0.0045)):
            disc('jaw', du, dv, 0.0022, 0.0022)
        for u in (0.050, 0.064, 0.078, 0.092):
            disc('jaw', u - piv[0], 0.004 + (0.092 - u) * 0.3 - piv[2], 0.0112 - piv[1], 0.0013, (20, 40, 110))
            disc('hand', u, -0.024 + (u - 0.05) * 0.2, 0.0122, 0.0013, (20, 40, 110))
        horn('upper', 0.0, 0.0, 0.0195)
        horn('fore', 0.0, 0.0, 0.0168)
        horn('wrist', 0.0, 0.0, 0.0182)
        for x in (0.36, 0.56):
            cluster('upper', r['L2'] * x + 0.006, 0.0, 0.0192)
            cluster('fore', r['L3'] * x + 0.012, 0.0, 0.0182)
        box('upper', (r['L2'] * 0.76, 0.0150, -0.005), (r['L2'] * 0.88, 0.0156, 0.005), label)
        box('turret', (r['r2'] - 0.005, 0.0150, 0.054), (r['r2'] + 0.004, 0.0156, 0.068), label)
        box('fore', (0.022, 0.0120, -0.005), (0.034, 0.0126, 0.005), label)
        for p in (base + (0.008, -0.023, 0.020), base + (-0.008, -0.023, 0.012)):
            parts.append(Part(None, box_mesh(p, p + (0.004, 0.003, 0.004)), metal))
        wire = [(-0.02, 0.0, 0.02), (-0.045, 0.0, 0.028), (-0.048, 0.0, 0.0), (-0.035, 0.0, -0.014), (-0.008, 0.0, -0.012)]
        for p, q in zip(wire[:-1], wire[1:]):
            parts.append(Part('hand', tube(p, q, 0.0011, 4), (105, 100, 100)))
        cable = [(-0.02, -0.01, 0.045), (-0.035, -0.01, 0.075), (-0.022, -0.01, 0.102), (0.0, -0.01, 0.094)]
        for p, q in zip(cable[:-1], cable[1:]):
            parts.append(Part('turret', tube(np.add(p, (r['r2'] - 0.004, 0, 0)), np.add(q, (r['r2'] - 0.004, 0, 0)), 0.0016, 4), (30, 30, 120)))
    return parts


# ---------------------------------------------------------------- rasteriser
def world_vertices(mesh, xpos, xmat):
    V, T, pid, vbody = mesh
    W = V.copy()
    for b in np.unique(vbody):
        if b >= 0:
            m = vbody == b
            W[m] = V[m] @ xmat[b].T + xpos[b]
    return W


def raster(xy, iz, window):
    """Z-buffer. xy (n,3,2) pixel corners, iz (n,3) inverse depth, window (x0, y0, x1, y1).

    Returns an image of the window holding the index of the nearest triangle (-1 = none)."""
    x0, y0, x1, y1 = window
    w, h = max(x1 - x0, 0), max(y1 - y0, 0)
    tri = np.full(w * h, -1, np.int32)
    if not w or not h or not len(xy):
        return tri.reshape(h, w)
    X, Y = xy[:, :, 0], xy[:, :, 1]
    e1x, e1y = X[:, 1] - X[:, 0], Y[:, 1] - Y[:, 0]
    e2x, e2y = X[:, 2] - X[:, 0], Y[:, 2] - Y[:, 0]
    det = e1x * e2y - e1y * e2x
    ok = np.abs(det) > 1e-9
    inv = 1.0 / np.where(ok, det, 1.0)
    # inverse depth is affine on the screen: iz = A x + B y + C
    d1, d2 = iz[:, 1] - iz[:, 0], iz[:, 2] - iz[:, 0]
    A = (d1 * e2y - d2 * e1y) * inv
    B = (d2 * e1x - d1 * e2x) * inv
    C = iz[:, 0] - A * X[:, 0] - B * Y[:, 0]
    # scan conversion: corners sorted by y, one span per image row
    o = np.argsort(Y, axis=1)
    r = np.arange(len(xy))[:, None]
    X, Y = X[r, o], Y[r, o]
    top = np.clip(np.ceil(Y[:, 0] - 1e-7), y0, y1).astype(np.int64)
    bot = np.clip(np.floor(Y[:, 2] + 1e-7) + 1, y0, y1).astype(np.int64)
    rows = np.where(ok, np.maximum(bot - top, 0), 0)
    if not rows.sum():
        return tri.reshape(h, w)
    ti = np.repeat(np.arange(len(xy)), rows)
    py = np.arange(len(ti)) - np.repeat(np.cumsum(rows) - rows, rows) + top[ti]
    safe = lambda v: np.where(np.abs(v) < 1e-9, 1.0, v)
    slope_long = (X[:, 2] - X[:, 0]) / safe(Y[:, 2] - Y[:, 0])
    slope_up = (X[:, 1] - X[:, 0]) / safe(Y[:, 1] - Y[:, 0])
    slope_low = (X[:, 2] - X[:, 1]) / safe(Y[:, 2] - Y[:, 1])
    xa = X[ti, 0] + (py - Y[ti, 0]) * slope_long[ti]
    xb = np.where(py < Y[ti, 1], X[ti, 0] + (py - Y[ti, 0]) * slope_up[ti], X[ti, 1] + (py - Y[ti, 1]) * slope_low[ti])
    left = np.clip(np.ceil(np.minimum(xa, xb) - 1e-7), x0, x1).astype(np.int64)
    right = np.clip(np.floor(np.maximum(xa, xb) + 1e-7) + 1, x0, x1).astype(np.int64)
    n = np.maximum(right - left, 0)
    if not n.sum():
        return tri.reshape(h, w)
    ri = np.repeat(np.arange(len(ti)), n)
    px = np.arange(len(ri)) - np.repeat(np.cumsum(n) - n, n) + left[ri]
    t, py = ti[ri], py[ri]
    depth = A[t] * px + B[t] * py + C[t]
    idx = (py - y0) * w + (px - x0)
    zbuf = np.zeros(w * h)
    np.maximum.at(zbuf, idx, depth)
    win = depth >= zbuf[idx]
    tri[idx[win]] = t[win]
    return tri.reshape(h, w)


def facing(xy):
    """Twice the signed screen area; positive for triangles of an outward-wound mesh that face the camera."""
    return -((xy[:, 1, 0] - xy[:, 0, 0]) * (xy[:, 2, 1] - xy[:, 0, 1]) -
             (xy[:, 1, 1] - xy[:, 0, 1]) * (xy[:, 2, 0] - xy[:, 0, 0]))


class MaskRenderer:
    """Visible part of the upper door: the door panel minus everything nearer to the camera."""

    def __init__(self, P):
        parts = object_parts(P) + robot_parts()
        self.mesh = merge(parts)
        oid = np.array([p.oid for p in parts])
        self.is_door = oid[self.mesh[2]] == DOOR

    def __call__(self, xpos, xmat):
        W = world_vertices(self.mesh, xpos, xmat)
        T = self.mesh[1]
        uv, z = scene.project(W)
        xy, zz = uv[T], z[T]
        door = xy[self.is_door]
        x0, y0 = np.floor(door.reshape(-1, 2).min(0)).astype(int)
        x1, y1 = np.ceil(door.reshape(-1, 2).max(0)).astype(int) + 1
        win = (max(x0, 0), max(y0, 0), min(x1, 640), min(y1, 480))
        out = np.zeros((480, 640), bool)
        if win[2] <= win[0] or win[3] <= win[1]:
            return out
        lo, hi = xy.min(1), xy.max(1)
        near = (zz > 0.05).all(1) & (hi[:, 0] >= win[0]) & (lo[:, 0] <= win[2]) & (hi[:, 1] >= win[1]) & (lo[:, 1] <= win[3])
        sel = np.nonzero(near & (facing(xy) > 0))[0]
        tri = raster(xy[sel], 1.0 / zz[sel], win)
        hit = tri >= 0
        out[win[1]:win[3], win[0]:win[2]][hit] = self.is_door[sel][tri[hit]]
        return out


def door_masks(P, states, frames=None):
    R = MaskRenderer(P)
    n = len(states['theta'])
    out = np.zeros((n, 480, 640), bool)
    for k in (range(n) if frames is None else frames):
        out[k] = R(states['xpos'][k], states['xmat'][k])
    return out
