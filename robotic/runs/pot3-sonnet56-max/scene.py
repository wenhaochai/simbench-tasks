"""Fitted constants and triangle meshes of the scene.

World = robot frame, unit 0.1 m (like robot.npz), z up, x to the right in the picture, y away from the camera.
All numbers marked FIT were fitted to the three dev videos (screw tracks of the gripper, pot silhouettes,
picked image features); none of them depends on the video being simulated.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from raster import Camera

# ---------------------------------------------------------------- camera (FIT)
CAMERA = Camera(Rotation.from_rotvec([1.94058, 0.30330, -0.17745]).as_matrix(), [-4.26663, 0.57574, 12.62641],
                420.138, 423.257, 126.679, 123.245, -0.1893)
TIME_LAG = -0.027            # s, video frame k shows the robot at t[k] + TIME_LAG

# ---------------------------------------------------------------- gripper (FIT)
E_AXIS = np.array([1.0, 0.0, 0.0])                                  # fingers move along this
A_AXIS = np.array([0.0, np.sin(np.radians(20)), -np.cos(np.radians(20))])   # approach direction (down)
N_AXIS = np.cross(E_AXIS, A_AXIS)                                   # away from the camera
TOOL_OFFSET = -0.51123 * A_AXIS - 0.28958 * N_AXIS                  # recorded position -> between the finger tips
ORIENTATION = (180.0, -20.0, 90.0)                                  # usual state[3:6] * 100: roll, pitch, yaw, degrees
FINGER_K, FINGER_T = 0.05568, 0.03667                               # finger centre offset = K * opening + T
FINGER_THICK, FINGER_WIDTH, FINGER_LEN = 0.060, 0.20, 0.60
SCREWS = [(-0.40, 1.53), (-0.43, 1.34), (-0.43, 1.00), (0.40, 1.53), (0.43, 1.34), (0.43, 1.00)]   # (along e, above tips)

# ---------------------------------------------------------------- pot (FIT)
POT = dict(R=0.588, Rb=0.511, H=0.617, band_out=0.034, band_z=0.503, band_h=0.160,
           handle_len=0.170, handle_half=0.171, wall=0.040, floor=0.060)

# ---------------------------------------------------------------- kitchen (FIT)
Z_COUNTER = 1.357
Z_STOVE = 1.417
STOVE = (0.70, 2.76, 0.88, 3.65)        # x0 x1 y0 y1
SINK = (4.05, 6.36, 1.13, 3.08)         # opening x0 x1 y0 y1
SINK_DEPTH = 0.720
Z_FLOOR = -4.6
HOME = (0.9, 2.0, 2.0), 4.0                 # where the robot waits: state position and gripper opening
SINK_INSET = 0.10                       # how much smaller the floor is than the opening, per side
SINK_CORNER = 0.28
COUNTER = (-0.45, 7.05, 0.38, 4.22)
BURNERS = [(1.64, 1.72, 0.48), (1.62, 3.02, 0.48)]
FAUCET_XY = (5.21, 3.66)
WALL_Y = 4.25
PANEL = (-0.064, 0.064, 2.50, 4.22)   # the upright wooden side panel


def hand_turn(state):
    """how each row of state turns the hand away from its usual orientation (below 0.5 degrees = sensor noise)"""
    R = Rotation.from_euler('xyz', np.atleast_2d(state)[:, 3:6] * 100.0, degrees=True)
    rv = (R * Rotation.from_euler('xyz', ORIENTATION, degrees=True).inv()).as_rotvec()
    angle = np.linalg.norm(rv, axis=1, keepdims=True)
    return Rotation.from_rotvec(rv * np.clip(angle - np.radians(0.5), 0, None) / np.maximum(angle, 1e-12))


# ================================================================ mesh helpers
class Mesh:
    def __init__(self):
        self.v, self.f, self.c, self.g, self.n = [], [], [], [], 0

    def add(self, verts, faces, colour, group=0):
        verts = np.asarray(verts, float)
        faces = np.asarray(faces, int)
        self.v.append(verts)
        self.f.append(faces + self.n)
        self.c.append(np.tile(np.asarray(colour, float), (len(faces), 1)))
        self.g.append(np.full(len(faces), group))
        self.n += len(verts)
        return self

    def done(self):
        if not self.v:
            return np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3)), np.zeros(0, int)
        return np.vstack(self.v), np.vstack(self.f), np.vstack(self.c), np.concatenate(self.g)


def grid(origin, du, dv, nu, nv):
    """flat rectangle split into nu*nv cells (keeps lens distortion accurate)"""
    o, du, dv = np.asarray(origin, float), np.asarray(du, float), np.asarray(dv, float)
    a, b = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    v = o + a.reshape(-1, 1) * du + b.reshape(-1, 1) * dv
    i = (np.arange(nv)[:, None] * (nu + 1) + np.arange(nu)[None, :]).ravel()
    f = np.vstack([np.c_[i, i + 1, i + nu + 2], np.c_[i, i + nu + 2, i + nu + 1]])
    return v, f


def rect(mesh, origin, du, dv, colour, group=0, cell=0.35):
    nu = max(1, int(np.ceil(np.linalg.norm(du) / cell)))
    nv = max(1, int(np.ceil(np.linalg.norm(dv) / cell)))
    mesh.add(*grid(origin, du, dv, nu, nv), colour, group)


def loft(rings, closed=True):
    """triangles joining consecutive rings of equal length"""
    rings = [np.asarray(r, float) for r in rings]
    m = len(rings[0])
    v = np.vstack(rings)
    faces = []
    for k in range(len(rings) - 1):
        for i in range(m if closed else m - 1):
            j = (i + 1) % m
            a, b, c, d = k * m + i, k * m + j, (k + 1) * m + j, (k + 1) * m + i
            faces += [(a, b, c), (a, c, d)]
    return v, np.array(faces)


def circle(cx, cy, r, z, m=40):
    th = np.arange(m) * 2 * np.pi / m
    return np.c_[cx + r * np.cos(th), cy + r * np.sin(th), np.full(m, z)]


def disk(mesh, cx, cy, r, z, colour, group=0, m=40, r_in=0.0):
    mesh.add(*loft([circle(cx, cy, r_in if r_in else 1e-4, z, m), circle(cx, cy, r, z, m)]), colour, group)


def tube(mesh, path, radius, colour, group=0, m=16, caps=True):
    """swept circle along a polyline; radius may be one number or one per point"""
    path = np.asarray(path, float)
    radius = np.broadcast_to(radius, len(path))
    rings, prev = [], None
    for i, p in enumerate(path):
        t = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]
        t = t / np.linalg.norm(t)
        ref = prev if prev is not None else (np.array([1.0, 0, 0]) if abs(t[0]) < 0.9 else np.array([0, 1.0, 0]))
        u = ref - t * (ref @ t)
        u /= np.linalg.norm(u)
        prev = u
        w = np.cross(t, u)
        th = np.arange(m) * 2 * np.pi / m
        rings.append(p + radius[i] * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * w))
    if caps:
        rings = [np.tile(path[0], (m, 1))] + rings + [np.tile(path[-1], (m, 1))]
    mesh.add(*loft(rings), colour, group)


def box(mesh, centre, half, colour, group=0, axes=None):
    axes = np.eye(3) if axes is None else np.asarray(axes, float)
    s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    v = np.asarray(centre, float) + (s * half) @ axes
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    mesh.add(v, f, colour, group)


def round_rect(x0, x1, y0, y1, r, z, n=6):
    pts = []
    for cx, cy, a0 in ((x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270)):
        for a in np.radians(a0 + np.linspace(0, 90, n + 1)):
            pts.append((cx + r * np.cos(a), cy + r * np.sin(a), z))
    return np.array(pts)


def resample_ring(ring, m):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([ring, ring[:1]]), axis=0), axis=1))]
    s = np.linspace(0, d[-1], m, endpoint=False)
    closed = np.vstack([ring, ring[:1]])
    return np.stack([np.interp(s, d, closed[:, i]) for i in range(3)], 1)


# ================================================================ pot
BLUE, BLUE_IN, WOOD_BAND = (122, 152, 160), (96, 124, 134), (212, 178, 156)


def pot_mesh():
    """pot in its own frame: origin at the centre of the base, handles along +-x"""
    p, m = POT, 48
    R, Rb, H, w, fl = p['R'], p['Rb'], p['H'], p['wall'], p['floor']
    mesh = Mesh()
    profile = [(Rb * 0.6, 0.0), (Rb, 0.0), ((R + Rb) / 2 + 0.3 * (R - Rb), 0.07), (R, 0.2), (R, H)]
    disk(mesh, 0, 0, Rb * 0.6, 0.0, BLUE, m=m)
    mesh.add(*loft([circle(0, 0, r, z, m) for r, z in profile]), BLUE)
    mesh.add(*loft([circle(0, 0, R, H, m), circle(0, 0, R - w, H, m)]), (138, 170, 178))       # rim
    mesh.add(*loft([circle(0, 0, R - w, H, m), circle(0, 0, R - w, fl + 0.05, m), circle(0, 0, R - w - 0.06, fl, m)]), BLUE_IN)
    disk(mesh, 0, 0, R - w - 0.06, fl, BLUE_IN, m=m)
    z0, z1, Ro = p['band_z'] - p['band_h'] / 2, p['band_z'] + p['band_h'] / 2, R + p['band_out']
    mesh.add(*loft([circle(0, 0, R, z0, m), circle(0, 0, Ro, z0, m), circle(0, 0, Ro, z1, m), circle(0, 0, R, z1, m)]), WOOD_BAND)
    for s in (1, -1):                                       # two wooden handles
        L, hw = p['handle_len'], p['handle_half']
        outline = [(R - 0.02, -hw), (R + 0.7 * L, -0.85 * hw), (R + L, -0.5 * hw), (R + L, 0.5 * hw),
                   (R + 0.7 * L, 0.85 * hw), (R - 0.02, hw)]
        lo = np.array([(s * x, s * y, p['band_z'] - p['band_h'] * 0.45) for x, y in outline])
        hi = lo + (0, 0, p['band_h'] * 0.9)
        mesh.add(*loft([lo, hi]), WOOD_BAND)
        for ring in (lo, hi):
            mesh.add(ring, [(0, i, i + 1) for i in range(1, len(ring) - 1)], (222, 190, 168))
    return mesh.done()


# ================================================================ static kitchen
WOOD, WOOD_DARK, WHITE = (226, 190, 158), (168, 140, 115), (238, 242, 240)
STEEL, STEEL_DARK, DARK_WALL = (92, 100, 106), (62, 70, 76), (50, 62, 68)
# surface groups; used when textures are taken from the first frame
G_WALL, G_PANEL, G_COUNTER, G_STOVE, G_SINK, G_FAUCET, G_CAB, G_CABDARK, G_HANDLE, G_FLOOR, G_SIDE = range(1, 12)


def static_mesh():
    m = Mesh()
    x0, x1, y0, y1 = COUNTER
    sx0, sx1, sy0, sy1 = SINK
    zc = Z_COUNTER
    # counter top: four strips around the sink plus rounded corner fillets
    for ax0, ax1, ay0, ay1 in ((x0, sx0, y0, y1), (sx1, x1, y0, y1), (sx0, sx1, y0, sy0), (sx0, sx1, sy1, y1)):
        rect(m, (ax0, ay0, zc), (ax1 - ax0, 0, 0), (0, ay1 - ay0, 0), WOOD, G_COUNTER)
    r = SINK_CORNER
    for cx, cy, a0, qx, qy in ((sx1 - r, sy1 - r, 0, sx1, sy1), (sx0 + r, sy1 - r, 90, sx0, sy1),
                              (sx0 + r, sy0 + r, 180, sx0, sy0), (sx1 - r, sy0 + r, 270, sx1, sy0)):
        arc = [(cx + r * np.cos(a), cy + r * np.sin(a), zc) for a in np.radians(a0 + np.linspace(0, 90, 7))]
        m.add([(qx, qy, zc)] + arc, [(0, i, i + 1) for i in range(1, 7)], WOOD, G_COUNTER)
    rect(m, (x0, y0, zc - 0.17), (x1 - x0, 0, 0), (0, 0, 0.17), (214, 196, 176), G_COUNTER)
    # stove plate and burners
    a0, a1, b0, b1 = STOVE
    zs = Z_STOVE
    rect(m, (a0, b0, zs), (a1 - a0, 0, 0), (0, b1 - b0, 0), (36, 46, 52), G_STOVE)
    rect(m, (a0, b0, zc), (a1 - a0, 0, 0), (0, 0, zs - zc), (70, 78, 82), G_STOVE)
    rect(m, (a1, b0, zc), (0, b1 - b0, 0), (0, 0, zs - zc), (70, 78, 82), G_STOVE)
    for cx, cy, br in BURNERS:
        disk(m, cx, cy, br + 0.015, zs + 0.002, (104, 114, 122), G_STOVE, r_in=br - 0.015)
        disk(m, cx, cy, 0.27, zs + 0.003, (132, 42, 55), G_STOVE)
        disk(m, cx, cy, 0.15, zs + 0.004, (168, 50, 62), G_STOVE, r_in=0.11)
    for dy in (2.19, 2.54):
        disk(m, 2.37, dy, 0.06, zs + 0.003, (190, 60, 70), G_STOVE, m=10)
    # sink: metal lip, sloped walls, floor
    lip = resample_ring(round_rect(sx0 - 0.04, sx1 + 0.04, sy0 - 0.04, sy1 + 0.04, r + 0.03, zc + 0.006), 64)
    top = resample_ring(round_rect(sx0, sx1, sy0, sy1, r, zc + 0.012), 64)
    mid = resample_ring(round_rect(sx0 + 0.6 * SINK_INSET, sx1 - 0.6 * SINK_INSET, sy0 + 0.6 * SINK_INSET,
                                   sy1 - 0.6 * SINK_INSET, r, zc - SINK_DEPTH + 0.12), 64)
    low = resample_ring(round_rect(sx0 + SINK_INSET, sx1 - SINK_INSET, sy0 + SINK_INSET, sy1 - SINK_INSET, r, zc - SINK_DEPTH), 64)
    m.add(*loft([lip, top]), (120, 128, 134), G_SINK)
    m.add(*loft([top, mid]), STEEL_DARK, G_SINK)
    m.add(*loft([mid, low]), STEEL, G_SINK)
    centre = low.mean(0)
    m.add(np.vstack([centre, low]), [(0, 1 + i, 1 + (i + 1) % 64) for i in range(64)], STEEL, G_SINK)
    disk(m, centre[0], centre[1], 0.18, zc - SINK_DEPTH + 0.004, (45, 52, 58), G_SINK)
    # faucet
    fx, fy = FAUCET_XY
    tube(m, [(fx, fy, zc), (fx, fy, zc + 0.06)], 0.30, STEEL, G_FAUCET)
    tube(m, [(fx, fy, zc), (fx, fy, zc + 0.95)], 0.19, STEEL, G_FAUCET)
    arc = [(fx, fy, zc + 0.95), (fx - 0.02, fy, zc + 1.55)]
    for a in np.linspace(0, np.pi, 9):
        arc.append((fx - 0.02 - 0.1 * (1 - np.cos(a)) / 2, fy - 0.33 * (1 - np.cos(a)), zc + 1.55 + 0.25 * np.sin(a)))
    arc.append((fx - 0.14, fy - 0.68, zc + 1.05))
    tube(m, arc, 0.11, STEEL, G_FAUCET)
    tube(m, [(fx + 0.1, fy, zc + 0.52), (fx + 0.42, fy - 0.05, zc + 0.52)], 0.12, (110, 118, 124), G_FAUCET)
    tube(m, [(fx + 0.40, fy - 0.05, zc + 0.32), (fx + 0.44, fy - 0.05, zc + 0.85)], 0.05, (125, 134, 140), G_FAUCET)
    # back wall, floor, left side panel
    rect(m, (-7, WALL_Y, Z_FLOOR), (21, 0, 0), (0, 0, 14.6), DARK_WALL, G_WALL, cell=0.8)
    rect(m, (-7, -4.0, Z_FLOOR), (21, 0, 0), (0, WALL_Y + 4.0, 0), (120, 118, 114), G_FLOOR, cell=0.8)
    px0, px1, py0, py1 = PANEL
    rect(m, (px1, py0, zc), (0, py1 - py0, 0), (0, 0, 4.2), WOOD_DARK, G_PANEL)
    rect(m, (px0, py0, zc), (px1 - px0, 0, 0), (0, 0, 4.2), (196, 165, 138), G_PANEL)
    # cabinet: white front, oven window, handles, wooden sides and legs
    yf, zb = 0.50, -2.45
    rect(m, (x0 + 0.8, yf, zb), (6.95 - x0 - 0.8, 0, 0), (0, 0, zc - 0.17 - zb), WHITE, G_CAB)
    rect(m, (x0, yf - 0.02, zb - 0.1), (0.8, 0, 0), (0, 0, zc - 0.07 - zb), (172, 146, 122), G_SIDE)
    rect(m, (6.95, yf, zb), (0.16, 0, 0), (0, 0, zc - 0.17 - zb), (214, 188, 162), G_SIDE)
    rect(m, (7.11, yf, -4.6), (0, WALL_Y - yf, 0), (0, 0, zc - 0.17 + 4.6), (206, 176, 150), G_SIDE)
    rect(m, (x0, yf, -4.6), (0, WALL_Y - yf, 0), (0, 0, zc - 0.17 + 4.6), (176, 150, 126), G_SIDE)
    rect(m, (x0 + 0.8, yf, zb - 0.18), (6.95 - x0 - 0.8, 0, 0), (0, 0, 0.18), (222, 196, 170), G_SIDE)
    for lx in (x0 + 0.05, 6.75):
        for ly in (yf, WALL_Y - 0.4):
            box(m, (lx + 0.17, ly + 0.17, -3.55), (0.17, 0.17, 1.05), (110, 108, 104), G_SIDE)
    rect(m, (3.45, yf - 0.006, zb), (0.05, 0, 0), (0, 0, 3.25), (150, 154, 156), G_CAB)
    rect(m, (1.06, yf - 0.008, -1.62), (1.87, 0, 0), (0, 0, 1.91), (128, 108, 92), G_CABDARK)
    rect(m, (1.06, yf - 0.012, -0.62), (1.87, 0, 0), (0, 0, 0.30), (206, 196, 184), G_CABDARK)
    for hx0, hx1, hz in ((1.25, 2.63, 0.45), (4.34, 5.85, 0.42)):
        tube(m, [(hx0, yf, hz), (hx0, yf - 0.22, hz), (hx1, yf - 0.22, hz - 0.03), (hx1, yf, hz - 0.03)], 0.085, (98, 106, 114), G_HANDLE, m=10)
    return m.done()


# ================================================================ robot
def finger_centres(tip, opening):
    f = FINGER_K * opening + FINGER_T
    return tip - f * E_AXIS, tip + f * E_AXIS


def rounded_slab(mesh, origin, e_half, h0, h1, n0, n1, radius, colour, group=0):
    """box with rounded outline in the (e, up) plane, used for the white hand body"""
    up = -A_AXIS
    outline = round_rect(-e_half, e_half, h0, h1, radius, 0.0, 5)[:, :2]
    ring = lambda n, s: np.array([origin + E_AXIS * x * s + up * ((y - (h0 + h1) / 2) * s + (h0 + h1) / 2) + N_AXIS * n
                                  for x, y in outline])
    rings = [ring(n0, 0.001), ring(n0, 0.93), ring(n0 + 0.05, 1.0), ring(n1 - 0.08, 1.0), ring(n1, 0.85), ring(n1, 0.001)]
    mesh.add(*loft(rings), colour, group)


def robot_mesh(tip, opening, turn=None):
    """hand, fingers, wrist and arm with the finger tips centred on `tip`, turned about it by `turn`"""
    m = Mesh()
    up, E, N = -A_AXIS, E_AXIS, N_AXIS
    axes = np.stack([E, up, N])
    for side, c in zip((-1, 1), finger_centres(tip, opening)):
        box(m, c + up * 0.15, (FINGER_THICK / 2, 0.15, FINGER_WIDTH / 2), (30, 30, 36), axes=axes)
        box(m, c + up * 0.45 + E * side * 0.04, (0.055, 0.19, 0.13), (38, 38, 44), axes=axes)
        box(m, c + up * 0.19 - E * side * 0.036, (0.008, 0.15, 0.085), (96, 100, 108), axes=axes)
    box(m, tip + up * 0.62, (0.45, 0.07, 0.17), (42, 42, 48), axes=axes)
    rounded_slab(m, tip, 0.55, 0.62, 1.70, -0.22, 0.36, 0.22, (228, 234, 246))
    for e, h in SCREWS:
        c = tip + E * e + up * h - N * 0.228
        tube(m, [c, c - N * 0.012], 0.032, (96, 102, 114), m=8)
    mid = tip + N * 0.07
    tube(m, [mid + up * 1.66, mid + up * 1.75], 0.43, (48, 48, 52), m=24)
    tube(m, [mid + up * 1.75, mid + up * 2.52], 0.41, (196, 190, 186), m=24)
    tube(m, [mid + up * 2.12, mid + up * 2.18], 0.425, (214, 210, 206), m=24)
    wrist = mid + up * 2.52
    top = wrist + up * 1.15
    tube(m, [wrist, top], 0.43, (232, 238, 248), m=24)
    # the rounded joint that hangs beside the wrist in the picture, and the link from it to the base
    a = mid + up * 3.0 + np.array([-0.57, 0.13, 0.18])
    b = mid + up * 3.0 + np.array([-1.18, -0.15, -0.31])
    tube(m, [b + (b - a) * 0.45, b + (b - a) * 0.28, b, a, top - up * 0.1], [0.10, 0.34, 0.46, 0.52, 0.45],
         (228, 235, 246), m=20)
    tube(m, [top - up * 0.2, top + up * 0.6 + np.array([-0.3, 0.2, 0.1]), np.array([-1.6, 3.2, 7.5])], [0.45, 0.48, 0.45],
         (222, 230, 242), m=18)
    V, F, C, G = m.done()
    if turn is not None and turn.magnitude() > 0:
        V = tip + turn.apply(V - tip)
    return V, F, C, G
