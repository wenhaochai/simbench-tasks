"""Triangle meshes of the pot, the gripper and arm, and the kitchen (robot units).
Every mesh is (triangles (n,3,3), colours (n,3) in BGR)."""
import numpy as np
import params as P

TEAL = (168, 156, 122)
TEAL_IN = (140, 128, 98)
TAN = (150, 180, 208)
WHITE = (248, 244, 236)
SILVER = (172, 170, 170)
BLACK = (56, 52, 48)
WOOD = (150, 182, 214)
WOOD_SIDE = (120, 140, 160)
STEEL = (118, 112, 104)
CAB = (246, 248, 248)
WALL = (58, 50, 42)


class Mesh:
    def __init__(self):
        self.t, self.c = [], []

    def tri(self, a, b, c, col):
        self.t.append((a, b, c))
        self.c.append(col)

    def quad(self, a, b, c, d, col):
        self.tri(a, b, c, col)
        self.tri(a, c, d, col)

    def box(self, lo, hi, col, R=None, o=None):
        x0, y0, z0 = lo
        x1, y1, z1 = hi
        v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                      [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
        if R is not None:
            v = v @ np.asarray(R).T
        if o is not None:
            v = v + o
        for f in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            self.quad(v[f[0]], v[f[1]], v[f[2]], v[f[3]], col)

    def revolve(self, profile, cols, n=32, centre=(0, 0, 0)):
        """profile: [(r, z)], cols: one colour per segment of the profile."""
        a = np.linspace(0, 2*np.pi, n+1)
        ring = lambda r, z: np.stack([r*np.cos(a), r*np.sin(a), np.full(n+1, z)], 1) + centre
        for (r0, z0), (r1, z1), col in zip(profile[:-1], profile[1:], cols):
            p, q = ring(r0, z0), ring(r1, z1)
            for i in range(n):
                if r0 > 1e-6:
                    self.tri(p[i], p[i+1], q[i+1], col)
                if r1 > 1e-6:
                    self.tri(p[i], q[i+1], q[i], col)

    def tube(self, p0, p1, r0, r1, col, n=24, caps=True):
        p0, p1 = np.array(p0, float), np.array(p1, float)
        d = p1 - p0
        d /= np.linalg.norm(d)
        u = np.cross(d, [0, 0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0, 0])
        u /= np.linalg.norm(u)
        w = np.cross(d, u)
        a = np.linspace(0, 2*np.pi, n+1)
        c = np.cos(a)[:, None]*u + np.sin(a)[:, None]*w
        p, q = p0 + r0*c, p1 + r1*c
        for i in range(n):
            self.quad(p[i], p[i+1], q[i+1], q[i], col)
            if caps:
                self.tri(p0, p[i+1], p[i], col)
                self.tri(p1, q[i], q[i+1], col)

    def arrays(self):
        return np.array(self.t, float).reshape(-1, 3, 3), np.array(self.c, float).reshape(-1, 3)


def pot(colors=None):
    """Pot in its own frame: origin in the middle of the bottom, tabs along x."""
    col = dict(body=TEAL, inner=TEAL_IN, band=TAN)
    col.update(colors or {})
    R, H, w, b = P.POT_R, P.POT_H, P.POT_WALL, P.POT_BAND
    z0, z1 = P.BAND_Z_DRAWN[0]*H, P.BAND_Z_DRAWN[1]*H
    m = Mesh()
    body, inner, band = col['body'], col['inner'], col['band']
    m.revolve([(0, 0), (R*0.88, 0), (R*0.965, 0.04), (R, 0.13), (R, z0), (R+b, z0), (R+b, z1), (R, z1), (R, H), (R-w, H), (R-w, 0.1), (0, 0.1)],
              [body, body, body, body, band, band, band, body, body, inner, inner])
    for s in (1, -1):
        r0, r1 = R*0.96, R + P.TAB_LEN
        w0, w1 = P.TAB_W, P.TAB_W*0.75
        za, zb = P.TAB_Z[0]*H, P.TAB_Z[1]*H
        v = lambda r, y, z: np.array([s*r, s*y, z])
        lo = [v(r0, -w0, za), v(r1, -w1, za), v(r1, w1, za), v(r0, w0, za)]
        hi = [v(r0, -w0, zb), v(r1, -w1, zb), v(r1, w1, zb), v(r0, w0, zb)]
        m.quad(*lo[::-1], band)
        m.quad(*hi, band)
        for i in range(4):
            m.quad(lo[i], lo[(i+1) % 4], hi[(i+1) % 4], hi[i], band)
    return m.arrays()


def gripper(gap_l, gap_r):
    """Gripper and wrist, relative to the recorded position (hand frame)."""
    from physics import tool_rotation
    m = Mesh()
    T, W, L, tip = P.FINGER_T, P.FINGER_W, P.FINGER_LEN, P.TIP
    for side, g in ((-1, gap_l), (1, gap_r)):
        x = side*g
        m.box((x-T/2, -W/2, -tip+0.07), (x+T/2, W/2, -tip+L), BLACK)
        m.box((x-T*0.4, -W*0.3, -tip), (x+T*0.4, W*0.3, -tip+0.07), BLACK)
        # knuckle joining the finger to the housing
        xa, xb = sorted((x - side*0.02, x + side*0.11))
        m.box((xa, -0.13, -tip+L-0.06), (xb, 0.13, 0.66), BLACK)
    m.box((-0.36, -0.22, 0.48), (0.36, 0.22, 0.66), BLACK)
    # white housing: rounded prism, outline in the x-z plane (z up the tool)
    outline = [(-0.36, 0.46), (0.36, 0.46), (0.47, 0.56), (0.52, 0.90), (0.50, 1.29), (0.42, 1.46),
               (-0.42, 1.46), (-0.50, 1.29), (-0.52, 0.90), (-0.47, 0.56)]
    outline = [(0.91*x, 0.635 + 0.92*(z - 0.46)) for x, z in outline]
    front, back = -0.31, 0.31
    fp = [np.array((x, front, z)) for x, z in outline]
    bp = [np.array((x, back, z)) for x, z in outline]
    n = len(outline)
    for i in range(n):
        m.quad(fp[i], fp[(i+1) % n], bp[(i+1) % n], bp[i], WHITE)
    for i in range(1, n-1):
        m.tri(fp[0], fp[i], fp[i+1], WHITE)
        m.tri(bp[0], bp[i+1], bp[i], WHITE)
    for x, z in ((-0.40, 1.22), (-0.42, 1.02), (-0.36, 0.66), (0.27, 1.22), (0.40, 0.99), (0.36, 0.62)):
        z = 0.635 + 0.92*(z - 0.46)
        m.box((x-0.028, front-0.012, z-0.028), (x+0.028, front, z+0.028), (90, 90, 90))
    # flange and wrist
    m.tube((0, 0, 1.55), (0, 0, 1.62), 0.40, 0.40, BLACK)
    m.tube((0, 0, 1.62), (0, 0, 2.14), 0.38, 0.38, SILVER)
    m.tube((0, 0, 2.14), (0, 0, 2.80), 0.41, 0.41, WHITE)
    t, c = m.arrays()
    return t @ tool_rotation().as_matrix().T + P.GRIP, c


SHOULDER = np.array([0.3, 6.4, 3.6])    # fixed joint of the arm, behind the kitchen
ELBOW_LINK = 3.3


def capsule(m, a, b, ra, rb, col, n=24):
    """Tube with rounded ends."""
    a, b = np.array(a, float), np.array(b, float)
    m.tube(a, b, ra, rb, col, n=n, caps=False)
    for p, q, r in ((a, b, ra), (b, a, rb)):
        d = (p - q) / max(np.linalg.norm(p - q), 1e-9)
        m.tube(p, p + d*r*0.5, r, r*0.86, col, n=n, caps=False)
        m.tube(p + d*r*0.5, p + d*r*0.87, r*0.86, r*0.5, col, n=n, caps=False)
        m.tube(p + d*r*0.87, p + d*r, r*0.5, 0.02, col, n=n, caps=False)


def arm(wrist, feature):
    """The white links from a fixed base behind the kitchen to the wrist (drawn only). Seen
    from the camera a thick rounded forearm comes into the wrist from the upper left."""
    m = Mesh()
    w = np.asarray(wrist, float)
    f = np.asarray(feature, float)
    top = f + (-0.12, -0.05, 1.95)          # upper end of the wrist
    m.tube(w, top, 0.41, 0.41, WHITE)
    side = f + (-1.35, 0.30, 1.28)          # joint beside the wrist
    capsule(m, top, side, 0.42, 0.50, WHITE)
    d = side - SHOULDER
    elbow = SHOULDER + 0.45*d + (-0.4, 0.2, 1.9)
    capsule(m, side, elbow, 0.45, 0.42, WHITE)
    capsule(m, elbow, SHOULDER, 0.44, 0.50, WHITE)
    return m.arrays()


def rounded_rect(x0, y0, x1, y1, r, z, n=6):
    pts = []
    for cx, cy, a0 in ((x1-r, y1-r, 0), (x0+r, y1-r, 90), (x0+r, y0+r, 180), (x1-r, y0+r, 270)):
        for a in np.radians(np.linspace(a0, a0+90, n)):
            pts.append((cx + r*np.cos(a), cy + r*np.sin(a), z))
    return np.array(pts)


def counter_top():
    """Counter surface with the rounded hole of the sink."""
    x0, y0, x1, y1 = P.COUNTER
    sx0, sy0, sx1, sy1, r = P.SINK
    z = P.Z_COUNTER
    m = Mesh()
    for a, b, c, d in ((x0, y0, sx0, y1), (sx1, y0, x1, y1), (sx0, y0, sx1, sy0), (sx0, sy1, sx1, y1)):
        m.quad((a, b, z), (c, b, z), (c, d, z), (a, d, z), WOOD)
    hole = rounded_rect(sx0, sy0, sx1, sy1, r, z)
    n = len(hole) // 4
    for i, corner in enumerate(((sx1, sy1, z), (sx0, sy1, z), (sx0, sy0, z), (sx1, sy0, z))):
        arc = hole[i*n:(i+1)*n]
        for a, b in zip(arc[:-1], arc[1:]):
            m.tri(np.array(corner), a, b, WOOD)
    return m.arrays()


def sink_bowl():
    sx0, sy0, sx1, sy1, r = P.SINK
    zc, zs = P.Z_COUNTER, P.Z_SINK
    m = Mesh()
    top = rounded_rect(sx0, sy0, sx1, sy1, r, zc)
    mid = rounded_rect(sx0+0.07, sy0+0.07, sx1-0.07, sy1-0.07, r, zs+0.14)
    bot = rounded_rect(sx0+0.2, sy0+0.2, sx1-0.2, sy1-0.2, r*0.8, zs)
    n = len(top)
    cx, cy = (sx0+sx1)/2, (sy0+sy1)/2
    for i in range(n):
        j = (i+1) % n
        a = np.arctan2(top[i][1]-cy, top[i][0]-cx)
        k = 1.0 + 0.22*np.sin(a) - 0.12*np.cos(a)        # far wall catches the light
        m.quad(top[i], top[j], mid[j], mid[i], tuple(np.array(STEEL)*k))
        m.quad(mid[i], mid[j], bot[j], bot[i], tuple(np.array(STEEL)*k*1.18))
    for i in range(1, n-1):
        m.tri(bot[0], bot[i], bot[i+1], (96, 90, 84))
    return m.arrays()


def sink_rim():
    sx0, sy0, sx1, sy1, r = P.SINK
    z = P.Z_COUNTER + 0.003
    m = Mesh()
    a = rounded_rect(sx0, sy0, sx1, sy1, r, z)
    b = rounded_rect(sx0-0.07, sy0-0.07, sx1+0.07, sy1+0.07, r+0.07, z)
    n = len(a)
    for i in range(n):
        j = (i+1) % n
        m.quad(a[i], a[j], b[j], b[i], (150, 146, 140))
    return m.arrays()


def stove():
    m = Mesh()
    z = P.Z_COUNTER + 0.004
    m.quad((0.45, 2.02, z), (2.56, 2.09, z), (2.50, 4.95, z), (0.40, 4.90, z), (48, 44, 40))
    for cx, cy in ((1.45, 2.86), (1.44, 4.20)):
        a = np.linspace(0, 2*np.pi, 25)
        for r, col, dz in ((0.64, (120, 120, 120), 0.001), (0.58, (48, 44, 40), 0.002), (0.34, (50, 45, 160), 0.003),
                           (0.22, (40, 34, 90), 0.004), (0.12, (50, 45, 160), 0.005)):
            p = np.stack([cx + r*np.cos(a), cy + r*np.sin(a), np.full(25, z+dz)], 1)
            for i in range(24):
                m.tri(np.array((cx, cy, z+dz)), p[i], p[i+1], col)
    return m.arrays()


def cabinet():
    """Everything of the kitchen that the pot can not reach (drawn only)."""
    m = Mesh()
    x0, y0, x1, y1 = P.COUNTER
    zc = P.Z_COUNTER
    yf = y0 + 0.08                                    # cabinet front
    low = zc - 3.75
    # edge of the counter
    m.quad((x0, y0, zc), (x1, y0, zc), (x1, y0, zc-0.17), (x0, y0, zc-0.17), (150, 182, 206))
    m.quad((x1, y0, zc), (x1, y1, zc), (x1, y1, zc-0.17), (x1, y0, zc-0.17), (150, 182, 206))
    # apron and left cupboard with the oven window, right cupboard
    m.quad((0.41, yf, zc-0.17), (6.54, yf, zc-0.17), (6.54, yf, zc-0.68), (0.41, yf, zc-0.68), CAB)
    wx0, wx1, wz0, wz1 = 1.08, 2.95, -3.08, -1.22
    for a, b, c, d in ((0.45, wx0, low, -0.73), (wx1, 3.45, low, -0.73), (wx0, wx1, wz1, -0.73), (wx0, wx1, low, wz0)):
        m.quad((a, yf, d), (b, yf, d), (b, yf, c), (a, yf, c), CAB)
    deep = yf + 1.2
    m.quad((wx0, deep, wz1), (wx1, deep, wz1), (wx1, deep, wz0), (wx0, deep, wz0), (112, 122, 140))
    m.quad((wx0, yf, wz0), (wx1, yf, wz0), (wx1, deep, wz0), (wx0, deep, wz0), (130, 150, 176))
    m.quad((wx0, yf, wz1), (wx0, yf, wz0), (wx0, deep, wz0), (wx0, deep, wz1), (170, 180, 192))
    m.quad((wx1, yf, wz1), (wx1, deep, wz1), (wx1, deep, wz0), (wx1, yf, wz0), (150, 160, 175))
    m.box((wx0, yf+0.05, -2.18), (wx1, deep, -2.06), (190, 204, 220))           # shelf
    m.quad((3.50, yf, -0.73), (6.54, yf, -0.73), (6.54, yf, low), (3.50, yf, low), CAB)
    m.quad((3.45, yf+0.01, -0.73), (3.50, yf+0.01, -0.73), (3.50, yf+0.01, low), (3.45, yf+0.01, low), (150, 150, 150))
    m.quad((0.41, yf+0.01, -0.68-0.19), (6.54, yf+0.01, -0.87), (6.54, yf+0.01, -0.92), (0.41, yf+0.01, -0.92), (160, 160, 160))
    # wooden sides, bottom board, back, legs
    for a, b in ((x0+0.05, 0.41), (6.54, 6.88)):
        m.box((a, yf-0.02, low-0.9), (b, y1-0.1, zc-0.17), (146, 172, 198))
    m.box((0.41, yf, low-0.28), (6.54, y1-0.1, low), (140, 168, 196))
    m.quad((0.41, y1-0.1, zc-1.0), (3.6, y1-0.1, zc-1.0), (3.6, y1-0.1, low), (0.41, y1-0.1, low), (120, 140, 160))
    m.quad((3.5, y1-0.1, zc-1.0), (6.54, y1-0.1, zc-1.0), (6.54, y1-0.1, low), (3.5, y1-0.1, low), (200, 200, 200))
    # handles
    for a, b, z in ((1.26, 2.62, -1.09), (4.34, 5.72, -1.01)):
        m.tube((a+0.08, yf-0.22, z), (b-0.08, yf-0.22, z), 0.09, 0.09, (112, 102, 94))
        for x in (a+0.08, b-0.08):
            m.tube((x, yf-0.24, z), (x, yf, z), 0.09, 0.09, (112, 102, 94))
            m.tube((x, yf-0.04, z), (x, yf, z), 0.13, 0.13, (112, 102, 94))
    # side panel, back wall, faucet
    m.box((-0.35, 3.37, zc), (-0.08, 5.40, 5.2), (138, 160, 182))
    m.box((-0.35, 5.36, zc-0.2), (7.0, 5.50, 5.2), WALL)
    fx, fy = P.FAUCET
    col = (104, 98, 92)
    m.tube((fx, fy, zc), (fx, fy, zc+0.10), 0.28, 0.24, col)
    m.tube((fx, fy, zc), (fx, fy, zc+0.95), 0.17, 0.17, col)
    m.tube((fx, fy, zc+0.95), (fx, fy, zc+1.65), 0.11, 0.11, col)
    pts = [(fx, fy, zc+1.65), (fx, fy-0.12, zc+1.92), (fx, fy-0.40, zc+2.02), (fx, fy-0.70, zc+1.90),
           (fx, fy-0.82, zc+1.68)]
    for p, q in zip(pts[:-1], pts[1:]):
        m.tube(p, q, 0.11, 0.11, col)
    m.tube((fx, fy, zc+0.6), (fx+0.45, fy, zc+0.6), 0.09, 0.09, col)
    m.tube((fx+0.45, fy, zc+0.45), (fx+0.45, fy, zc+0.95), 0.055, 0.055, col)
    return m.arrays()
