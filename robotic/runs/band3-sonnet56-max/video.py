"""camera.mp4 (recorded viewpoint) and novel.mp4 (side view) of the simulated run."""
import os
import numpy as np, cv2
import imageio_ffmpeg
import scene, render
from render import raster, band_mesh, cylinder

W, H, SS = 640, 480, 2                                        # SS: supersampling
LIGHT = np.array([-0.25, -0.35, 0.9]); LIGHT /= np.linalg.norm(LIGHT)
PURPLE, BLACK, GREEN, DARK = (240, 105, 110), (34, 30, 28), (100, 185, 25), (60, 45, 40)   # BGR
METAL = (170, 165, 160)


class Mesh:
    def __init__(self):
        self.V, self.T, self.C, self.n = [], [], [], 0

    def add(self, V, T, colour):
        self.V.append(np.asarray(V, float)); self.T.append(np.asarray(T) + self.n)
        self.C.append(np.tile(np.asarray(colour, float), (len(T), 1))); self.n += len(V)

    def hull(self, pts, colour):
        """convex solid through the points"""
        from scipy.spatial import ConvexHull
        h = ConvexHull(pts)
        T = h.simplices.copy()
        c = pts[h.vertices].mean(0)
        for i, t in enumerate(T):
            nr = np.cross(pts[t[1]] - pts[t[0]], pts[t[2]] - pts[t[0]])
            if nr @ (pts[t[0]] - c) < 0:
                T[i] = t[::-1]
        self.add(pts, T, colour)

    def get(self):
        return np.concatenate(self.V), np.concatenate(self.T), np.concatenate(self.C)


def shade(V, T, C, cam):
    """two-sided Lambert + a little specular, one colour per triangle"""
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-15
    view = cam.centre() - (a + b + c) / 3
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    n *= np.where(np.sum(n * view, 1) < 0, -1.0, 1.0)[:, None]
    diff = np.clip(n @ LIGHT, 0, 1)
    fill = np.clip(n @ np.array([0.7, 0.5, 0.5]), 0, 1)
    half = view + LIGHT
    half /= np.linalg.norm(half, axis=1, keepdims=True)
    spec = np.clip(np.sum(n * half, 1), 0, 1) ** 30
    col = C * (0.55 + 0.45 * diff + 0.12 * fill)[:, None] + 60 * spec[:, None]
    return np.clip(col, 0, 255)


def shade_fabric(V, T, C, cam):
    """the white fabric is matt and brightly lit: much less contrast than the plastic"""
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-15
    n *= np.where(np.sum(n * (cam.centre() - a), 1) < 0, -1.0, 1.0)[:, None]
    return np.clip(C * (0.93 + 0.14 * np.clip(n @ LIGHT, 0, 1))[:, None], 0, 255)


def _rounded(v, r=0.0025):
    """chamfer a box given by 8 corners so it looks moulded rather than cut"""
    pts = []
    for i in range(8):
        for bit in (1, 2, 4):
            d = v[i ^ bit] - v[i]
            L = np.linalg.norm(d)
            pts.append(v[i] + d / (L + 1e-12) * min(r, 0.3 * L))
    return np.array(pts)


def _block(x, y, z):
    """8 corners of an axis-aligned block from the (min, max) of each coordinate"""
    return np.array([[x[(s[0] > 0) * 1], y[(s[1] > 0) * 1], z[(s[2] > 0) * 1]] for s in scene.SIGNS], float)


def _finger_points(v, tip_round=0.004):
    """rounded finger tip from the 8 corners of a jaw (z = -1 corners are the tip)"""
    low = v[scene.SIGNS[:, 2] < 0]
    high = v[scene.SIGNS[:, 2] > 0]
    c = low.mean(0)
    up = high.mean(0) - c; up /= np.linalg.norm(up)
    mid = low + up * tip_round
    tip = c + (low - c) * 0.45
    return np.concatenate([high, mid, tip])


def _tube(mesh, pts, r, colour, n=7):
    """cable: cylinders along a smooth curve through the control points (Bezier)"""
    pts = np.asarray(pts, float)
    t = np.linspace(0, 1, 15)[:, None]
    k = len(pts) - 1
    from math import comb
    curve = sum(comb(k, i) * t ** i * (1 - t) ** (k - i) * pts[i] for i in range(k + 1))
    for p, q in zip(curve[:-1], curve[1:]):
        if np.linalg.norm(q - p) > 1e-4:
            V, T = cylinder(p, q, r, n)
            mesh.add(V, T, colour)


def robot_solid(M, P):
    """the arm at link transforms M (NLINK,4,4) as a coloured mesh, sized from the fitted shapes"""
    mesh = Mesh()
    world = lambda v, l: np.asarray(v) @ M[l][:3, :3].T + M[l][:3, 3]
    parts = {n: (l, v) for n, l, v in scene.PARTS}

    def block(link, x, y, z, colour=PURPLE, r=0.003):
        mesh.hull(world(_rounded(_block(x, y, z), r), link), colour)

    def can(link, c0, c1, r, colour=BLACK, n=20):
        V, T = cylinder(np.array(c0, float), np.array(c1, float), r, n)
        mesh.add(world(V, link), T, colour)

    # ---- gripper: roll flange, fixed jaw body, servo, fixed finger
    can(5, (0.001, -0.003, -0.012), (0.001, -0.003, 0.010), 0.022, PURPLE)
    block(5, (-0.031, -0.001), (-0.019, 0.016), (-0.047, -0.008))
    block(5, (-0.004, 0.027), (-0.022, 0.012), (-0.045, -0.008), BLACK, 0.002)
    can(5, (0.012, -0.0245, -0.0234), (0.012, 0.0145, -0.0234), 0.0075, METAL, 14)
    fingers = {n: (l, v) for n, l, v in scene.finger_colliders(P)}
    link, v = fingers['fixfinger']
    v = v.copy()
    v[(scene.SIGNS[:, 0] > 0) & (scene.SIGNS[:, 2] > 0), 0] -= 0.008          # the prongs leave a V-shaped gap
    mesh.hull(world(np.concatenate([_finger_points(v, 0.006), _block((-0.029, -0.011), (-0.015, 0.012), (-0.050, -0.044))]), link), PURPLE)
    # ---- moving jaw: yoke round the servo (drawn closed, then carried into its own frame) and finger
    Mj = scene.JAW @ scene._rz(np.atleast_1d(scene.jaw_angle(1.3)))[0]
    jaw = lambda q: (np.asarray(q) - Mj[:3, 3]) @ Mj[:3, :3]
    for y0, y1 in ((0.0125, 0.0205), (-0.031, -0.023)):
        mesh.hull(world(_rounded(jaw(_block((0.006, 0.032), (y0, y1), (-0.050, -0.012))), 0.003), 6), PURPLE)
        V, T = cylinder(np.array((0.0202, y0 - 0.001, -0.0234)), np.array((0.0202, y1 + 0.001, -0.0234)), 0.006, 12)
        mesh.add(world(jaw(V), 6), T, METAL)
    mesh.hull(world(_rounded(jaw(_block((0.002, 0.030), (-0.031, 0.0205), (-0.058, -0.046))), 0.003), 6), PURPLE)
    link, v = fingers['movfinger']
    q = v @ Mj[:3, :3].T + Mj[:3, 3]                                          # back to the closed pose
    q[(scene.SIGNS[:, 0] < 0) & (scene.SIGNS[:, 2] > 0), 0] += 0.006
    v = jaw(q)
    root = jaw(_block((0.009, 0.028), (-0.016, 0.012), (-0.056, -0.048)))
    mesh.hull(world(np.concatenate([_finger_points(v, 0.006), root]), link), PURPLE)
    # ---- wrist camera: bracket, board with raised rim, connector, lens
    q = next(p['box'] for p in scene.S['parts'] if p['name'] == 'camplate')
    q = np.asarray(q)
    R = cv2.Rodrigues(q[6:9])[0]
    h = q[3:6]
    thin = int(np.argmin(h))
    u, w = [i for i in range(3) if i != thin]
    away = R[:, thin] * (-1.0 if R[:, thin] @ (np.array([0.0, 0.0, -0.09]) - q[:3]) > 0 else 1.0)

    def on_board(a, b, c):  # a,b across the board in [-1,1], c = height above its mid plane
        return q[:3] + R[:, u] * a * h[u] + R[:, w] * b * h[w] + away * c

    def slab(a0, a1, b0, b1, c0, c1, colour):
        pts = np.array([on_board(a, b, c) for a in (a0, a1) for b in (b0, b1) for c in (c0, c1)])
        mesh.hull(world(pts, 5), colour)

    t = h[thin]
    slab(-1, 1, -1, 1, -t, 0.3 * t, PURPLE)
    for a0, a1, b0, b1 in ((-1, -0.86, -1, 1), (0.86, 1, -1, 1), (-0.86, 0.86, -1, -0.86), (-0.86, 0.86, 0.86, 1)):
        slab(a0, a1, b0, b1, 0.3 * t, t + 0.002, PURPLE)
    for a0 in (-0.62, 0.36):
        slab(a0, a0 + 0.26, -0.1, 0.45, 0.3 * t, t + 0.001, (205, 85, 95))
    # connector at the edge that faces the arm
    edge = max((( a, b) for a, b in ((0, -0.66), (0, 0.66), (-0.66, 0), (0.66, 0))), key=lambda e: on_board(e[0], e[1], 0)[2])
    ea, eb = edge
    slab(ea - 0.22, ea + 0.22, eb - 0.14, eb + 0.14, 0.3 * t, t + 0.004, (225, 225, 228))
    link, v = parts['camarm']
    mesh.hull(world(_rounded(v), link), PURPLE)
    lens = q[:3] - away * t
    can(5, lens, lens - away * 0.016, 0.009)
    can(5, lens - away * 0.016, lens - away * 0.020, 0.006, (90, 70, 60))
    # ---- wrist, forearm, upper arm: printed beams with the motor cans on the joint axes
    z = 0.018
    block(4, (-0.022, 0.022), (-0.052, -0.012), (-0.006, 0.042), PURPLE, 0.005)
    block(4, (-0.014, 0.018), (-0.020, 0.013), (-0.011, 0.047), PURPLE, 0.006)
    can(4, (0, 0, z - 0.033), (0, 0, z + 0.033), 0.010, METAL, 14)
    block(4, (-0.019, 0.019), (-0.069, -0.045), (-0.001, 0.038), BLACK, 0.003)
    block(3, (-0.120, -0.026), (-0.017, 0.013), (-0.008, 0.033), PURPLE, 0.006)
    block(3, (-0.034, 0.008), (-0.021, 0.016), (-0.013, 0.043), PURPLE, 0.008)
    block(3, (-0.157, -0.108), (-0.018, 0.019), (-0.011, 0.040), PURPLE, 0.008)
    block(3, (-0.135, -0.090), (-0.012, 0.012), (0.033, 0.040), BLACK, 0.002)
    for x in (0.0, -0.1349):
        can(3, (x, 0.0026, z - 0.034), (x, 0.0026, z + 0.034), 0.010, METAL, 14)
    block(2, (-0.110, -0.010), (-0.036, -0.002), (-0.006, 0.042), PURPLE, 0.006)
    for x, y in ((0.0, 0.0), (-0.11257, -0.028)):
        can(2, (x, y, z - 0.032), (x, y, z + 0.032), 0.019, PURPLE)
        can(2, (x, y, z - 0.035), (x, y, z + 0.035), 0.009, METAL, 14)
    block(2, (-0.030, 0.010), (-0.030, 0.012), (-0.001, 0.037), BLACK, 0.004)
    # ---- cables: camera lead (black) and servo leads (red, white)
    head = on_board(ea, eb, t + 0.004)
    p0 = world(head, 5)
    p3 = world(np.array([-0.07, 0.012, 0.048]), 3)
    mid1 = world(head + away * 0.035, 5)
    mid2 = world(np.array([-0.012, -0.03, 0.07]), 4)
    _tube(mesh, [p0, mid1, mid2, p3], 0.0021, (28, 26, 26))
    for dz, col in ((0.000, (60, 50, 205)), (0.004, (235, 232, 230))):
        _tube(mesh, [world(np.array([0.012, -0.045, 0.04 + dz]), 4), world(np.array([0.055, -0.03, 0.06 + dz]), 4),
                     world(np.array([-0.135, 0.06, 0.05 + dz]), 3), world(np.array([-0.11, 0.012, 0.04 + dz]), 3)], 0.0011, col)
    # ---- base and shoulder (above the picture in the recorded view)
    zt = P['zt']
    block(0, (-0.030, 0.060), (-0.045, 0.045), (zt, 0.012), PURPLE, 0.006)
    block(0, (0.012, 0.066), (-0.028, 0.028), (0.012, 0.058), PURPLE, 0.006)
    s, u1 = M[1][:3, 3], M[2][:3, 3]
    base_top = M[0][:3, :3] @ np.array([0.039, 0, 0.055]) + M[0][:3, 3]
    V, T = cylinder(base_top, s + [0, 0, 0.012], 0.022, 20)
    mesh.add(V, T, BLACK)
    V, T = cylinder(s + [0, 0, 0.008], u1, 0.021, 20)
    mesh.add(V, T, PURPLE)
    return mesh


def peg_solid(P):
    S = scene.S
    mesh = Mesh()
    for b in scene.pegs(P)[0]:
        tip = b - S['peg_len'] * scene.AXIS
        neck = tip + P['peg_tc'] * scene.AXIS
        for c0, c1, r in ((b, neck, S['peg_rs']), (neck, tip, S['peg_rc'])):
            V, T = cylinder(c0, c1, r, 40)
            mesh.add(V, T, GREEN)
    return mesh


def draw(cam, V, T, col, size):
    """rasterise at SS x resolution -> colour image, coverage, depth"""
    w, h = size[0] * SS, size[1] * SS
    pr = cam.project(V)
    pr[:, :2] = pr[:, :2] * SS + (SS - 1) / 2
    depth, ids = raster(pr, T, np.arange(len(T)), w, h)
    img = np.zeros((h, w, 3), np.float32)
    hit = ids >= 0
    img[hit] = col[ids[hit]]
    return img, hit, depth


def over(base, img, hit, size):
    """antialiased composite of a supersampled layer on a base image"""
    w, h = size
    a = cv2.resize(hit.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)[..., None]
    pm = cv2.resize(img * hit[..., None], (w, h), interpolation=cv2.INTER_AREA)
    return base * (1 - a) + pm


def flatten_mat(plate, band, arm):
    """the mat keeps the band's soft shadow and a purple tint where the arm was: even them out"""
    near = lambda m, k: cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    g = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    mat = near(band, 61) & (g < 110)
    if not mat.any():
        return plate
    ref = (g < 110) & (g > np.median(g[mat]) - 25) & ~near(band, 29) & ~near(arm, 31)
    if not ref.any():
        return plate
    w = ref.astype(np.float32)
    pw = plate.astype(np.float32) * w[..., None]
    # local average of the mat, with a much wider one to fall back on far inside the holes
    num = cv2.GaussianBlur(pw, (0, 0), 22) + 0.03 * cv2.GaussianBlur(pw, (0, 0), 70)
    den = cv2.GaussianBlur(w, (0, 0), 22) + 0.03 * cv2.GaussianBlur(w, (0, 0), 70)
    model = num / np.maximum(den, 1e-6)[..., None]
    soft = lambda m: cv2.GaussianBlur((m & (g < 110) & (den > 1e-4)).astype(np.float32), (0, 0), 3)[..., None]
    closed = cv2.morphologyEx(plate, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(np.float32)  # keeps the thin joints
    out = plate + soft(near(band, 31) | near(arm, 41)) * np.clip(model - closed, 0, 40)
    a = soft(near(arm, 5))
    out = np.clip(out * (1 - a) + model * a, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
    t = soft(near(arm, 41))
    lab[..., 1:] = lab[..., 1:] * (1 - t) + np.median(lab[ref][:, 1:], axis=0) * t      # no purple cast
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def clean_plates(in_dir, M0, P):
    """first frame without arm and band (inpainted), and the same without the pegs (used as texture)"""
    first = cv2.imread(os.path.join(in_dir, 'first.png'))
    band = cv2.imread(os.path.join(in_dir, 'mask_band.png'), cv2.IMREAD_GRAYSCALE) > 0
    hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
    purple = (hsv[..., 0] >= 112) & (hsv[..., 0] <= 150) & (hsv[..., 1] > 70) & (hsv[..., 2] > 80)
    rm = robot_solid(M0, P)
    V, T, C = rm.get()
    _, hit, _ = draw(scene.CAM, V, T, C, (W, H))
    model = cv2.resize(hit.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.3
    near = lambda m, k: cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    arm = near(purple, 9) | (near(model, 5) & near(purple, 41))
    # loose threads of the fabric reach beyond the mask
    hole = near(band, 9) | arm
    plate = cv2.inpaint(first, hole.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    plate = flatten_mat(plate, band, arm > 0)
    pm = peg_solid(P); V, T, C = pm.get()
    _, hit, _ = draw(scene.CAM, V, T, C, (W, H))
    peg = near(cv2.resize(hit.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.2, 11)
    bare = cv2.inpaint(plate, peg.astype(np.uint8), 7, cv2.INPAINT_TELEA)
    seen = ~((near(arm, 7) > 0) | (near(band, 21) > 0) | peg.astype(bool))        # pixels usable as texture
    bc = first[cv2.erode(band.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0]
    colour = np.percentile(bc, 65, axis=0) if len(bc) else np.array([235, 235, 225])
    return plate, bare, colour, seen


def band_solid(B, P, colour):
    V, T = band_mesh(B, P)
    mesh = Mesh(); mesh.add(V, T, colour)
    # faint woven stripes so that motion along the loop is visible
    N, R = B.shape[:2]
    V2, T2, C2 = mesh.get()
    nq = N * (R - 1)
    stripe = np.ones(len(T2))
    for base in (0, nq):
        k = np.arange(nq)
        dim = np.where((k // (R - 1)) % 6 == 0, 0.95, 1.0)
        half = len(T2) // 2
        stripe[base:base + nq] = dim; stripe[half + base:half + base + nq] = dim
    return V2, T2, C2 * stripe[:, None]


def shadow(cam, P, size, Vs, Ts):
    """soft contact shadow of the moving things on the table"""
    Ts = Ts[Vs[:, 2][Ts].mean(1) < P['zt'] + 0.07]              # high parts throw no visible shadow
    if not len(Ts):
        return np.zeros((size[1], size[0]), np.float32)
    s = (Vs[:, 2] - P['zt']) / LIGHT[2]
    Vp = Vs - s[:, None] * LIGHT
    Vp[:, 2] = P['zt'] + 0.0005
    Vp = Vp[:]
    pr = cam.project(Vp)
    depth, ids = raster(pr, Ts, np.zeros(len(Ts), np.int32), size[0], size[1])
    a = cv2.GaussianBlur((ids >= 0).astype(np.float32), (0, 0), 3)
    return a


def writer(path, size):
    g = imageio_ffmpeg.write_frames(path, size, fps=10, quality=8, macro_block_size=8)
    g.send(None)
    return g


# ------------------------------------------------------------------ side view
def novel_camera():
    pos = np.array([0.02, -0.50, 0.30])
    tgt = np.array([0.24, 0.0, 0.0])
    f = tgt - pos; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    return scene.Camera(720.0, R, -R @ pos, 0.0, 320.0, 240.0, (W, H))


def backdrop(cam, bare, seen, P):
    """table and board of the side view, textured with what the recorded camera saw of them"""
    w, h = W * SS, H * SS
    uu, vv = np.meshgrid((np.arange(w) + 0.5) / SS - 0.5, (np.arange(h) + 0.5) / SS - 0.5)
    d = cam.rays(np.c_[uu.ravel(), vv.ravel()])
    o = cam.centre()
    zt, db, ax = P['zt'], scene.pegs(P)[1], scene.AXIS
    lat = np.cross([0, 0, 1.0], ax); lat /= np.linalg.norm(lat)
    img = np.zeros((len(d), 3), np.float32) + (178, 190, 196)        # wall / room
    img *= (1.0 - 0.25 * np.clip(vv.ravel() / h * SS, 0, 1))[:, None]
    depth = np.full(len(d), 1e9)

    trust = seen.astype(np.uint8)
    trust[:10] = 0; trust[-10:] = 0; trust[:, :10] = 0; trust[:, -10:] = 0
    trust = cv2.GaussianBlur(cv2.erode(trust, np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 7)

    def sample(X, fallback):
        uv = scene.CAM.project(X)
        inside = (uv[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] <= W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= H - 1)
        col = fallback.copy()
        if inside.any():
            mx = uv[inside, 0].astype(np.float32)[None]; my = uv[inside, 1].astype(np.float32)[None]
            vals, alpha = [], []
            for s in range(0, mx.shape[1], 30000):
                vals.append(cv2.remap(bare, mx[:, s:s + 30000], my[:, s:s + 30000], cv2.INTER_LINEAR)[0])
                alpha.append(cv2.remap(trust, mx[:, s:s + 30000], my[:, s:s + 30000], cv2.INTER_LINEAR)[0])
            a = np.concatenate(alpha)[:, None]
            col[inside] = col[inside] * (1 - a) + np.concatenate(vals) * a
        return col

    rng = np.random.default_rng(3)
    grain = cv2.resize(rng.normal(0, 1, (60, 6)).astype(np.float32), (64, 600), interpolation=cv2.INTER_CUBIC)
    # table
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (zt - o[2]) / d[:, 2]
    X = o + d * np.where(t > 0, t, 0)[:, None]
    on = (t > 0) & (X @ ax <= db + 0.004) & (np.abs(X @ lat) < 0.34) & (X[:, 0] > -0.12)
    y = X[on] @ lat
    wood = np.zeros((on.sum(), 3), np.float32) + (176, 206, 218)
    gi = grain[np.clip(((y + 0.34) * 880).astype(int), 0, 599), np.clip(((X[on, 0] + 0.12) * 110).astype(int), 0, 63)]
    wood += 16 * gi[:, None]
    mat = (np.abs(y) < 0.19)
    mc = cv2.medianBlur(bare, 5)[150:215, 150:500].reshape(-1, 3)
    wood[mat] = np.median(mc, axis=0)
    tex = sample(X[on], wood)
    plain = np.median(mc, axis=0).astype(np.float32)
    soften = mat & (tex.mean(1) < 120)
    tex[soften] = plain + 0.45 * (tex[soften] - plain)
    img[on] = tex
    depth[on] = t[on]
    # board that carries the pegs
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (db - o @ ax) / (d @ ax)
    X = o + d * np.where(t > 0, t, 0)[:, None]
    on = (t > 0) & (t < depth) & (X[:, 2] >= zt) & (X[:, 2] < zt + 0.235) & (np.abs(X @ lat) < 0.21)
    a, b = X[on] @ lat, X[on, 2] - zt
    board = np.zeros((on.sum(), 3), np.float32) + (33, 30, 24)
    hole = np.hypot((a % 0.025) - 0.0125, (b % 0.025) - 0.0125) < 0.0032
    board[hole] = (8, 8, 6)
    img[on] = board
    depth[on] = t[on]
    return img.reshape(h, w, 3), depth.reshape(h, w).astype(np.float32)


def write(in_dir, out_dir, B, M, P):
    plate, bare, bcol, seen = clean_plates(in_dir, M[0], P)
    pegs = peg_solid(P)
    pV, pT, pC = pegs.get()

    # ---- recorded view: static pixels from the first frame, simulated arm and band on top
    cam = scene.CAM
    pcol = shade(pV, pT, pC, cam)
    _, peg_hit, peg_depth = draw(cam, pV, pT, pcol, (W, H))
    base = plate.astype(np.float32)
    table = (cv2.resize(peg_hit.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) < 0.01)
    table[420:] = False
    g = writer(os.path.join(out_dir, 'camera.mp4'), (W, H))
    meshes = []
    for k in range(len(B)):
        rV, rT, rC = robot_solid(M[k], P).get()
        bV, bT, bC = band_solid(B[k], P, bcol)
        meshes.append((rV, rT, rC, bV, bT, bC))
        sh = shadow(cam, P, (W, H), np.concatenate([rV, bV]), np.concatenate([rT, bT + len(rV)]))
        frame = base * (1 - 0.12 * sh * table)[..., None]
        V = np.concatenate([rV, bV]); T = np.concatenate([rT, bT + len(rV)])
        col = np.concatenate([shade(rV, rT, rC, cam), shade_fabric(bV, bT, bC, cam)])
        img, hit, depth = draw(cam, V, T, col, (W, H))
        hit &= depth < peg_depth + 1e-4                             # pegs in front stay from the plate
        frame = over(frame, img, hit, (W, H))
        g.send(np.ascontiguousarray(np.clip(frame, 0, 255).astype(np.uint8)[..., ::-1]))
    g.close()

    # ---- side view: everything from the 3D scene
    cam = novel_camera()
    back, bdepth = backdrop(cam, bare, seen, P)
    pcol = shade(pV, pT, pC, cam)
    pimg, phit, pdepth = draw(cam, pV, pT, pcol, (W, H))
    phit &= pdepth < bdepth + 1e-3
    back[phit] = pimg[phit]
    bdepth = np.where(phit, pdepth, bdepth)
    g = writer(os.path.join(out_dir, 'novel.mp4'), (W, H))
    on_table = None
    X_tab = None
    for k, (rV, rT, rC, bV, bT, bC) in enumerate(meshes):
        V = np.concatenate([rV, bV]); T = np.concatenate([rT, bT + len(rV)])
        col = np.concatenate([shade(rV, rT, rC, cam), shade_fabric(bV, bT, bC, cam)])
        sh = shadow(cam, P, (W, H), V, T)
        sh = cv2.resize(sh, (W * SS, H * SS))
        img, hit, depth = draw(cam, V, T, col, (W, H))
        hit &= depth < bdepth + 1e-3
        layer = back * (1 - 0.25 * sh * ~phit)[..., None]
        layer[hit] = img[hit]
        frame = cv2.resize(layer, (W, H), interpolation=cv2.INTER_AREA)
        frame = np.ascontiguousarray(np.clip(frame, 0, 255).astype(np.uint8))
        cv2.putText(frame, 'simulation, side view  t=%4.1f s' % (k / 10), (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1, cv2.LINE_AA)
        g.send(np.ascontiguousarray(frame[..., ::-1]))
    g.close()
