"""Software renderer (numpy + OpenCV): z-buffered planar polygons, textures and background taken from the given first frame."""
import os, numpy as np, cv2
import scene as S
from scene import B, D
SUN = np.array([.15, .55, .82]); SUN = SUN / np.linalg.norm(SUN)
def light(n): return .50 + .50 * max(float(n @ SUN), 0.) + .10 * float(n[2])

class Raster:
    def __init__(s, cam, ss):
        s.cam, s.ss = cam, ss; s.w, s.h = cam.wh[0] * ss, cam.wh[1] * ss; s.f = cam.f * ss; s.u = (np.arange(s.w, dtype=np.float32) + .5 - s.w / 2) / s.f; s.v = (np.arange(s.h, dtype=np.float32) + .5 - s.h / 2) / s.f; s.clear()
    def clear(s): s.iz = np.zeros((s.h, s.w), np.float32); s.c = np.zeros((s.h, s.w, 3), np.uint8)
    def poly(s, X, col=None, tex=None, uv=None, gain=1., bias=0., holes=None):
        """planar polygon X (n,3) world.  col = BGR, or tex + uv = texture pixels of the first 4 points of X"""
        Y0 = s.cam.cam(X); Y = Y0
        if Y[:, 2].max() < .03: return
        if Y[:, 2].min() < .03:
            P = []
            for i in range(len(Y)):
                a, b = Y[i], Y[(i + 1) % len(Y)]
                if a[2] >= .03: P.append(a)
                if (a[2] >= .03) != (b[2] >= .03): P.append(a + (b - a) * (.03 - a[2]) / (b[2] - a[2]))
            Y = np.array(P)
        p = np.c_[Y[:, 0] / Y[:, 2] * s.f + s.w / 2, Y[:, 1] / Y[:, 2] * s.f + s.h / 2]; lo, hi = np.floor(p.min(0)).astype(int) - 1, np.ceil(p.max(0)).astype(int) + 2
        x0, y0, x1, y1 = max(lo[0], 0), max(lo[1], 0), min(hi[0], s.w), min(hi[1], s.h)
        if x1 <= x0 or y1 <= y0: return
        m = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.fillPoly(m, [np.round((np.clip(p, -4000, 6000) - [x0, y0] - .5) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
        n = np.zeros(3)
        for i in range(len(Y0)): n += np.cross(Y0[i] - Y0[0], Y0[(i + 1) % len(Y0)] - Y0[0])
        nn = np.linalg.norm(n)
        if nn < 1e-14: return
        n = n / nn; d = float(n @ Y0[0])
        if abs(d) < 1e-6: return
        iz = (n[0] * s.u[x0:x1][None] + n[1] * s.v[y0:y1][:, None] + n[2]) / d + bias; Z = s.iz[y0:y1, x0:x1]; m = (m > 0) & (iz > Z)
        if not m.any(): return
        Z[m] = iz[m]
        if tex is None: s.c[y0:y1, x0:x1][m] = np.clip(np.asarray(col, float) * gain, 0, 255).astype(np.uint8); return
        q = np.c_[Y0[:4, 0] / Y0[:4, 2] * s.f + s.w / 2 - x0 - .5, Y0[:4, 1] / Y0[:4, 2] * s.f + s.h / 2 - y0 - .5].astype(np.float32)
        if Y0[:4, 2].min() < .03: return
        H = cv2.getPerspectiveTransform(np.asarray(uv, np.float32), q); T = cv2.warpPerspective(tex, H, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        s.c[y0:y1, x0:x1][m] = np.clip(T[m].astype(np.float32) * gain, 0, 255).astype(np.uint8)

BOXF = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
def box_pts(lo, hi): return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
def solid(r, P, col, R=None, p=None, amb=1.):
    """convex 8-point box with flat shading, back faces skipped"""
    X = P if R is None else P @ R.T + p; c = X.mean(0)
    for F in BOXF:
        q = X[list(F)]; n = np.cross(q[1] - q[0], q[2] - q[0]); l = np.linalg.norm(n)
        if l < 1e-12: continue
        n /= l; n = n if n @ (q[0] - c) > 0 else -n
        if n @ (r.cam.c - q[0]) > 0: r.poly(q, col, gain=amb * light(n))
_hull = {}
def hull(r, key, P, col, R, p):
    """convex hull of points with smooth-ish flat shading"""
    from scipy.spatial import ConvexHull
    if key not in _hull:
        h = ConvexHull(P); _hull[key] = (h.simplices, h.equations[:, :3])
    s, N = _hull[key]; X = P @ R.T + p
    for f, n in zip(s, N):
        n = R @ n
        if n @ (r.cam.c - X[f[0]]) > 0: r.poly(X[f], col, gain=light(n))
def disc(r, c, n, rad, col, k=10, bias=.004, gain=None):
    a = np.cross(n, [0, 0, 1.] if abs(n[2]) < .9 else [1., 0, 0]); a /= np.linalg.norm(a); b = np.cross(n, a); t = np.arange(k) * 2 * np.pi / k
    if n @ (r.cam.c - c) > 0: r.poly(c + rad * (np.cos(t)[:, None] * a + np.sin(t)[:, None] * b), col, gain=light(n) if gain is None else gain, bias=bias)

# ---------------------------------------------------------------- robot
BLK, BLK2, SIL, ORA = (31, 28, 27), (19, 17, 17), (178, 180, 182), (25, 66, 192)
def arm_solids(q=S.Q):
    y0, y1 = -.0215, .0225; o = []           # (link, lo, hi, colour)
    o += [(1, (-.0125, y0 + .002, -.046), (.0125, y1 - .003, .0125), BLK2), (1, (-.018, y0 - .003, -.053), (.018, y1 + .002, -.045), BLK)]
    for l, L in ((2, q['L1']), (3, q['L2'])):
        o += [(l, (-.0128, y1 - .002, -.0125), (.0128, y1 + .001, .03), BLK), (l, (-.0128, y0 - .001, -.0125), (.0128, y0 + .002, .03), BLK), (l, (-.0118, y0, .016), (.0118, y1, .042), BLK),
              (l, (-.0122, y0 + .002, .043), (.0122, y1 - .001, L * .5 + .018), BLK), (l, (-.0132, y0, L * .5 + .019), (.0132, y1 + .001, L * .5 + .026), BLK2), (l, (-.0115, y0 + .003, L * .5 + .026), (.0115, y1 - .003, L + .0125), BLK2)]
    o += [(4, (-.043, y1 - .002, -.0125), (.0125, y1 + .001, .0125), BLK), (4, (-.043, y0 - .001, -.0125), (.0125, y0 + .002, .0125), BLK), (4, (-.046, y0, -.0125), (-.042, y1, .0125), BLK),
          (5, (-.016, -.016, -.030), (.016, .016, -.002), BLK2), (5, (-.036, -.026, .016), (-.006, .016, .050), (16, 15, 15))]
    return o
ARM = arm_solids()
BASE = [((-.013, -.018, .006), (.024, .018, .043), BLK2), ((.030, -.022, .0), (.036, .022, .046), BLK), ((.044, -.022, 0), (.048, .022, .036), BLK), ((-.052, -.022, .004), (-.016, .022, .044), BLK), ((-.105, -.022, .0), (-.098, .022, .032), BLK), ((-.105, -.022, .0), (.048, .022, .004), BLK)]
def draw_robot(r, L, f, base=False):
    pose = [(a[0][f], a[1][f]) for a in L]
    for l, lo, hi, c in ARM: solid(r, box_pts(lo, hi), c, *pose[l])
    y = .0245
    for l, z in ((2, 0.), (3, 0.), (4, 0.)):                       # silver horns and their screws
        R, p = pose[l]; n = R[:, 1]; c = p + n * y; e = R[:, 2] if l != 4 else -R[:, 0]; g = np.cross(n, e); disc(r, c - e * .003, n, .0105, SIL)
        r.poly(np.array([c + g * .0128 + e * -.002, c - g * .0128 + e * -.002, c - g * .0128 + e * .03, c + g * .0128 + e * .03]) + n * 5e-4, BLK, gain=light(n), bias=.008)
        for a, b in ((0, 0), (.006, .006), (-.006, .006), (0, .012)): disc(r, c + g * a + e * b, n, .0021, SIL, 6, .02)
    for l, Ln in ((2, S.Q['L1']), (3, S.Q['L2'])):                 # hole pattern of the brackets, servo label
        R, p = pose[l]
        for n, off in ((R[:, 1], .0222), (-R[:, 0], .0124), (R[:, 0], .0124)):
            c = p + n * off + R[:, 2] * .063; g = np.cross(n, R[:, 2]); disc(r, c, n, .0040, (205, 192, 182), 10, .01, 1.)
            for a, b in ((.0085, 0), (-.0085, 0)): disc(r, c + g * a + R[:, 2] * b, n, .0022, SIL, 6, .012)
        c = p + R[:, 1] * .0208 + R[:, 2] * (Ln - .024); a, b = R[:, 0] * .005, R[:, 2] * .009; r.poly(np.array([c - a - b, c + a - b, c + a + b, c - a + b]), (34, 62, 74), bias=.01)
    R, p = pose[1]; c = p + R[:, 1] * .0208 - R[:, 2] * .026; a, b = R[:, 0] * .005, R[:, 2] * .009; r.poly(np.array([c - a - b, c + a - b, c + a + b, c - a + b]), (34, 62, 74), bias=.01)
    for i, (l, P) in enumerate(S.GRIP): hull(r, i, P, ORA, *pose[l])
    R, p = pose[5]; q = np.array([[-.037, -.027, .014], [-.037, .010, .014], [-.034, .010, .043], [-.034, -.027, .043]]) @ R.T + p; n = -R[:, 0]
    if n @ (r.cam.c - q[0]) > 0: r.poly(q, (17, 15, 15), bias=.12)
    R, p = pose[6]; n = R[:, 1]; c = p + n * .0215; disc(r, c, n, .0095, ORA, 12, .01); disc(r, c + n * 1e-3, n, .003, SIL, 8, .014)
    for a, b in ((.006, 0), (-.006, 0), (0, .006), (0, -.006)): disc(r, c + n * 1e-3 + R[:, 0] * a + R[:, 2] * b, n, .0022, SIL, 6, .014)
    if base:
        for lo, hi, c in BASE: solid(r, box_pts(lo, hi), c)

# ---------------------------------------------------------------- box
def rectify(im, cam, R, p, P4, size):
    """texture of a planar rectangle (4 box points: texture corners tl tr br bl) out of an image"""
    w, h = size; a = (np.arange(w) + .5) / w; b = (np.arange(h) + .5) / h; A, Bv = np.meshgrid(a, b); P4 = np.asarray(P4, float)
    X = (P4[0] * ((1 - A) * (1 - Bv))[..., None] + P4[1] * (A * (1 - Bv))[..., None] + P4[2] * (A * Bv)[..., None] + P4[3] * ((1 - A) * Bv)[..., None]) @ R.T + p
    uv = cam.project(X).astype(np.float32); T = cv2.remap(im, uv[..., 0], uv[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); ok = (uv[..., 0] > 1) & (uv[..., 0] < im.shape[1] - 2) & (uv[..., 1] > 1) & (uv[..., 1] < im.shape[0] - 2); return T, ok
def wood(w, h, col, seed=0, amp=.05, vertical=True):
    g = np.random.default_rng(seed); n = g.normal(size=(h // 24 + 2, w) if vertical else (h, w // 24 + 2)).astype(np.float32); n = cv2.GaussianBlur(cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), 1.2); n /= n.std() + 1e-6
    return np.clip(np.asarray(col, np.float32)[None, None] * (1 + amp * n[..., None]), 0, 255).astype(np.uint8)
def median_col(T, ok=None):
    q = T.reshape(-1, 3) if ok is None else T[ok]; return np.median(q, 0) if len(q) else np.array([120., 150, 180])
class Box:
    """textures from the first frame"""
    def __init__(s, first, cam, R, p):
        b = B; W = b['w'] / 2 + .0085; H = b['H'] - .0028; s.W, s.H, s.Dp = W, H, .30; k = 4000        # visible (rounded) outline
        rect = lambda y0, y1, z0, z1, x=0.: np.array([[x, y0, z1], [x, y1, z1], [x, y1, z0], [x, y0, z0]]); size = lambda y0, y1, z0, z1: (int((y1 - y0) * k), int((z1 - z0) * k))
        s.door_r = rect(b['yn'], b['yf'], b['zb'], b['zt']); T, _ = rectify(first, cam, R, p, s.door_r, size(b['yn'], b['yf'], b['zb'], b['zt'])); h, w = T.shape[:2]
        m = np.zeros((h, w), np.uint8); c = int((-.0195 - b['yn']) * k); cv2.fillPoly(m, [np.array([[c - 34, 0], [w, 0], [w, 200], [c + 200, 170], [c + 40, 150], [c - 34, 40]], np.int32)], 1)   # region hidden by the strap in frame 0
        body = T[:, :c - 40]; s.door_col = median_col(body); grain = cv2.resize(body, (w, h), interpolation=cv2.INTER_LINEAR); M = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 6)[..., None]; s.door = (T * (1 - M) + grain * M).astype(np.uint8)
        z0, z1 = b['z0'], b['z0'] + b['h']; s.low_r = rect(-b['w'] / 2, b['w'] / 2, z0, z1); T, _ = rectify(first, cam, R, p, s.low_r, size(-b['w'] / 2, b['w'] / 2, z0, z1)); h, w = T.shape[:2]; c = int(w * .42); T = T.copy()
        top = cv2.GaussianBlur(T[int(h * .30):int(h * .34)].mean(0, keepdims=True).astype(np.float32), (31, 1), 0); T[:int(h * .30), c:] = top[:, c:]
        r0, r1, c0, c1 = int(h * .33), int(h * .68), int(w * .14), int(w * .97); up = cv2.GaussianBlur(T[r0 - 12:r0, c0:c1].mean(0, keepdims=True).astype(np.float32), (41, 1), 0); lo = cv2.GaussianBlur(T[r1:r1 + 12, c0:c1].mean(0, keepdims=True).astype(np.float32), (41, 1), 0); a = np.linspace(0, 1, r1 - r0)[:, None, None]; T[r0:r1, c0:c1] = np.clip(up * (1 - a) + lo * a + np.random.default_rng(3).normal(0, 1.5, (r1 - r0, c1 - c0, 1)), 0, 255)
        for i, ch in enumerate('Tea box'): cv2.putText(T, ch, (int(w * (.30 + .070 * i)), int(h * .575)), cv2.FONT_HERSHEY_COMPLEX, 2.7, tuple(float(v) for v in np.clip(median_col(T) * 1.0 + 17, 0, 255)), 3, cv2.LINE_AA)
        s.low = T
        T, ok = rectify(first, cam, R, p, [[-s.Dp, -W, H], [0, -W, H], [0, -W, 0], [-s.Dp, -W, 0]], (int(s.Dp * k), int(H * k))); s.side_col = median_col(T, ok); vis = ok.mean(0) > .8; a = int(np.argmax(vis)) if vis.any() else 0; T = T.copy(); wv = T.shape[1] - a
        if a > 0 and wv > 20:
            a = min(a + 12, T.shape[1] - 20); src = np.concatenate([T[:, a:], T[:, a:][:, ::-1]], 1); reps = a // src.shape[1] + 1; T[:, :a] = np.concatenate([src] * reps, 1)[:, -a:]
        s.side_t = T; s.edge = median_col(rectify(first, cam, R, p, rect(-W + .002, -W + .008, .04, .2), (12, 60))[0]); s.shelf = median_col(rectify(first, cam, R, p, rect(-.09, -.03, z1 + .003, b['zb'] - .003), (60, 8))[0]); s.bot = median_col(rectify(first, cam, R, p, rect(-.1, .0, .003, z0 - .003), (60, 8))[0])
        for k_ in ('edge', 'shelf', 'bot'):                          # thin strips pick up the background: keep the hue of the wood
            c = getattr(s, k_); setattr(s, k_, s.side_col * float(np.clip(c.mean() / s.side_col.mean(), .75, 1.2)) * .7 + c * .3)
        s.top_t = wood(400, 400, s.side_col * 1.05, 1); s.brown = np.array([58., 80, 122]) * (s.side_col.mean() / 128.); s.gain0 = light(R[:, 0])
def loop_strip(c, ex, ey, ez, ln, w, half):
    """white ribbon loop: list of quads. c root, ex along, ey ribbon width, ez loop thickness"""
    t = np.linspace(0, 1, 9); up = half * np.sin(np.pi * np.minimum(t * .92 + .04, 1) ** .8); C1 = [c + ex * ln * a + ez * u for a, u in zip(t, up)]; C2 = [c + ex * ln * a - ez * u for a, u in zip(t, up)]; C = C1 + [c + ex * ln * 1.03] + C2[::-1]
    return [np.array([a - ey * w, a + ey * w, b + ey * w, b - ey * w]) for a, b in zip(C[:-1], C[1:])]
WHITE = (172, 174, 175)
def draw_strap(r, quads):
    for q in quads:
        n = np.cross(q[1] - q[0], q[2] - q[1]); l = np.linalg.norm(n)
        if l < 1e-12: continue
        n /= l; g = .72 + .28 * abs(float(n @ SUN)); r.poly(q, WHITE, gain=g)
        for a, b in ((0, 3), (1, 2)):                                # ribbon thickness
            e = n * .0011; r.poly(np.array([q[a] - e, q[a] + e, q[b] + e, q[b] - e]), WHITE, gain=.95)
def draw_box(r, x, run, f):
    b = B; R, p, phi = run['R'][f], run['p'][f], run['phi'][f]; W, H, Dp = x.W, x.H, x.Dp; T = lambda P: np.asarray(P, float) @ R.T + p; th = b['side']
    def face(P, n, col=None, tex=None, gain=None, bias=0.):
        n = R @ np.asarray(n, float); X = T(P)
        if n @ (r.cam.c - X[0]) <= 0: return
        g = light(n) if gain is None else gain
        if tex is None: r.poly(X, col, gain=g, bias=bias)
        else: h, w = tex.shape[:2]; r.poly(X, tex=tex, uv=[[0, 0], [w, 0], [w, h], [0, h]], gain=g, bias=bias)
    fr = lambda y0, y1, z0, z1, xx=0.: [[xx, y0, z1], [xx, y1, z1], [xx, y1, z0], [xx, y0, z0]]; g0 = light(R[:, 0]) / x.gain0; side0 = light(-R[:, 1]) / light(-S.box_R(run['th0'])[:, 1])
    face([[-Dp, -W, H], [0, -W, H], [0, -W, 0], [-Dp, -W, 0]], (0, -1, 0), tex=x.side_t, gain=side0)
    face([[0, W, H], [-Dp, W, H], [-Dp, W, 0], [0, W, 0]], (0, 1, 0), tex=x.side_t, gain=.8); face([[-Dp, W, H], [0, W, H], [0, -W, H], [-Dp, -W, H]], (0, 0, 1), tex=x.top_t); face([[-Dp, W, H], [-Dp, -W, H], [-Dp, -W, 0], [-Dp, W, 0]], (-1, 0, 0), x.side_col); face([[-Dp, -W, 0], [0, -W, 0], [0, W, 0], [-Dp, W, 0]], (0, 0, -1), x.side_col, gain=.35)
    zs = b['z0'] + b['h']; zt = H - th
    for y0, y1, z0, z1, c in ((-W, -W + th, 0, H, x.edge), (W - th, W, 0, H, x.edge), (-W, W, zt, H, x.shelf), (-W, W, 0, b['z0'], x.bot), (-W, W, zs, b['zb'] - .001, x.shelf)): face(fr(y0, y1, z0, z1), (1, 0, 0), c, gain=g0, bias=.002)
    face(fr(-b['w'] / 2, b['w'] / 2, b['z0'], zs), (1, 0, 0), tex=x.low, gain=g0)
    draw_strap(r, [T(q) for q in loop_strip(np.array([.001, -.0165, zs - .002]), np.array([.985, 0, .17]) / 1., np.array([0, 1., 0]), np.array([-.17, 0, .985]), .034, .0036, .0050)])
    r.poly(T(fr(-.0205, -.0125, zs - .008, zs - .003)), (74, 78, 62), gain=1., bias=.0015)
    br = x.brown; iy = W - th
    if phi > .02:                                                    # inside of the upper compartment
        face(fr(-iy, iy, b['zb'], zt, -Dp * .8), (1, 0, 0), br, gain=.35); face([[0, iy, b['zb']], [0, iy, zt], [-Dp * .8, iy, zt], [-Dp * .8, iy, b['zb']]], (0, -1, 0), br, gain=.55); face([[0, -iy, b['zb']], [0, -iy, zt], [-Dp * .8, -iy, zt], [-Dp * .8, -iy, b['zb']]], (0, 1, 0), br, gain=.55); face([[0, -iy, zt], [0, iy, zt], [-Dp * .8, iy, zt], [-Dp * .8, -iy, zt]], (0, 0, -1), br, gain=.38); face([[0, -iy, b['zb'] - .001], [0, iy, b['zb'] - .001], [-Dp * .8, iy, b['zb'] - .001], [-Dp * .8, -iy, b['zb'] - .001]], (0, 0, 1), br, gain=.5)
        Rp = S.ry(phi); h = np.array([b['hx'], 0, b['hz']]); rad = b['zt'] - b['hz'] - .004; a = np.linspace(0, 62 * D, 10); xb = b['fx'] - b['hx'] - b['tk']
        for yy in (b['yn'] + .004, b['yn'] + .075, b['yf'] - .075, b['yf'] - .004):      # curved side panels that turn with the door
            P = np.r_[[[xb, yy, 0]], np.c_[xb - rad * np.sin(a), np.full(len(a), yy), rad * np.cos(a)]]; X = T(P @ Rp.T + h); r.poly(X, br, gain=.95 if (R @ np.array([0, -1., 0])) @ (r.cam.c - X[0]) > 0 else .62); E = P[1:]
            for u, v in zip(E[:-1], E[1:]): r.poly(T(np.array([u, v, v + [0, .003, 0], u + [0, .003, 0]]) @ Rp.T + h), br, gain=1.35)
    f_, k_ = S.door_points(phi); n = len(f_); Rd = R @ S.ry(phi); nd = Rd[:, 0]; X = T(f_); K = T(k_); h_, w_ = x.door.shape[:2]
    Q4 = np.array([[b['fx'] - b['hx'], yy, zz - b['hz']] for yy, zz in ((b['yn'], b['zt']), (b['yf'], b['zt']), (b['yf'], b['zb']), (b['yn'], b['zb']))]) @ S.ry(phi).T + [b['hx'], 0, b['hz']]
    if nd @ (r.cam.c - X[0]) > 0:
        r.clip_poly = None; dark = 1 - .42 * min(max(phi, 0) / 1., 1.); tri = T(Q4); r.poly(tri, tex=x.door, uv=[[0, 0], [w_, 0], [w_, h_], [0, h_]], gain=dark * (g0 if phi < .02 else 1.), bias=.001)
    else: r.poly(K, br, gain=.8)
    if phi > .02:
        for i in range(n):
            q = np.array([X[i], X[(i + 1) % n], K[(i + 1) % n], K[i]]); nn = np.cross(q[1] - q[0], q[3] - q[0]); l = np.linalg.norm(nn)
            if l < 1e-12: continue
            nn /= l; nn = nn if nn @ (q[0] - (X.mean(0) + K.mean(0)) / 2) > 0 else -nn
            if nn @ (r.cam.c - q[0]) > 0: r.poly(q, br * 1.12, gain=.55 + .55 * max(nn @ SUN, 0))
    if nd @ (r.cam.c - X[0]) > 0:                                    # slot of the strap
        c0 = (s0 := run['strap'][f][0][0]) - X[0]; o = X[0] + c0 - nd * (c0 @ nd); ey = R[:, 1] * .0042; ez = Rd[:, 2]; r.poly(np.array([o - ey + ez * .001, o + ey + ez * .001, o + ey - ez * .010, o - ey - ez * .008]), (56, 62, 66), gain=1., bias=.002)
    s = run['strap'][f]; C0 = s[0][0]; tip = s[2][0] + s[2][1][:, 0] * run['strap_len']; pts = [s[0][0], s[1][0], s[2][0], tip]; qu = []; th_ = [.0016, .0050, .0058, .0012]
    for sg in (1, -1):
        c = [pts[i] + s[min(i, 2)][1][:, 2] * th_[i] * sg for i in range(4)]; t = np.linspace(0, 3, 10); cc = np.array([[np.interp(v, range(4), [q[k] for q in c]) for k in range(3)] for v in t]); ey = s[1][1][:, 1] * run['strap_w'] * .62
        qu += [np.array([a - ey, a + ey, b_ + ey, b_ - ey]) for a, b_ in zip(cc[:-1], cc[1:])]
    e = s[2][1]; qu.append(np.array([tip + e[:, 2] * .0012 - ey, tip + e[:, 2] * .0012 + ey, tip - e[:, 2] * .0012 + ey, tip - e[:, 2] * .0012 - ey])); draw_strap(r, qu)

# ---------------------------------------------------------------- background plate from the first frame
FALL = (1., 1.)
def table_edge(x): return np.interp(x, [0, 180, 268, 330, 410, 640], [330, 322, 318.5, 322.5, 339.5, 379])     # back edge of the table in the image
def make_plate(first, cam, R, p, L):
    h, w = first.shape[:2]; im = first.astype(np.float32).copy(); yy, xx = np.mgrid[0:h, 0:w]; edge = table_edge(xx); tab = yy > edge + 1
    rob = np.zeros((h, w), np.uint8)                                 # moving robot parts in frame 0
    for l, lo, hi, c in ARM: S.hull_fill(rob, cam, box_pts(lo, hi) @ L[l][0][0].T + L[l][1][0], 1)
    for l, P in S.GRIP: S.hull_fill(rob, cam, P @ L[l][0][0].T + L[l][1][0], 1)
    rob = cv2.dilate(rob, np.ones((19, 19), np.uint8)) > 0; g = first.max(2).astype(int); hs = cv2.cvtColor(first, cv2.COLOR_BGR2HSV); zone = (xx > 398) & (xx < 612) & (yy > 70) & (yy < 366)
    dark = cv2.dilate((((g < 95) | ((hs[..., 0] < 14) & (hs[..., 1] > 120))) & zone & ~tab).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    keep = (yy > 294) & (xx > 400) & (xx < 497) & (yy < 356); gone = ((rob & zone) | dark | (zone & (yy > 84) & (xx > 405))) & ~keep & ~tab
    prof = cv2.GaussianBlur(im, (0, 0), 1.); up = np.array([prof[62:80, x].mean(0) for x in range(w)])
    def fall(c0, c1, y1):                                            # brightness of the wall down the picture, left and right of the robot
        v = cv2.GaussianBlur(im[:, c0:c1].mean(1)[None], (0, 0), 9)[0]; v = v - v[62:80].mean(0); v[y1:] = v[y1]; return v
    fl, fr_ = fall(392, 402, 322), fall(616, 634, 355); a = np.clip((xx - 402) / 214., 0, 1)[..., None]; fill = up[None] + FALL[0] * fl[:, None] * (1 - a) + FALL[1] * fr_[:, None] * a; G = gone; M = cv2.GaussianBlur(G.astype(np.float32), (0, 0), 5.)[..., None]; M = np.where(G[..., None], np.maximum(M, .6), M); near_ = cv2.dilate(((rob & zone) | dark).astype(np.uint8), np.ones((5, 5), np.uint8))[..., None] > 0; im = np.where(near_ & G[..., None], fill, im * (1 - M) + fill * M)
    # table: colour without the mirror images of box and robot
    row = np.array([np.median(im[y, 255:385], 0) if y > 324 else np.median(im[330, 255:385], 0) for y in range(h)]); row = cv2.GaussianBlur(row[None].astype(np.float32), (0, 0), 6)[0]; row2 = np.array([np.median(im[min(max(y, 384), h - 1), 590:636], 0) for y in range(h)]); row2 = cv2.GaussianBlur(row2[None].astype(np.float32), (0, 0), 6)[0]
    a = np.clip((xx - 385) / 200., 0, 1)[..., None]; tc = row[:, None] * (1 - a) + row2[:, None] * a; refl = tab & ((xx < 186) | (xx > 398)) & ~(keep & (g > -1) & (yy < 352)); M = cv2.GaussianBlur(refl.astype(np.float32), (0, 0), 3.)[..., None]; im = np.where(tab[..., None], im * (1 - M) + tc * M, im)
    # behind the box
    b = B; W = b['w'] / 2 + b['side']; bx = np.zeros((h, w), np.uint8); st = bx.copy(); S.hull_fill(bx, cam, box_pts((-.5, -W, 0), (0, W, b['H'])) @ R.T + p, 1); bx = cv2.dilate(bx, np.ones((7, 7), np.uint8))
    S.hull_fill(st, cam, box_pts((0, -.03, .092), (.050, .00, .122)) @ R.T + p, 1); white = cv2.dilate(((hs[..., 1] < 70) & (g > 120) & (xx < 200) & (((yy > 205) & (yy < 236)) | ((yy > 74) & (yy < 128) & (g > 150)))).astype(np.uint8), np.ones((5, 5), np.uint8)); bx = ((bx | (st & white)) > 0) & ~tab
    for y in range(h):
        c = np.nonzero(~bx[y] & (np.arange(w) > 90))[0]
        if not len(c): continue
        x0 = int(c[0]); src = im[y, x0 + 1:x0 + 6].mean(0) if not (58 < y < 132) else im[44:56, 200:240].mean((0, 1)); pot = 79 < y < 128 and x0 < 200; im[y, :x0 + 1][bx[y, :x0 + 1]] = src
        if pot and x0 > 187: im[y, 187:x0 + 1] = im[y, x0 + 1:x0 + 5].mean(0)
    s = np.zeros((h, w), np.uint8); s[:, :200] = bx[:, :200]; q = cv2.GaussianBlur(im.astype(np.float32), (0, 0), 2.5); im = np.where(s[..., None] > 0, q, im)
    out = np.clip(im, 0, 255).astype(np.uint8); cv2.fillPoly(out, [np.array([[492, 344], [513, 330], [513, 322], [531, 321], [533, 357], [492, 357]], np.int32)], (31, 29, 29), cv2.LINE_AA); cv2.circle(out, (521, 327), 2, (120, 118, 118), -1, cv2.LINE_AA)
    return out, tab
def undist_maps(cam, ss):
    """maps from the distorted image (ss times finer) into the pin-hole canvas (ss times finer)"""
    w, h = cam.wh; u, v = np.meshgrid((np.arange(w * ss) + .5) / ss - w / 2, (np.arange(h * ss) + .5) / ss - h / 2); u, v = u / cam.f, v / cam.f; a, b = u.copy(), v.copy()
    for _ in range(12): d = 1 + cam.k1 * (a * a + b * b); a, b = u / d, v / d
    return ((a * cam.f + w / 2) * ss - .5).astype(np.float32), ((b * cam.f + h / 2) * ss - .5).astype(np.float32)
def flat(cam): return S.Camera(cam.R, cam.c, cam.f, 0., cam.wh)
def mirror(cam): M = np.array([1, 1, -1.]); return S.Camera(cam.R * M, cam.c * M, cam.f, 0., cam.wh)
def mirror_image(cam, x, run, L, f, base, maps=None):
    """what the glossy table mirrors: colour and weight"""
    r = Raster(mirror(cam), 1); draw_box(r, x, run, f); w1 = (r.iz > 0); c = r.c.astype(np.float32); blue = (r.c[..., 0].astype(int) > r.c[..., 2].astype(int) + 25)[..., None]; c = np.where(blue, c * np.array([.37, .31, .24], np.float32), c * .13)
    r2 = Raster(mirror(cam), 1); r2.iz = r.iz.copy(); r2.c = r.c.copy(); draw_robot(r2, L, f, base); n = r2.iz > r.iz; c[n] = r2.c[n] * .25; a = (r2.iz > 0).astype(np.float32); rb = np.where(n, a, 0).astype(np.float32); c = c * a[..., None]; A = np.dstack([c, a]); q = cv2.GaussianBlur(np.dstack([c * rb[..., None], rb]), (0, 0), sigmaX=5., sigmaY=14.); A = A * (1 - rb[..., None]); A = A * (1 - q[..., 3:]) + q
    if maps is not None: A = cv2.remap(A, maps[0], maps[1], cv2.INTER_LINEAR)
    return cv2.GaussianBlur(A, (0, 0), sigmaX=1.6, sigmaY=4.)
def writer(path, wh):
    import imageio_ffmpeg
    w = imageio_ffmpeg.write_frames(path, wh, fps=10, codec='libx264', quality=8, pix_fmt_in='rgb24', macro_block_size=16, ffmpeg_log_level='error', output_params=['-threads', '1']); w.send(None); return w
def camera_frame(cam, x, run, L, f, plate, tab, maps1, maps2, rng, ss=2):
    r = Raster(flat(cam), ss); draw_box(r, x, run, f); draw_robot(r, L, f); A = np.dstack([r.c.astype(np.float32), (r.iz > 0).astype(np.float32) * 255]); A = cv2.remap(A, maps2[0], maps2[1], cv2.INTER_LINEAR); A = cv2.resize(A, cam.wh, interpolation=cv2.INTER_AREA); a = A[..., 3:] / 255
    bg = plate.astype(np.float32); m = mirror_image(cam, x, run, L, f, False, maps1); t = tab[..., None] * np.clip(m[..., 3:], 0, 1) * .85; keep = ((np.arange(480)[:, None] < 352) & (np.arange(640)[None] > 400) & (np.arange(640)[None] < 535))[..., None]; t = np.where(keep, 0, t); bg = bg * (1 - t) + np.where(t > 0, m[..., :3], 0) * (t > 0)
    im = bg * (1 - a) + A[..., :3]; im = cv2.GaussianBlur(im, (0, 0), .45) + rng.normal(0, 1.1, im.shape).astype(np.float32); return np.clip(im, 0, 255).astype(np.uint8)
def novel_view():
    b = np.array(S.C['pose_guess']); R = S.box_R(b[2]); n, e = R[:, 0], R[:, 1]; at = np.array([b[0], b[1], 0]) + n * .11 + [0, 0, .135]; eye = np.array([b[0], b[1], 0]) + n * .50 + e * .60 + [0, 0, .40]; return S.Camera.look(eye, at, 600.)
def novel_plate(cam):
    """empty table in front of a plain wall"""
    r = Raster(cam, 1); h, w = r.h, r.w; g = np.linspace(0, 1, h)[:, None, None]; r.c[:] = np.clip(np.array([214, 203, 196.]) * (1 - g * .22), 0, 255).astype(np.uint8); X = np.array([[-.62, -.75, 0], [.75, -.75, 0], [.75, .62, 0], [-.62, .62, 0]]); r.iz[:] = 1e-6; k = r.iz.copy(); r.poly(X, (66, 62, 60)); tab = r.iz > k; r.poly(X * [1, 1, 0] + [0, 0, -.02], (30, 28, 27)); return r.c.copy(), tab
def novel_frame(cam, x, run, L, f, plate, tab, ss=2):
    r = Raster(cam, ss); draw_box(r, x, run, f); draw_robot(r, L, f, True); A = np.dstack([r.c.astype(np.float32), (r.iz > 0).astype(np.float32) * 255]); A = cv2.resize(A, cam.wh, interpolation=cv2.INTER_AREA); a = A[..., 3:] / 255; m = mirror_image(cam, x, run, L, f, True); t = tab[..., None] * np.clip(m[..., 3:], 0, 1) * .85
    bg = plate.astype(np.float32); bg = bg * (1 - t) + m[..., :3] * tab[..., None]; return np.clip(bg * (1 - a) + A[..., :3], 0, 255).astype(np.uint8)
def setup(first, run, L):
    cam = S.Camera.real(); R0, p0 = run['R'][0], run['p'][0]; run['th0'] = float(np.arctan2(-R0[1, 0], -R0[0, 0])); x = Box(first, cam, R0, p0); plate, tab = make_plate(first, cam, R0, p0, L); return cam, x, plate, tab
def render(first, mask, run, L, t, out):
    cam, x, plate, tab = setup(first, run, L); m1, m2 = undist_maps(cam, 1), undist_maps(cam, 2); rng = np.random.default_rng(0); nv = novel_view(); npl, ntab = novel_plate(nv); w1, w2 = writer(os.path.join(out, 'camera.mp4'), (640, 480)), writer(os.path.join(out, 'novel.mp4'), (640, 480))
    import time; t0 = time.time(); ss = 2
    for f in range(len(t)):
        if ss == 2 and (time.time() - t0) + (time.time() - t0) / max(f, 1) * .35 * (len(t) - f) > 330: ss, m2 = 1, m1      # slow computer: coarser drawing
        w1.send(np.ascontiguousarray(camera_frame(cam, x, run, L, f, plate, tab, m1, m2, rng, ss)[..., ::-1])); w2.send(np.ascontiguousarray(novel_frame(nv, x, run, L, f, npl, ntab, ss)[..., ::-1]))
    w1.close(); w2.close()
