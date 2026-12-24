"""camera.mp4 and novel.mp4 from the simulated poses (software renderer, no GPU).

camera view: simulated pot and robot (z-buffered, shaded, with shadows) in front of first.png; what the robot and the pot
hide in first.png is filled from kitchen.png, one still image of the empty kitchen.
novel view : the kitchen as 3-D planes (counter, basin, front, back board, side panel, tap) textured from the same still image.
"""
import os, subprocess
import numpy as np, cv2
import geom as G

SKY = np.array([-.26, -.02, 1.]); SKY /= np.linalg.norm(SKY)      # direction to the lamp
KEY = np.array([.35, -.75, .55]); KEY /= np.linalg.norm(KEY)      # soft light from the camera side


def sample(im, x, y, nearest=False, outside=None):
    """bilinear lookup of im at pixel coordinates; the border is repeated unless `outside` is given"""
    h, w = im.shape[:2]; bad = (x < 0) | (y < 0) | (x > w - 1) | (y > h - 1); x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
    if nearest: v = im[np.rint(y).astype(int), np.rint(x).astype(int)]
    else:
        i, j = np.minimum(y.astype(int), h - 2), np.minimum(x.astype(int), w - 2); a, b = y - i, x - j
        if im.ndim == 3: a, b = a[:, None], b[:, None]
        v = (im[i, j] * (1 - b) + im[i, j + 1] * b) * (1 - a) + (im[i + 1, j] * (1 - b) + im[i + 1, j + 1] * b) * a
    if outside is not None: v = np.where(bad, outside, v)
    return v


# ------------------------------------------------------------------ models
def tube(p, q, r, n=28, r2=None, caps=True):
    p, q = np.array(p, float), np.array(q, float); d = q - p; L = np.linalg.norm(d); d /= L
    a = np.cross(d, [1, 0, 0] if abs(d[0]) < .8 else [0, 1, 0]); a /= np.linalg.norm(a); b = np.cross(d, a)
    V, F = G.revolve(([(0, 0)] if caps else []) + [(r, 0), (r if r2 is None else r2, L)] + ([(0, L)] if caps else []), n)
    return V @ np.array([a, b, d]) + p, F


def ball(c, r, n=24, m=12):
    t = np.linspace(0, np.pi, m); V, F = G.revolve([(max(r * np.sin(x), 1e-5), -r * np.cos(x)) for x in t], n); return V + np.array(c), F


def round_rect(hx, hy, r, z, k=5):
    P = []
    for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        for a in np.radians(np.linspace(a0, a0 + 90, k)): P.append((sx * (hx - r) + r * np.cos(a), sy * (hy - r) + r * np.sin(a), z))
    return P


BODY = 7      # gripper housing, a bluer white than the arm
COL = {G.WHITE: (246, 242, 232), BODY: (250, 229, 211), G.SILVER: (150, 158, 164), G.BLACK: (54, 47, 42), G.PAD: (124, 122, 116)}


def robot_parts(g):
    """(vertices, faces, material) in the tool frame, g = half gap"""
    H = G.hull_mesh; out = []
    body = round_rect(.024, .040, .012, -.176) + round_rect(.027, .047, .013, -.135) + round_rect(.0275, .0515, .013, -.095) + round_rect(.026, .049, .014, -.076) + round_rect(.022, .043, .014, -.070)
    out.append((*H(body), BODY))
    for sy in (1, -1):                                   # screws on the front
        for y, z in ((.032, -.150), (.040, -.130), (.0425, -.096)):
            out.append((*tube((-.0268 - .0012 * (z > -.14), sy * y, z), (-.0285, sy * y, z), .0014, 8), G.BLACK))
    out.append((*G.box_mesh((-.019, -.044, -.075), (.019, .044, -.060)), G.BLACK))
    out.append((*tube((0, 0, -.175), (0, 0, -.179), .0380), G.BLACK))
    out.append((*tube((0, 0, -.179), (0, 0, -.238), .0375, 36), G.SILVER)); out.append((*tube((0, 0, -.2085), (0, 0, -.2105), .0379, 36), G.WHITE))
    out.append((*tube((0, 0, -.238), (0, 0, -.350), .0395, 36), G.WHITE)); out.append((*ball((0, 0, -.350), .0395), G.WHITE))
    out.append((*G.box_mesh((-.012, -.054, -.218), (.0, -.038, -.204)), G.SILVER))
    for sg in (1, -1):
        y = lambda v: sg * v
        out.append((*H([(x, y(a), z) for x in (-.009, .009) for a, z in ((.030, -.118), (.046, -.124), (g + .040, -.074), (g + .034, -.060), (g + .010, -.056), (.026, -.075))]), G.BLACK))
        l, h = G.FINGER[0]; th = h[1]; zt = G.TIP_Z                      # thin plate with a bevelled end, grey pad on the inside
        out.append((*H([(x, y(g + a), z) for z, x0, x1, a1 in ((-.066, -.0085, .0085, .0095), (-.040, -.0085, .0085, .0085), (-.033, l[0], h[0], .0072), (-.003, l[0], h[0], th), (zt, l[0] + .002, h[0] - .002, th)) for x in (x0, x1) for a in (.0003, a1)]), G.BLACK))
        out.append((*H([(x, y(g + a), z) for a in (-.0004, .0005) for x, z in ((l[0], -.031), (h[0], -.031), (l[0], -.004), (h[0], -.004), (l[0] + .003, zt - .001), (h[0] - .003, zt - .001))]), G.PAD))
        out.append((*tube((-.0092, y(g + .006), -.053), (-.0108, y(g + .006), -.053), .0022, 10), G.PAD))
    return out


def arm_parts(p, R):
    """forearm, only for the looks; counter frame"""
    up, side = -R[:, 2], R[:, 1]; a = p + up * .243 - side * .088 + np.array([0, .015, 0]); d = np.array([-.70, -.10, .62]); d /= np.linalg.norm(d); b = a + d * .42
    return [(*tube(a, b, .046, 32, .058), G.WHITE), (*ball(a, .046), G.WHITE), (*tube(p + up * .345, a + d * .10, .036, 28), G.WHITE)]


# ------------------------------------------------------------------ drawing
class View:
    def __init__(self, S, ss, R, T, f, c, bg, zbg):
        self.S, self.ss, self.R, self.T, self.f, self.c = S, ss, R, T, f, np.asarray(c, float)
        self.bg, self.zbg = bg, zbg                                   # static image (S*ss) and depth
        n = S * ss; u = (np.arange(n) + .5) / ss - .5; X, Y = np.meshgrid(u, u)
        d = np.stack([(X - self.c[0]) / f, (Y - self.c[1]) / f, np.ones_like(X)], -1) @ R; self.cam = -R.T @ T; self.d = d

    def shadow(self, meshes):
        """soft shadow of the moving bodies on the counter and on the basin floor"""
        n = self.S * self.ss; out = np.ones((n, n), np.float32); z = np.where(np.isfinite(self.zbg), self.zbg, 9.)
        P = self.cam + z[..., None] * self.d; x0, x1, y0, y1 = G.SINK; e = .003
        on = (np.abs(P[..., 2]) < .006) | ((P[..., 2] < -.004) & (P[..., 0] > x0 - e) & (P[..., 0] < x1 + e) & (P[..., 1] > y0 - e) & (P[..., 1] < y1 + e))
        N = 256; ext = (-.32, .55, -.12, .30); sx, sy = N * 2 / (ext[1] - ext[0]), N / (ext[3] - ext[2])
        for level, sel in ((0., on & (P[..., 2] > -.006)), (-.068, on & (P[..., 2] <= -.006))):
            if not sel.any(): continue
            acc = np.zeros((N, 2 * N), np.float32); wide = np.zeros((N, 2 * N), np.float32)
            for V, F, h0 in meshes:
                h = V[:, 2] - level
                if h.max() < 0: continue
                q = V[:, :2] - SKY[:2] / SKY[2] * np.maximum(h, 0)[:, None]; u = np.stack([(q[:, 0] - ext[0]) * sx, (q[:, 1] - ext[2]) * sy], 1)
                m = np.zeros((N, 2 * N), np.uint8); cv2.fillConvexPoly(m, cv2.convexHull(u.astype(np.float32)).round().astype(np.int32), 1)
                hh = max(float(np.percentile(h, 10)), .0); s = (.004 + .22 * hh) * (sx + sy) / 2; k = .60 * np.exp(-hh / .16)
                acc = np.maximum(acc, k * cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(s, .8)))
                if level < 0: wide = np.maximum(wide, np.exp(-hh / .25) * cv2.GaussianBlur(m.astype(np.float32), (0, 0), .040 * (sx + sy) / 2))
            Q = P[sel]
            v = sample(acc, (Q[:, 0] - ext[0]) * sx, (Q[:, 1] - ext[2]) * sy)
            if level < 0: v = 1 - (1 - v * .7) * (1 - .55 * sample(wide, (Q[:, 0] - ext[0]) * sx, (Q[:, 1] - ext[2]) * sy))      # the steel basin mirrors less light
            out[sel] = 1 - v
        return out

    def frame(self, pose, pot, potcol):
        p, R, tp, tR, g = pose; b = G.ZBuf(self.S, self.ss, self.R, self.T, self.f, self.c); b.z = self.zbg.copy()
        rob = [(V @ tR.T + tp, F, m) for V, F, m in robot_parts(g)] + arm_parts(tp, tR)
        pm = [(V @ R.T + p, F, m) for V, F, m in pot]
        for V, F, m in pm + rob: b.draw(V, F, m)
        img = self.bg * self.shadow([(pm[0][0], None, 0)] + [(V, F, 0) for V, F, m in rob if m != G.PAD][:14])[..., None]
        hit = b.id >= 0; n = b.nrm[hit].astype(float); vd = -self.d[hit]; vd /= np.linalg.norm(vd, axis=1, keepdims=True); n *= np.sign((n * vd).sum(1))[:, None]
        ids = b.id[hit]; wh = (ids == G.WHITE) | (ids == BODY); amb = np.where(wh, .82, .64) + np.where(wh, .06, .15) * n[:, 2]; key = np.maximum(n @ KEY, 0); sky = np.maximum(n @ SKY, 0); sh = amb + .26 * key + .10 * sky
        col = np.zeros((len(ids), 3)); X = self.cam + b.z[hit][:, None] * self.d[hit]
        for m, c in list(COL.items()) + list(potcol.items()): col[ids == m] = c
        inn = ids == G.INNER                                           # inside of the pot: darker towards the bottom
        if inn.any():
            h = ((X[inn] - p) @ R)[:, 2] / G.POT['H']; sh[inn] = .52 + .46 * np.clip(h, 0, 1) + .05 * (n[inn] @ KEY)
        low = np.isin(ids, (G.BLUE, G.TAN, G.INNER)) & G.sink_open(X[:, 0], X[:, 1])           # less light reaches the pot in the basin
        sh[low] *= 1 - .09 * np.clip((.045 - X[low, 2]) / .07, 0, 1)
        hv = vd + KEY; hv /= np.linalg.norm(hv, axis=1, keepdims=True); sp = np.maximum((n * hv).sum(1), 0) ** 24
        spec = np.select([wh, ids == G.SILVER, ids == G.BLACK], [14., 60., 26.], 6.)
        img = img.copy(); img[hit] = np.clip(col * sh[:, None] + (spec * sp)[:, None], 0, 255)
        k = self.ss; S = self.S
        return np.clip(img.reshape(S, k, S, k, 3).mean((1, 3)), 0, 255).round().astype(np.uint8)


# ------------------------------------------------------------------ static backgrounds
def camera_background(first, mask):
    K = cv2.imread(os.path.join(G.HERE, 'kitchen.png')).astype(np.float32); f = first.astype(np.float32)
    d = cv2.GaussianBlur(np.abs(f - K).max(2), (0, 0), 1.2) > 14; d[95:, 96:] &= False; d[130:] = False
    d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); m = cv2.dilate(d | cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)), np.ones((7, 7), np.uint8))
    ok = m == 0; gain = np.array([np.median(f[..., c][ok] / np.maximum(K[..., c][ok], 8)) for c in range(3)]); a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)[..., None]; a = np.where(m[..., None] > 0, np.maximum(a, .999), a)
    return f * (1 - a) + np.clip(K * gain, 0, 255) * a


def up(img, ss):
    return cv2.resize(img.astype(np.float32), None, fx=ss, fy=ss, interpolation=cv2.INTER_LINEAR) if ss > 1 else img


def pot_colours(first, pos, yaw):
    """colours of body, band and inside, read off the first frame"""
    b = G.ZBuf(224, 1); R = G.rotz(yaw)
    for V, F, m in G.pot_mesh(40): b.draw(V @ R.T + pos, F, m)
    out = {}
    for m, sh, dflt in ((G.BLUE, .875, (150, 142, 108)), (G.TAN, .92, (150, 178, 205)), (G.INNER, .80, (128, 122, 92))):
        s = cv2.erode((b.id == m).astype(np.uint8), np.ones((3, 3) if m != G.TAN else (1, 1), np.uint8)) > 0
        out[m] = tuple(np.clip(np.median(first[s], 0) / sh, 0, 255)) if s.sum() > 25 else dflt
    return out


def match_colours(cam, first, mask, start, pose, pot, col):
    """scale the pot colours until the drawn first frame has the same mean colour as the real one"""
    b = G.ZBuf(224, 1); R = G.rotz(start[1]); vis = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    for V, F, m in G.pot_mesh(40): b.draw(V @ R.T + start[0], F, m)
    A = cam.frame(pose, pot, col).astype(float); out = dict(col)
    for m in (G.BLUE, G.TAN, G.INNER):
        s = (b.id == m) & vis
        if s.sum() > 25: out[m] = tuple(np.clip(np.array(col[m]) * np.clip(first[s].mean(0) / np.maximum(A[s].mean(0), 1), .7, 1.4), 0, 255))
    return out


def look_at(eye, target):
    z = np.array(target, float) - eye; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x); y = np.cross(z, x)
    R = np.array([x, y, z]); return R, -R @ np.array(eye, float)


PANEL = dict(x=-.203, y0=.105)      # wooden side panel left of the stove


def novel_background(tex, S, ss, R, T, f, c):
    """ray casting of the kitchen planes; colour from the still image where the recorded camera saw the point"""
    n = S * ss; u = (np.arange(n) + .5) / ss - .5; X, Y = np.meshgrid(u, u); cam = -R.T @ T
    d = np.stack([(X - c[0]) / f, (Y - c[1]) / f, np.ones_like(X)], -1) @ R
    K = tex.astype(np.uint8).copy(); tap = np.zeros((224, 224), np.uint8)                      # take the tap off the board; it is a 3-D object here
    cv2.fillPoly(tap, [np.array([(170, 26), (186, 26), (187, 58), (200, 58), (200, 80), (191, 88), (169, 88), (169, 58)])], 1)
    K = cv2.inpaint(K, tap, 4, cv2.INPAINT_TELEA).astype(np.float32); U = 4            # smoother texture for the close-up
    K = cv2.GaussianBlur(cv2.resize(K, None, fx=U, fy=U, interpolation=cv2.INTER_CUBIC), (0, 0), .55 * U)
    x0, x1, y0, y1 = G.SINK; X0, X1 = -.262, .50; top, bot = .55, -.50; best = np.full((n, n), np.inf); img = np.zeros((n, n, 3), np.float32)
    img[:] = np.array([62, 58, 54]) * (1.05 - .35 * (Y[..., None] / S))
    zc = np.where(np.isfinite(G.counter_depth(224, 1)), G.counter_depth(224, 1), 99.).astype(np.float32)

    def plane(axis, val, inside, dflt, shade=1., soft=0, cont=False, rim=False):
        den = d[..., axis]; lam = (val - cam[axis]) / np.where(np.abs(den) < 1e-9, 1e-9, den); P = cam + lam[..., None] * d
        ok = (lam > .05) & (lam < best) & inside(P)
        if not ok.any(): return
        uv, z = G.project(P[ok]); u_, v_ = uv[:, 0], uv[:, 1]
        smp = sample(K, (u_ + .5) * U - .5, (v_ + .5) * U - .5); vis = (z <= sample(zc, u_, v_, True, 99.) + .012) & (u_ > 0) & (u_ < 223) & (v_ > 0) & (v_ < 223)
        if cont: vis |= (v_ <= 0) & (u_ > 0) & (u_ < 223)
        w = vis.astype(np.float32)
        if soft:
            q = np.zeros((n, n), np.float32); q[ok] = w; w = w * np.clip(2 * cv2.GaussianBlur(q, (0, 0), soft)[ok] / np.maximum(cv2.GaussianBlur(ok.astype(np.float32), (0, 0), soft)[ok], .2) - 1, 0, 1)
        if rim: w = w * np.clip((-P[ok][:, 2] - .007) / .010, 0, 1)            # the counter edge must not bleed into the basin
        w = w[:, None]; img[ok] = (smp * w + np.array(dflt) * (1 - w)) * shade; best[ok] = lam[ok]
    so = lambda P: G.sink_open(P[..., 0], P[..., 1])
    plane(2, 0., lambda P: (P[..., 0] > X0) & (P[..., 0] < X1) & (P[..., 1] > G.Y_FRONT) & (P[..., 1] < G.Y_BACK) & ~so(P), (150, 178, 205))
    plane(1, G.Y_BACK, lambda P: (P[..., 0] > X0) & (P[..., 0] < X1) & (P[..., 2] > 0) & (P[..., 2] < top), (52, 48, 42), cont=True)
    plane(1, G.Y_FRONT, lambda P: (P[..., 0] > X0) & (P[..., 0] < X1) & (P[..., 2] <= 0) & (P[..., 2] > bot), (225, 228, 228))
    plane(0, X1, lambda P: (P[..., 1] > G.Y_FRONT) & (P[..., 1] < G.Y_BACK) & (P[..., 2] <= 0) & (P[..., 2] > bot), (130, 160, 188))
    plane(0, PANEL['x'], lambda P: (P[..., 1] > PANEL['y0']) & (P[..., 1] < G.Y_BACK) & (P[..., 2] > 0) & (P[..., 2] < top), (118, 138, 156), cont=True)
    plane(0, PANEL['x'] - .018, lambda P: (P[..., 1] > PANEL['y0']) & (P[..., 1] < G.Y_BACK) & (P[..., 2] > 0) & (P[..., 2] < top), (118, 138, 156))
    plane(1, PANEL['y0'], lambda P: (P[..., 0] > PANEL['x'] - .018) & (P[..., 0] < PANEL['x']) & (P[..., 2] > 0) & (P[..., 2] < top), (140, 168, 192))
    zf = -.068; grey = (122, 119, 114); inx = lambda P: (P[..., 0] > x0) & (P[..., 0] < x1); iny = lambda P: (P[..., 1] > y0) & (P[..., 1] < y1); low = lambda P: (P[..., 2] < 0) & (P[..., 2] > zf - .001)
    seen = best.copy()                                                                            # inside of the basin, only through the opening
    lamc = -cam[2] / np.where(np.abs(d[..., 2]) < 1e-9, 1e-9, d[..., 2]); thr = (lamc > 0) & so(cam + lamc[..., None] * d) & (lamc < seen); keep = best[thr].copy(); best[thr] = np.inf
    g = lambda q: (lambda P: q(P) & thr)
    plane(2, zf, g(lambda P: inx(P) & iny(P)), grey, soft=14); plane(1, y1, g(lambda P: inx(P) & low(P)), grey, .95, 8, rim=True); plane(0, x0, g(lambda P: iny(P) & low(P)), (104, 101, 97), soft=7, rim=True); plane(0, x1, g(lambda P: iny(P) & low(P)), (112, 110, 105), soft=8, rim=True); plane(1, y0, g(lambda P: inx(P) & low(P)), (96, 94, 90))
    # tap
    b = G.ZBuf(S, ss, R, T, f, c); b.z = best.copy(); tx, ty = .268, .232
    path = [(tx, ty, .06), (tx, ty, .125), (tx - .002, ty - .006, .148), (tx - .006, ty - .022, .160), (tx - .010, ty - .040, .154), (tx - .013, ty - .050, .136), (tx - .014, ty - .053, .108)]
    parts = [tube((tx, ty, 0), (tx, ty, .072), .013, 28), tube((tx, ty, .036), (tx + .032, ty - .008, .038), .010, 20), tube((tx + .030, ty - .008, .020), (tx + .034, ty - .010, .062), .0035, 12)]
    parts += [tube(p, q, .0075, 18) for p, q in zip(path[:-1], path[1:])] + [ball(p, .0075, 14, 8) for p in path[1:-1]]
    for V, F in parts: b.draw(V, F, 1)
    h = b.id == 1; nn = b.nrm[h].astype(float); vd = -d[h]; nn *= np.sign((nn * vd).sum(1))[:, None]
    img[h] = np.array([104, 100, 98]) * (.55 + .25 * nn[:, 2:3] + .45 * np.maximum(nn @ KEY, 0)[:, None]); best = b.z
    return np.clip(img, 0, 255), best


def write(path, frames, fps=5):
    import imageio_ffmpeg
    h, w = frames[0].shape[:2]
    p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-', '-an',
                          '-c:v', 'libx264', '-threads', '1', '-crf', '14', '-pix_fmt', 'yuv420p', '-r', str(fps), path], stdin=subprocess.PIPE)
    for f in frames: p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait() != 0: raise RuntimeError('ffmpeg failed')


NOVEL = dict(eye=(.86, -.46, .60), target=(.085, .075, .015), f=520., S=448)


def views(first, mask):
    bg = camera_background(first, mask); ss = 3
    cam = View(224, ss, G.CAM_R, G.CAM_T, G.CAM_F, G.CAM_C, up(bg, ss), G.counter_depth(224, ss).copy())
    so = -cam.cam[2] / np.where(cam.d[..., 2] < -1e-6, cam.d[..., 2], np.nan); Q = cam.cam + so[..., None] * cam.d; inn = np.isfinite(so) & G.sink_open(Q[..., 0], Q[..., 1])
    zf = (-.068 - cam.cam[2]) / np.where(cam.d[..., 2] < -1e-6, cam.d[..., 2], np.nan); zw = (G.SINK[3] - cam.cam[1]) / np.maximum(cam.d[..., 1], 1e-6); cam.zbg = np.where(inn, np.fmin(zf, zw) + .002, cam.zbg)
    S = NOVEL['S']; R, T = look_at(NOVEL['eye'], NOVEL['target']); c = ((S - 1) / 2, (S - 1) / 2); nb, nz = novel_background(bg, S, 2, R, T, NOVEL['f'], c)
    return cam, View(S, 2, R, T, NOVEL['f'], c, nb, nz)


def render(out, first, mask, start, poses, which=None):
    cam, nov = views(first, mask); pot = G.pot_mesh(56); col = match_colours(cam, first, mask, start, poses[0], pot, pot_colours(first, start[0], start[1])); A, B = [], []
    for i, p in enumerate(poses):
        if which is not None and i not in which: continue
        A.append(cam.frame(p, pot, col)); B.append(nov.frame(p, pot, col))
    if out: write(os.path.join(out, 'camera.mp4'), A); write(os.path.join(out, 'novel.mp4'), B)
    return A, B
