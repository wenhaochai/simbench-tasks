"""camera.mp4 (the recorded view) and novel.mp4 (another viewpoint) from one simulation run."""
import os
import numpy as np
import cv2
import imageio_ffmpeg
import model as M
import engine as E
import robot as R

W, H, SS = 640, 480, 2
LIGHT_DIR = np.array([0.15, -0.25, 1.0]) / np.linalg.norm([0.15, -0.25, 1.0])
LIGHT = (LIGHT_DIR[0], LIGHT_DIR[1], LIGHT_DIR[2], 0.66, 0.34)
LIGHT_ARM = (LIGHT_DIR[0], LIGHT_DIR[1], LIGHT_DIR[2], 0.84, 0.18)  # the white plastic stays bright on its sides
WALL_X, WALL_Y, SPLASH_TOP = 0.555, 0.077, 0.113   # granite backsplash at the back, painted wall on the left


def scaled(cam, s):
    c = np.array(cam, float)
    c[12] *= s
    c[15] = (c[15] + 0.5) * s - 0.5
    c[16] = (c[16] + 0.5) * s - 0.5
    return c


def look_at(eye, target, f):
    z = np.array(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    Rm = np.stack([x, y, z])
    return np.r_[Rm.ravel(), -Rm @ eye, f, 0.0, 0.0, 319.5, 239.5]


# ------------------------------------------------------------------ meshes of the soft parts
def tube(X, rad, sides=10):
    """closed tube through the points X with radius rad"""
    X = np.asarray(X, float)
    # subdivide for a smooth silhouette
    t = np.arange(len(X))
    u = np.linspace(0, len(X) - 1, 2 * len(X) - 1)
    Xs = np.stack([np.interp(u, t, X[:, i]) for i in range(3)], 1)
    Xs[1:-1] = 0.25 * Xs[:-2] + 0.5 * Xs[1:-1] + 0.25 * Xs[2:]
    r = np.interp(u, t, rad)
    T = np.gradient(Xs, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    T = np.r_[T[:1], T, T[-1:]]
    Xs = np.r_[Xs[:1] - T[:1] * r[0] * 0.8, Xs, Xs[-1:] + T[-1:] * r[-1] * 0.8]
    r = np.r_[r[0] * 0.25, r, r[-1] * 0.25]
    n = np.cross(T[0], [0, 0, 1.0] if abs(T[0][2]) < 0.9 else [1.0, 0, 0])
    n /= np.linalg.norm(n)
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    V = []
    for p, tg, rr in zip(Xs, T, r):  # parallel transport of the normal
        n = n - tg * (n @ tg)
        n /= np.linalg.norm(n) + 1e-12
        b = np.cross(tg, n)
        V.append(p + rr * (np.cos(ang)[:, None] * n + np.sin(ang)[:, None] * b))
    V = np.concatenate(V)
    F = []
    for i in range(len(Xs) - 1):
        for k in range(sides):
            a, b = i * sides + k, i * sides + (k + 1) % sides
            F += [(a, b, b + sides), (a, b + sides, a + sides)]
    return V, np.array(F, np.int32)


def knots(X, rad, r_thin, color):
    """two crossing loops at every thick spot, so the knots read as knots"""
    out = []
    i, n = 1, len(X)
    while i < n - 1:
        if rad[i] > 1.35 * r_thin and rad[i] >= rad[i - 1] and rad[i] >= rad[i + 1]:
            t = X[i + 1] - X[i - 1]
            t /= np.linalg.norm(t) + 1e-12
            e1 = np.cross(t, [0, 0, 1.0])
            e1 /= np.linalg.norm(e1) + 1e-12
            e2 = np.cross(t, e1)
            for k, (tilt, shift) in enumerate(((0.55, -0.0022), (-0.65, 0.0024))):
                a1 = e1 * np.cos(k * 1.3) + e2 * np.sin(k * 1.3)
                a2 = np.cross(t, a1)
                th = np.linspace(0, 2 * np.pi, 15)
                ring = X[i] + t * shift + (np.cos(th)[:, None] * a1 + np.sin(th)[:, None] * (a2 * np.cos(tilt) + t * np.sin(tilt))) * rad[i] * 0.68
                V, F = tube(ring, np.full(len(ring), rad[i] * 0.42), 8)
                out.append((V, F, np.tile(np.array(color, np.float32) * (1.0 - 0.07 * k), (len(F), 1))))
            i += 3
        else:
            i += 1
    return out


def nut(centre, axis, Rb, half, hole, color):
    """the bead: a hexagonal ring on the rope"""
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    e1 = np.cross(axis, [0, 0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    th = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    hexr = Rb / np.cos((th + np.pi / 6) % (np.pi / 3) - np.pi / 6) * np.cos(np.pi / 6)
    V = []
    for side in (-1, 1):
        for rr in (hexr, np.full(12, hole)):
            V.append(centre + axis * side * half + rr[:, None] * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2))
    V = np.concatenate(V)  # 0: outer-, 12: inner-, 24: outer+, 36: inner+
    F = []
    for k in range(12):
        j = (k + 1) % 12
        for a, b in ((0, 24), (12, 36), (0, 12), (24, 36)):
            F += [(a + k, a + j, b + j), (a + k, b + j, b + k)]
    F = np.array(F, np.int32)
    return V, F, np.tile(np.array(color, np.float32), (len(F), 1))


def soft_meshes(X, B, rrend, p, colors):
    rope_col, bead_col = colors
    V, F = tube(X, rrend)
    out = [(V, F, np.tile(np.array(rope_col, np.float32), (len(F), 1)))]
    out += knots(X, rrend, p['r_thin'] * p['r_scale'], rope_col)
    out.append(nut(B[:3], B[3:6], p['bead_r'] * 1.05, p['bead_h'], p['r_thin'] * 1.1, bead_col))
    return out


def join(meshes):
    n = 0
    V, F, C = [], [], []
    for v, f, c in meshes:
        V.append(v)
        F.append(f + n)
        C.append(c)
        n += len(v)
    return np.concatenate(V), np.concatenate(F).astype(np.int32), np.concatenate(C)


# ------------------------------------------------------------------ the static scene
# Nothing of the videos is stored: the empty bench is rebuilt from the first frame and the scene geometry.
def cast(eye, d, ztab_off):
    """first static surface on the rays eye + t * d: kind 1 counter, 2 back wall, 3 side wall (0 none), and the point"""
    kind = np.zeros(d.shape[:-1], np.uint8)
    depth = np.full(kind.shape, 1e9)
    hit = np.zeros(d.shape)
    n = np.array([-M.TABLE_TILT[0], -M.TABLE_TILT[1], 1.0])
    off = M.TABLE_Z + ztab_off + M.TABLE_TILT[1] * 0.27

    def put(t, inside, k):
        sel = inside(eye + d * t[..., None]) & (t > 0) & (t < depth)
        depth[sel] = t[sel]
        kind[sel] = k
        hit[sel] = eye + d[sel] * t[sel, None]

    with np.errstate(divide='ignore', invalid='ignore'):
        put((off - n @ eye) / (d @ n), lambda P: (P[..., 0] < WALL_X) & (P[..., 1] < WALL_Y), 1)
        put((WALL_X - eye[0]) / d[..., 0], lambda P: (P[..., 1] < WALL_Y) & (P[..., 2] > -0.03) & (P[..., 2] < 0.6), 2)
        put((WALL_Y - eye[1]) / d[..., 1], lambda P: (P[..., 0] < WALL_X) & (P[..., 2] > -0.03) & (P[..., 2] < 0.6), 3)
    return kind, hit


def paper_coords(hit):
    """position of table points in the frame of the sheet of paper"""
    x0, y0, yaw = M.PAPER_POSE
    cs, sn = np.cos(yaw), np.sin(yaw)
    return cs * (hit[..., 0] - x0) + sn * (hit[..., 1] - y0), -sn * (hit[..., 0] - x0) + cs * (hit[..., 1] - y0)


def granite_texture(sample, size=1400):
    """speckled stone with the colour distribution of `sample` (pixels of the real counter), 1 mm per texel"""
    rng = np.random.default_rng(3)
    sample = sample[np.argsort(sample @ np.array([0.11, 0.59, 0.30]))].astype(np.float32)
    sample = (0.86 * sample + 0.14 * sample.mean(0)).astype(np.uint8)
    noise = np.zeros((size, size), np.float32)
    for sigma, weight in ((0.8, 0.5), (2.2, 1.0), (6.0, 0.55)):
        layer = cv2.GaussianBlur(rng.standard_normal((size, size)).astype(np.float32), (0, 0), sigma)
        noise += weight * layer / layer.std()
    rank = np.empty(size * size, np.int64)
    rank[np.argsort(noise.ravel())] = np.arange(size * size)
    return sample[rank * len(sample) // (size * size)].reshape(size, size, 3).astype(np.uint8)


def stone_at(stone, a, b):
    res = 0.0011
    return cv2.remap(stone, ((a + 0.7) / res).astype(np.float32), ((b + 1.0) / res).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


class Bench:
    """the empty bench as the recorded camera sees it: the first frame, with what arm and rope cover painted in"""

    def __init__(self, first, mask0, depth_robot0, base_mesh, ztab_off):
        def grow(a, k):
            return cv2.dilate(a.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0

        # a wide margin around the rope, plus rope-coloured pixels nearby: its end tufts are often missing from the mask
        b, g, r = (first[..., i].astype(int) for i in range(3))
        yellow = (r - b > 30) & (g - b > 30) & (g > 90)
        cover = grow(mask0 > 0, 21) | (grow(mask0 > 0, 75) & grow(yellow, 9)) | grow(depth_robot0 < 1e8, 19)
        v, u = np.mgrid[0:H, 0:W]
        kind, hit = cast(M.CAM_CENTRE, M.rays(np.stack([u, v], -1)), ztab_off)
        pu, pv = paper_coords(hit)
        paper = (kind == 1) & (pu > 0) & (pu < M.PAPER_W) & (pv > 0) & (pv < M.PAPER_L)
        splash = (kind == 2) & (hit[..., 2] < SPLASH_TOP)
        counter = (kind == 1) & ~paper
        seen = ~cover
        # colours of the counter and of the wall, from what the first frame shows of them
        low = seen & counter & (v > 300)
        self.stone = granite_texture(first[low] if low.sum() > 500 else first[seen & counter])
        wall = seen & (((kind == 2) & ~splash) | (kind == 3))
        self.wall_col = np.median(first[wall], 0) if wall.sum() > 100 else np.array([200.0, 200.0, 200.0])
        # paper is inpainted, stone synthesised and matched to its surroundings, the wall spread from seen wall pixels,
        # and what the arm hides of its own base is drawn from the base model
        fill = cv2.inpaint(first, cover.astype(np.uint8), 7, cv2.INPAINT_TELEA)
        stone = stone_at(self.stone, hit[..., 0], hit[..., 1])
        stone[splash] = (stone_at(self.stone, hit[..., 1] + 0.3, hit[..., 2] + 0.2)[splash] * 0.9).astype(np.uint8)
        is_stone = counter | splash
        w = (seen & is_stone).astype(np.float32)[..., None]

        def local_mean(img, w, sigma, fallback=0.0):
            total = cv2.GaussianBlur(img.astype(np.float32) * w, (0, 0), sigma)
            weight = cv2.GaussianBlur(w, (0, 0), sigma)[..., None]
            return (total + 1e-3 * np.float32(fallback)) / (weight + 1e-3)

        matched = np.clip(stone + local_mean(first, w, 22) - local_mean(stone, w, 22), 0, 255).astype(np.uint8)
        fill[is_stone] = matched[is_stone]
        is_wall = (((kind == 2) & ~splash) | (kind == 3))
        plain = wall & (np.abs(first.astype(np.float32) - self.wall_col).max(-1) < 40)  # leave out cables and parts
        smooth = local_mean(first, plain.astype(np.float32)[..., None], 30, self.wall_col)
        fill[is_wall] = np.clip(smooth, 0, 255).astype(np.uint8)[is_wall]
        if (seen & paper).sum() > 500:  # the paper is filled from the bright paper around the hole
            tone = np.median(first[seen & paper], 0)
            clean = seen & paper & (np.abs(first.astype(np.float32) - tone).max(-1) < 30)
            smooth = local_mean(first, clean.astype(np.float32)[..., None], 14, tone)
            fill[paper] = np.clip(smooth, 0, 255).astype(np.uint8)[paper]
        base_depth = np.full((H, W), 1e9, np.float32)
        base_img = np.zeros((H, W, 3), np.uint8)
        E.raster(M.CAM, *base_mesh, base_depth, base_img, LIGHT_ARM)
        fill[base_depth < 1e8] = (base_img[base_depth < 1e8] * 0.82).astype(np.uint8)
        soft = cv2.GaussianBlur(cover.astype(np.float32), (0, 0), 1.5)
        soft = np.maximum(soft, cover.astype(np.float32))[..., None]
        self.image = (first * (1 - soft) + fill * soft).astype(np.uint8)
        self.floor = (kind == 1).astype(np.float32)  # where shadows can fall in this view


def novel_background(bench, cam, ztab_off):
    """ray cast the table, the paper and the walls seen from `cam`"""
    s = SS
    c = scaled(cam, s)
    Rm, t, f = c[:9].reshape(3, 3), c[9:12], c[12]
    v, u = np.mgrid[0:H * s, 0:W * s]
    d = np.stack([(u - c[15]) / f, (v - c[16]) / f, np.ones(u.shape)], -1) @ Rm
    kind, hit = cast(-Rm.T @ t, d, ztab_off)
    out = np.full(u.shape + (3,), (150, 148, 145), np.uint8)
    table = kind == 1
    out[table] = stone_at(bench.stone, hit[..., 0], hit[..., 1])[table]
    splash = (kind == 2) & (hit[..., 2] < SPLASH_TOP)
    out[splash] = (stone_at(bench.stone, hit[..., 1] + 0.3, hit[..., 2] + 0.2)[splash] * 0.9).astype(np.uint8)
    wall = ((kind == 2) & (hit[..., 2] >= SPLASH_TOP)) | (kind == 3)
    shade = np.clip(1.04 - 0.3 * np.clip(hit[..., 2], 0, 0.5), 0.8, 1.05) * np.where(kind == 3, 0.94, 1.0)
    out[wall] = np.clip(bench.wall_col * shade[wall, None], 0, 255)
    # the sheet of paper (and the tape on its corners), taken from the recorded view
    pu, pv = paper_coords(hit)
    onpaper = table & (pu > -0.012) & (pu < M.PAPER_W + 0.012) & (pv > -0.012) & (pv < M.PAPER_L + 0.012)
    ys, xs = np.nonzero(onpaper)
    pts = hit[ys, xs].copy()
    # the camera's sight line meets the calibrated paper plane, not the fitted table height
    pts[:, 2] = M.table_z(pts[:, 0], pts[:, 1])
    px = M.project(pts).astype(np.float32)
    pad = (-len(px)) % 1024  # remap wants a map narrower than 32768
    grid = np.r_[px, np.zeros((pad, 2), np.float32)].reshape(-1, 1024, 2)
    col = cv2.remap(bench.image, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    col = col.reshape(-1, 3)[:len(px)]
    inside = (pu[ys, xs] > 0.001) & (pu[ys, xs] < M.PAPER_W - 0.001) & (pv[ys, xs] > 0.001) & (pv[ys, xs] < M.PAPER_L - 0.001)
    tape = col[:, 0].astype(int) > col[:, 2].astype(int) + 40
    use = inside | tape
    out[ys[use], xs[use]] = col[use]
    floor = cv2.resize(table.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    return cv2.resize(out, (W, H), interpolation=cv2.INTER_AREA), floor


# ------------------------------------------------------------------ frames
class View:
    def __init__(self, cam, background, floor, draw_base, base_mesh):
        self.cam = scaled(cam, SS)
        self.cam1 = np.array(cam, float)
        self.bg = background.astype(np.float32)
        self.floor = floor
        self.draw_base = draw_base
        self.base_depth = np.full((H * SS, W * SS), 1e9, np.float32)
        self.base_img = np.zeros((H * SS, W * SS, 3), np.uint8)
        E.raster(self.cam, *base_mesh, self.base_depth, self.base_img, LIGHT_ARM)

    def shadow(self, arm, X, rrend, ztab_off):
        def drop(P):
            h = P[:, 2] - (M.table_z(P[:, 0], P[:, 1]) + ztab_off)
            Q = P - LIGHT_DIR * (h / LIGHT_DIR[2])[:, None]
            Q[:, 2] += 0.0005
            return Q, np.maximum(h, 0)

        Q, h = drop(np.asarray(X))
        near = E.rope_mask(Q, rrend * 1.15, np.zeros(6), dict(bead_r=0, bead_h=0, bead_draw=0), cam=self.cam1)
        sh = 0.30 * cv2.GaussianBlur(near.astype(np.float32), (0, 0), 2.0 + 25 * float(np.median(h)))
        V, F, C = arm
        Q, h = drop(V)
        dp = np.full((H, W), 1e9, np.float32)
        E.raster(self.cam1, Q, F, C, dp)
        sh2 = 0.22 * cv2.GaussianBlur((dp < 1e8).astype(np.float32), (0, 0), 7.0)
        return 1 - (np.maximum(sh, sh2) * self.floor)[..., None]

    def frame(self, arm, soft, X, rrend, ztab_off):
        depth = np.full((H * SS, W * SS), 1e9, np.float32)
        img = np.zeros((H * SS, W * SS, 3), np.uint8)
        E.raster(self.cam, *arm, depth, img, LIGHT_ARM)
        E.raster(self.cam, *soft, depth, img, LIGHT)
        if self.draw_base:
            sel = self.base_depth < depth
            img[sel] = self.base_img[sel]
            depth[sel] = self.base_depth[sel]
            alpha = depth < 1e8
        else:  # the base is already in the picture: it only hides things
            alpha = depth < self.base_depth
            alpha &= depth < 1e8
        img[~alpha] = 0
        a = cv2.resize(alpha.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)[..., None]
        col = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)  # premultiplied by alpha
        bg = self.bg * self.shadow(arm, X, rrend, ztab_off)
        return np.clip(bg * (1 - a) + col, 0, 255).astype(np.uint8)


def writer(path):
    w = imageio_ffmpeg.write_frames(path, (W, H), fps=10, codec='libx264', pix_fmt_in='bgr24', quality=7,
                                    output_params=['-threads', '1'], macro_block_size=16)
    w.send(None)
    return w


def render(out_dir, first, mask0, motion, X, B, init, p):
    q, g = motion(motion.t, M.TAU + p['dtau'])
    F = M.frames(q)
    ztab_off = p['dz']
    base = R.Mesh()
    R.base(base)
    base = base.get()
    mesh0 = R.scene_mesh(F, 0, g[0], p, static=False)
    depth0 = np.full((H, W), 1e9, np.float32)
    E.raster(M.CAM, *mesh0, depth0)
    bench = Bench(first, mask0, depth0, base, ztab_off)
    # rope colour as seen in the first frame
    gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    sel = (mask0 > 0) & (gray > 110)
    rope_col = np.percentile(first[sel], 80, 0) * [1.13, 1.22, 1.25] if sel.sum() > 50 else np.array([145, 215, 232])
    colors = (np.clip(rope_col, 0, 255), (52, 50, 52))
    # recorded view: keep the static base of the arm from the picture
    cam_view = View(M.CAM, bench.image, bench.floor, False, base)
    target = np.array([0.02, -0.22, 0.04])
    eye = target + np.array([0.30, -0.36, 0.37])
    ncam = look_at(eye, target, 590.0)
    nov_view = View(ncam, *novel_background(bench, ncam, ztab_off), True, base)
    w1 = writer(os.path.join(out_dir, 'camera.mp4'))
    w2 = writer(os.path.join(out_dir, 'novel.mp4'))
    for k in range(len(motion.t)):
        arm = R.scene_mesh(F, k, g[k], p, static=False)
        soft = join(soft_meshes(X[k], B[k], init['rrend'], p, colors))
        w1.send(np.ascontiguousarray(cam_view.frame(arm, soft, X[k], init['rrend'], ztab_off)))
        w2.send(np.ascontiguousarray(nov_view.frame(arm, soft, X[k], init['rrend'], ztab_off)))
    w1.close()
    w2.close()
