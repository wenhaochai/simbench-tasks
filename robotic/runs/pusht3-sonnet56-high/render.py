"""Software renderer (numpy z-buffer): the recorded camera and a second viewpoint.

camera.mp4: the block, stick and arm are drawn in 3D over a picture of the empty scene
(plate.png, with its colour balance taken from the test's first frame).
novel.mp4: a 3D room seen from the side; the table top is textured with the same picture.
"""
import os
import time

import cv2
import imageio_ffmpeg
import numpy as np

import geometry as G
import robot

LIGHT = np.array([0.22, -0.12, 1.0])
LIGHT /= np.linalg.norm(LIGHT)
TABLE_PX = np.array([[15.5, 72.5], [309.0, 71.3], [381.0, 229.0], [-53.0, 229.0]])
TABLE_W = np.c_[G.backproject(TABLE_PX, G.ZT), np.full(4, G.ZT)]
BLOCK_RGB = ((168, 36, 30), 0.08)
CHUNK = 800_000            # rasteriser batch size (limits memory use)


class Camera:
    def __init__(self, R, t, f, cx, cy, w, h, k1=0.0):
        self.R, self.t, self.f, self.cx, self.cy, self.w, self.h, self.k1 = R, t, f, cx, cy, w, h, k1
        self.pos = -R.T @ t

    @classmethod
    def recorded(cls, ss):
        return cls(G.R, G.TVEC, G.F * ss, G.CX * ss + (ss - 1) / 2,
                   G.CY * ss + (ss - 1) / 2, 320 * ss, 240 * ss, G.K1)

    @classmethod
    def look_at(cls, eye, target, f, w, h):
        eye, target = np.asarray(eye, float), np.asarray(target, float)
        fwd = target - eye
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 0, 1])
        right /= np.linalg.norm(right)
        R = np.stack([right, np.cross(fwd, right), fwd])
        return cls(R, -R @ eye, f, (w - 1) / 2, (h - 1) / 2, w, h)

    def project(self, X):
        Xc = X @ self.R.T + self.t
        z = Xc[..., 2]
        xn = Xc[..., :2] / np.maximum(z, 1e-6)[..., None]
        if self.k1:
            xn = xn * (1 + self.k1 * (xn ** 2).sum(-1, keepdims=True))
        return xn * self.f + [self.cx, self.cy], z


def raster(cam, V):
    """V (M, 3, 3) world triangles -> pixel list, triangle index, barycentrics, 1/z."""
    uv, z = cam.project(V)
    ids = np.nonzero((z > 0.05).all(1))[0]
    uv, z = uv[ids], z[ids]
    x, y = uv[..., 0], uv[..., 1]
    x0 = np.clip(np.ceil(x.min(1)), 0, cam.w).astype(np.int64)
    x1 = np.clip(np.floor(x.max(1)) + 1, 0, cam.w).astype(np.int64)
    y0 = np.clip(np.ceil(y.min(1)), 0, cam.h).astype(np.int64)
    y1 = np.clip(np.floor(y.max(1)) + 1, 0, cam.h).astype(np.int64)
    area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    bw, bh = np.maximum(x1 - x0, 0), np.maximum(y1 - y0, 0)
    n = bw * bh * (np.abs(area) > 1e-9)
    # work through the triangles in batches of about CHUNK candidate pixels
    nearest = np.zeros(cam.w * cam.h)
    who = np.zeros(cam.w * cam.h, np.int64)
    bary = np.zeros((cam.w * cam.h, 3))
    batch = (np.cumsum(n) - n) // CHUNK
    for k in np.unique(batch):
        sub = np.nonzero(batch == k)[0]
        m = n[sub]
        tri = np.repeat(sub, m)
        local = np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m)
        px = x0[tri] + local % bw[tri]
        py = y0[tri] + local // bw[tri]
        ax, ay = x[tri] - px[:, None], y[tri] - py[:, None]
        ia = 1.0 / area[tri]
        b0 = (ax[:, 1] * ay[:, 2] - ax[:, 2] * ay[:, 1]) * ia
        b1 = (ax[:, 2] * ay[:, 0] - ax[:, 0] * ay[:, 2]) * ia
        b2 = 1 - b0 - b1
        ok = (b0 >= -1e-7) & (b1 >= -1e-7) & (b2 >= -1e-7)
        tri, px, py = tri[ok], px[ok], py[ok]
        b = np.stack([b0[ok], b1[ok], b2[ok]], 1) / z[tri]
        iz = b.sum(1)
        pix = py * cam.w + px
        order = np.argsort(iz, kind='stable')           # nearest written last
        winner = np.full(cam.w * cam.h, -1, np.int64)
        winner[pix[order]] = order
        sel = winner[winner >= 0]
        sel = sel[iz[sel] > nearest[pix[sel]]]
        nearest[pix[sel]] = iz[sel]
        who[pix[sel]] = tri[sel]
        bary[pix[sel]] = b[sel]
    hit = np.nonzero(nearest > 0)[0]
    iz = nearest[hit]
    return hit, ids[who[hit]], bary[hit] / iz[:, None], iz


def draw(cam, mesh_arrays, textures=None):
    """Shade a mesh. Returns colour (h, w, 3) float RGB and 1/z (0 where empty)."""
    V, N, C, S, M = mesh_arrays
    col = np.zeros((cam.h * cam.w, 3), np.float32)
    depth = np.zeros(cam.h * cam.w, np.float32)
    mat = np.full(cam.h * cam.w, -1, np.int8)
    pix, tri, b, iz = raster(cam, V)
    if len(pix):
        P = np.einsum('ij,ijk->ik', b, V[tri])
        n = np.einsum('ij,ijk->ik', b, N[tri])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        view = cam.pos - P
        view /= np.linalg.norm(view, axis=1, keepdims=True)
        facing = (n * view).sum(1)
        n[facing < 0] *= -1
        facing = np.abs(facing)
        dif = np.clip(n @ LIGHT, 0, 1)
        half = view + LIGHT
        half /= np.linalg.norm(half, axis=1, keepdims=True)
        spec = S[tri] * np.clip((n * half).sum(1), 0, 1) ** 18
        shade = 0.36 + 0.50 * dif + 0.20 * facing
        c = C[tri] * shade[:, None] + 150 * spec[:, None]
        metal = S[tri] > 0.5
        if metal.any():                      # brushed aluminium: bright and dark bands
            band = n[metal] @ np.array([0.45, 0.89, 0.1])
            c[metal] *= (0.82 + 0.38 * np.exp(-((band + 0.25) / 0.22) ** 2)
                         + 0.25 * np.exp(-((band - 0.65) / 0.15) ** 2)
                         - 0.22 * np.exp(-((band - 0.2) / 0.2) ** 2))[:, None]
        m = M[tri]
        if textures:
            for k, fn in textures.items():
                s = m == k
                if s.any():
                    c[s] = fn(P[s])
        col[pix] = np.clip(c, 0, 255)
        depth[pix] = iz
        mat[pix] = m
    return col.reshape(cam.h, cam.w, 3), depth.reshape(cam.h, cam.w), mat.reshape(cam.h, cam.w)


def add_block(mesh, pose):
    v = G.block_vertices(pose)
    bot, top = v[:8], v[8:]
    for i in range(8):
        j = (i + 1) % 8
        mesh.quad(bot[i], bot[j], top[j], top[i], BLOCK_RGB)
    # the top face is split into the bar and the stem
    for idx in ((0, 5, 6, 7), (1, 2, 3, 4)):
        for face, nz in ((top, 1.0), (bot, -1.0)):
            a, b, c, d = face[list(idx)]
            mesh.quad(a, b, c, d, BLOCK_RGB, normal=[0, 0, nz])


def shadow_mask(cam, V, table):
    """Soft shadow of the moving things on the table, as a factor per pixel."""
    Vt = V - LIGHT * ((V[..., 2:3] - G.ZT) / LIGHT[2])
    height = np.clip(V[..., 2].mean(1) - G.ZT, 0, None)
    out = np.zeros((cam.h, cam.w), np.float32)
    s = cam.w / 320.0
    # low things cast a sharp, dark shadow; high things a broad faint one
    for sel, sigma, strength in ((height < 0.07, 2.2, 0.14), (height >= 0.07, 9.0, 0.17)):
        if not sel.any():
            continue
        pix = raster(cam, Vt[sel])[0]
        m = np.zeros(cam.w * cam.h, np.float32)
        m[pix] = 1
        m = cv2.GaussianBlur(m.reshape(cam.h, cam.w), (0, 0), sigma * s)
        out += strength * m
    return 1 - np.minimum(out, 0.3) * table


def compose(static, dyn, shade):
    sc, sd = static
    dc, dd = dyn
    base = sc * shade[..., None]
    return np.where((dd > sd)[..., None], dc, base)


# ---------------------------------------------------------------- recorded camera

def background(first_bgr, pose0, tip0):
    """The static scene: the stored plate, with the colour balance of the first frame."""
    plate = cv2.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plate.png'))
    plate = plate.astype(np.float32)
    mesh = robot.Mesh()
    robot.build(mesh, *tip0)
    add_block(mesh, pose0)
    cam = Camera.recorded(1)
    near = np.zeros(320 * 240, np.uint8)
    near[raster(cam, mesh.arrays()[0])[0]] = 1
    near = cv2.dilate(near.reshape(240, 320), np.ones((21, 21), np.uint8)) > 0
    first = first_bgr.astype(np.float32)
    free = ~near
    free[:80] = False                       # compare on the table, away from arm and block
    gain = np.median((first[free] + 1) / (plate[free] + 1), axis=0)
    return np.clip(plate * np.clip(gain, 0.8, 1.25), 0, 255)[..., ::-1].copy()      # RGB


def table_mask(cam):
    uv = cam.project(TABLE_W)[0]
    m = np.zeros((cam.h, cam.w), np.uint8)
    cv2.fillPoly(m, [np.round(uv).astype(np.int32)], 1)
    return m.astype(np.float32)


# ---------------------------------------------------------------- second viewpoint

def room(bg_rgb):
    """Static 3D scene around the table, for the other viewpoint."""
    mesh = robot.Mesh()
    big = cv2.resize(bg_rgb.astype(np.float32), (1280, 960), interpolation=cv2.INTER_CUBIC)

    def table_tex(P):
        uv = (G.project(P) + 0.5) * 4 - 0.5
        # parts of the table outside the recorded picture repeat its edge colour
        mx = np.clip(uv[:, 0], 14 * 4, 308 * 4).astype(np.float32)
        my = np.clip(uv[:, 1], 75 * 4, 226 * 4).astype(np.float32)
        out = np.empty((len(P), 3), np.float32)
        for i in range(0, len(P), 30000):
            out[i:i + 30000] = cv2.remap(big, mx[i:i + 30000, None], my[i:i + 30000, None],
                                         cv2.INTER_LINEAR)[:, 0]
        return out

    wall_rgb = tuple(np.median(bg_rgb[8:40, 250:262].reshape(-1, 3), axis=0))
    up = [0, 0, 1]
    bl, br, fr, fl = TABLE_W
    # table top (textured), its edge, and legs
    n = 8
    for i in range(n):
        for j in range(n):
            def p(a, b):
                return (bl * (1 - a) + br * a) * (1 - b) + (fl * (1 - a) + fr * a) * b
            mesh.quad(p(i / n, j / n), p((i + 1) / n, j / n), p((i + 1) / n, (j + 1) / n),
                      p(i / n, (j + 1) / n), ((180, 180, 184), 0), normal=up, mat=1)
    drop = np.array([0, 0, 0.035])
    for a, b in ((bl, br), (br, fr), (fr, fl), (fl, bl)):
        mesh.quad(a, b, b - drop, a - drop, ((150, 148, 144), 0.05))
    centre = TABLE_W.mean(0)
    for c in TABLE_W:
        foot = c + (centre - c) * 0.07
        mesh.cylinder(foot - [0, 0, 0.74], foot - drop, 0.028, ((45, 45, 48), 0.1), seg=10)
    floor = G.ZT - 0.74
    xw = min(bl[0], br[0]) - 0.40
    ys = np.linspace(-1.35, 1.35, 10)
    xs = np.linspace(xw, 1.6, 9)
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            mesh.quad([xs[i], ys[j], floor], [xs[i + 1], ys[j], floor],
                      [xs[i + 1], ys[j + 1], floor], [xs[i], ys[j + 1], floor],
                      ((124, 118, 110), 0), normal=up)
    for j in range(len(ys) - 1):
        for z0, z1, col in ((floor, -0.20, wall_rgb), (-0.20, -0.11, (52, 50, 42)),
                            (-0.11, 0.95, wall_rgb)):
            mesh.quad([xw, ys[j], z0], [xw, ys[j + 1], z0], [xw, ys[j + 1], z1],
                      [xw, ys[j], z1], ((np.array(col) * 1.35).tolist(), 0), normal=[1, 0, 0])

    def on_wall(u, v):
        """World point on the back wall seen at pixel (u, v) of the recorded camera."""
        d = np.array([(u - G.CX) / G.F, (v - G.CY) / G.F, 1.0]) @ G.R
        return G.CAM_POS + d * ((xw + 0.006 - G.CAM_POS[0]) / d[0])

    for u, v in ((209, 20), (275, 20), (55, 20)):            # wall sockets
        c = on_wall(u, v)
        mesh.quad(c + [0, -0.045, -0.028], c + [0, 0.045, -0.028], c + [0, 0.045, 0.028],
                  c + [0, -0.045, 0.028], ((92, 88, 72), 0.1), normal=[1, 0, 0])
    for u0, v0, u1, v1, r in ((45, 0, 66, 70, 0.016), (73, 0, 90, 70, 0.016),
                              (8, 0, 36, 70, 0.022), (320, 30, 305, 70, 0.012)):
        top, low = on_wall(u0, v0), on_wall(u1, v1)          # slanted frame posts
        foot = low + (low - top) * ((floor - low[2]) / (low[2] - top[2]))
        mesh.cylinder(top, foot, r, ((24, 24, 26), 0.1), seg=8)
    for a, b in (((93, 0), (110, 34)), ((110, 34), (124, 55)), ((124, 55), (148, 71)),
                 ((207, 24), (193, 52))):                    # hanging cables
        mesh.cylinder(on_wall(*a), on_wall(*b), 0.006, robot.BLACK, seg=6)
    robot.add_pedestal(mesh)
    return mesh.arrays(), {1: table_tex}


# ---------------------------------------------------------------- videos

def _writer(path, size):
    w = imageio_ffmpeg.write_frames(path, size, fps=10, codec='libx264', quality=8,
                                    pix_fmt_in='rgb24', pix_fmt_out='yuv420p',
                                    macro_block_size=16, output_params=['-threads', '1'])
    w.send(None)
    return w


def _small(img, size):
    out = cv2.resize(img.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))


class Views:
    """Both cameras with their static pictures, at `ss` x `ss` supersampling."""

    def __init__(self, bg, ss):
        cam = Camera.recorded(ss)
        big = bg if ss == 1 else np.clip(cv2.resize(bg, (320 * ss, 240 * ss),
                                                    interpolation=cv2.INTER_CUBIC), 0, 255)
        still = (big, np.zeros((240 * ss, 320 * ss), np.float32))

        eye, target = [1.05, -0.95, 0.83], [0.40, -0.02, 0.08]
        cam2 = Camera.look_at(eye, target, 500.0 * ss, 640 * ss, 480 * ss)
        mesh_static, tex = room(bg)
        sc, sd, sm = draw(cam2, mesh_static, tex)
        sc[sd == 0] = (60, 58, 56)

        self.items = ((cam, still, table_mask(cam), (320, 240)),
                      (cam2, (sc, sd), (sm == 1).astype(np.float32), (640, 480)))

    def frames(self, mesh_arrays):
        for cam, still, table, size in self.items:
            col, depth, _ = draw(cam, mesh_arrays)
            img = compose(still, (col, depth), shadow_mask(cam, mesh_arrays[0], table))
            yield _small(img, size)


def videos(out_dir, first_bgr, tips, poses, budget=450.0):
    """Write camera.mp4 and novel.mp4; drops supersampling if a long run would overrun."""
    start = time.time()
    bg = background(first_bgr, poses[0], tips[0])
    views = Views(bg, 2)
    writers = (_writer(os.path.join(out_dir, 'camera.mp4'), (320, 240)),
               _writer(os.path.join(out_dir, 'novel.mp4'), (640, 480)))
    n, fine = len(poses), True
    for k, (tip, pose) in enumerate(zip(tips, poses)):
        if fine and k >= 10:
            used = time.time() - start
            if used + used / k * (n - k) > budget:
                views, fine = Views(bg, 1), False
        mesh = robot.Mesh()
        robot.build(mesh, *tip)
        add_block(mesh, pose)
        for writer, img in zip(writers, views.frames(mesh.arrays())):
            writer.send(img)
    for writer in writers:
        writer.close()
