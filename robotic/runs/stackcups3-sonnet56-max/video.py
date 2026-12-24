"""camera.mp4 (recorded camera) and novel.mp4 (another viewpoint) from the simulated states.

The only picture used is the first frame: cups are painted out of it (and any part of the arm), and what is
left is the static background. Everything that moves is drawn from the simulation and the robot model."""
import cv2
import imageio_ffmpeg
import numpy as np

import model as M
import render as RD

SS = 2                                   # supersampling


# ---------------------------------------------------------------- static background from the first frame
def clean_background(first, mask, robot0=None):
    """Remove the cups (and the arm, if visible) from the first frame; fill with matching carpet texture."""
    hole = cv2.dilate((mask > 127).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    if robot0 is not None:
        hole |= cv2.dilate(robot0.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    if not hole.any():
        return first.copy()
    img = first.astype(np.float32)
    low = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
    # black tape next to the cups is not part of the hole
    gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    tape = (gray < 80) & (mask <= 127) & (robot0 is None or ~robot0.astype(bool))
    hole[tape] = 0
    carpet = np.median(img[(hole == 0) & ~tape], 0)
    clean = (np.abs(low(img, 3) - carpet).max(2) < 30) & (hole == 0)
    # smooth colour level under the hole (normalised convolution of the surrounding carpet only)
    keep = clean.astype(np.float32)
    base = low(img * keep[..., None], 14) / (low(keep, 14)[..., None] + 1e-6)
    far = low(img * keep[..., None], 50) / (low(keep, 50)[..., None] + 1e-6)
    w = np.clip(low(keep, 14) * 8, 0, 1)[..., None]
    base = base * w + far * (1 - w)
    # grain copied from a clean patch of carpet
    detail = img - low(img, 2.5)
    source = cv2.erode(clean.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0      # keep clear of edges
    ys, xs = np.nonzero(hole)
    grain = np.zeros_like(img)
    todo = np.ones(len(ys), bool)
    for du, dv in ((-230, 0), (-230, -90), (-300, 40), (-160, 150), (180, 0), (-90, -140), (-380, 0), (0, 170)):
        u, v = xs + du, ys + dv
        ok = todo & (u >= 0) & (u < M.W) & (v >= 0) & (v < M.H)
        ok[ok] = source[v[ok], u[ok]]
        grain[ys[ok], xs[ok]] = detail[v[ok], u[ok]]
        todo &= ~ok
    if todo.any():
        rng = np.random.default_rng(0)
        grain[ys[todo], xs[todo]] = rng.normal(0, 4, (todo.sum(), 1))
    fill = np.clip(base + grain, 0, 255)
    if tape.any():
        t8 = tape.astype(np.uint8)
        line = cv2.morphologyEx(t8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) & hole
        line = cv2.morphologyEx(line, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        fill[line] = np.clip(np.median(img[tape], 0) + grain[line] * 0.4, 0, 255)
    a = np.maximum(low(hole.astype(np.float32), 1.5), hole)[..., None]     # replace the hole, feather outside it
    a[tape] = 0
    return np.clip(img * (1 - a) + fill * a, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- cameras
def scaled_camera(c, s):
    return M.Camera(c.R, c.pos, c.fx * s, c.fy * s, c.cx * s + (s - 1) / 2, c.cy * s + (s - 1) / 2, c.k1, c.k2)


def look_at(pos, target, f):
    pos, target = np.array(pos, float), np.array(target, float)
    fwd = target - pos; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    return M.Camera(np.stack([right, down, fwd]), pos, f, f, M.W / 2 - 0.5, M.H / 2 - 0.5, 0.0, 0.0)


NOVEL = dict(pos=(1.02, -0.46, 0.50), target=(0.355, 0.01, 0.095), f=660.0)


def table_edge(cam):
    """The right-hand edge of the table as a world line y = a + b x (read off the calibrated view)."""
    p = cam.hit_z([[546.0, 2.0], [622.0, 470.0]], M.Z_TABLE)
    b = (p[1, 1] - p[0, 1]) / (p[1, 0] - p[0, 0])
    return p[0, 1] - b * p[0, 0], b


def novel_background(bg, cam0, cam):
    """Table (textured from the first frame), floor and wall as seen by `cam` (at any resolution)."""
    W, H = M.W * SS, M.H * SS
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    d = cam.rays(np.c_[u.ravel(), v.ravel()].astype(float))
    C = cam.pos
    ea, eb = table_edge(cam0)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (M.Z_TABLE - C[2]) / d[:, 2]
    P = C + d * np.where(t > 0, t, 0)[:, None]
    x0, x1, y0 = -0.14, 0.78, -0.52
    on_table = (t > 0) & (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < ea + eb * P[:, 0])
    out = np.zeros((W * H, 3), np.float32)
    # wall / room behind
    g = np.clip((v.ravel() / H), 0, 1)[:, None]
    out[:] = np.array([150, 152, 155]) * (1 - g) + np.array([112, 114, 118]) * g
    # floor tiles below the table
    zf = -0.62
    tf = (zf - C[2]) / np.where(np.abs(d[:, 2]) < 1e-9, -1e-9, d[:, 2])
    F = C + d * tf[:, None]
    floor = (tf > 0) & (tf < 6.0)
    fx, fy = np.mod(F[:, 0] / 0.30, 1), np.mod(F[:, 1] / 0.30, 1)
    grout = (fx < 0.02) | (fy < 0.02)
    fade = np.clip((tf - 2.0) / 4.0, 0, 1)[:, None]
    tile = np.where(grout[:, None], np.array([70, 74, 80]), np.array([122, 126, 134]))
    out[floor] = (tile * (1 - fade) + out * fade)[floor]
    # table front/side faces
    for axis, val, lo, hi in ((0, x1, y0, None), (1, y0, x0, x1), (1, None, x0, x1), (0, x0, y0, None)):
        if axis == 0:
            s = (val - C[0]) / d[:, 0]
            Q = C + d * s[:, None]
            hit = (s > 0) & (Q[:, 1] > lo) & (Q[:, 1] < ea + eb * val)
        elif val is None:
            s = (ea + eb * C[0] - C[1]) / (d[:, 1] - eb * d[:, 0])
            Q = C + d * s[:, None]
            hit = (s > 0) & (Q[:, 0] > lo) & (Q[:, 0] < hi)
        else:
            s = (val - C[1]) / d[:, 1]
            Q = C + d * s[:, None]
            hit = (s > 0) & (Q[:, 0] > lo) & (Q[:, 0] < hi)
        hit &= (Q[:, 2] < M.Z_TABLE) & (Q[:, 2] > M.Z_TABLE - 0.035) & ~on_table
        out[hit] = (78, 92, 108) if axis == 0 else (66, 78, 94)
    # table top: the first frame projected onto the plane, carpet grain outside its field of view
    uv = cam0.project(P)[:, :2].astype(np.float32)
    mu = uv[:, 0].reshape(H, W); mv = uv[:, 1].reshape(H, W)
    tex = cv2.remap(bg, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3).astype(np.float32)
    patch = bg[120:400, 20:170].astype(np.float32)
    patch = patch - cv2.GaussianBlur(patch, (0, 0), 6)
    col = np.median(bg[100:420, 20:190].reshape(-1, 3), 0)
    iu = np.mod((P[:, 1] * 1000).astype(int), 2 * patch.shape[1] - 2)
    iv = np.mod((P[:, 0] * 1000).astype(int), 2 * patch.shape[0] - 2)
    iu = np.where(iu >= patch.shape[1], 2 * patch.shape[1] - 2 - iu, iu)
    iv = np.where(iv >= patch.shape[0], 2 * patch.shape[0] - 2 - iv, iv)
    synth = col + patch[iv, iu]
    # weight of the real picture: 1 well inside the frame, 0 outside, and never the floor beyond the table edge
    inside = np.minimum(np.minimum(uv[:, 0] - 2, M.W - 3 - uv[:, 0]), np.minimum(uv[:, 1] - 2, M.H - 3 - uv[:, 1]))
    a = np.clip(inside / 7.0, 0, 1)
    edge_dist = (ea + eb * P[:, 0]) - P[:, 1]
    a = (a * np.clip((edge_dist - 0.004) / 0.012, 0, 1))[:, None]
    top = tex * a + synth * (1 - a)
    out[on_table] = top[on_table]
    return np.clip(out, 0, 255).astype(np.uint8).reshape(H, W, 3)


def mounting_plate():
    """The black bracket the arm is screwed to (in the recorded view it is part of the photographed background)."""
    m = RD.Mesh()
    z = M.Z_TABLE
    RD.box(m, np.eye(4), (-0.045, -0.132, z), (0.041, 0.138, z + 0.009), (34, 33, 31))
    for y in (-0.115, -0.07, 0.072, 0.118):
        RD.cylinder(m, np.array([0.022, y, z + 0.008]), np.array([0.022, y, z + 0.0105]), 0.006, (60, 58, 55), seg=12, bevel=0.001)
    return [m.get() + (RD.ID_ROBOT, 20.0)]


# ---------------------------------------------------------------- per-frame composition
class Composer:
    def __init__(self, cam, background):
        """cam: camera at output resolution times SS; background: image of the same size."""
        self.cam, self.bg = cam, background

    def shadows(self, meshes, poses):
        W, H = M.W * SS, M.H * SS
        small = (M.W // 2, M.H // 2)
        # cast shadow: everything flattened onto the table along the light direction
        cast = np.zeros((H, W), np.int32)
        flat = []
        for tri, nrm, col, ident, gloss in meshes:
            lift = np.clip(tri[..., 2] - M.Z_TABLE, 0, None)
            q = tri - RD.LIGHT * (lift / RD.LIGHT[2])[..., None]
            q[..., 2] = M.Z_TABLE
            flat.append((q, nrm, col, 1, 0.0))
        RD.draw(self.cam, flat, W, H, idbuf=cast)
        cast = cv2.resize((cast > 0).astype(np.float32), small, interpolation=cv2.INTER_AREA)
        cast = cv2.GaussianBlur(cast, (0, 0), 7)
        # contact shadow under cups that are near the table or another cup
        contact = np.zeros((small[1], small[0]), np.float32)
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ring = np.c_[np.cos(a), np.sin(a), np.zeros(24)] * M.CUP_RB * 1.07
        for p in poses:
            if p[2] - M.Z_TABLE < 0.03:
                uv = self.cam.project(ring + [p[0], p[1], M.Z_TABLE])[:, :2] * (0.5 / SS)
                cv2.fillConvexPoly(contact, np.round(uv).astype(np.int32), 1.0)
        contact = cv2.GaussianBlur(contact, (0, 0), 3)
        shade = 1 - 0.20 * cast - 0.16 * contact
        return cv2.resize(shade, (W, H), interpolation=cv2.INTER_LINEAR)

    def frame(self, meshes, poses):
        shade = self.shadows(meshes, poses)
        img = cv2.multiply(self.bg.astype(np.float32), cv2.merge([shade, shade, shade]))
        img = np.clip(img, 0, 255).astype(np.uint8)
        table = img.copy()
        ids = np.zeros(img.shape[:2], np.int32)
        RD.draw(self.cam, meshes, M.W * SS, M.H * SS, img=img, idbuf=ids)
        cups = ids == RD.ID_CUP                              # thin plastic: a little of the table shows through
        img[cups] = (img[cups] * 0.93 + table[cups] * 0.07).astype(np.uint8)
        return cv2.resize(img, (M.W, M.H), interpolation=cv2.INTER_AREA)


def writer(path):
    w = imageio_ffmpeg.write_frames(path, (M.W, M.H), fps=10, codec='libx264', pix_fmt_in='bgr24',
                                    pix_fmt_out='yuv420p', macro_block_size=1, quality=None,
                                    output_params=['-crf', '19', '-preset', 'veryfast', '-threads', '1'])
    w.send(None)
    return w


def render_videos(out_dir, first, mask, rob, poses):
    cam0 = M.Camera()
    scene = RD.Scene()
    q0, g0 = RD.robot_state(rob, rob['t'][0])
    ids = np.zeros((M.H, M.W), np.int32)
    RD.draw(cam0, scene.robot(q0, g0), idbuf=ids)
    bg = clean_background(first, mask, ids == RD.ID_ROBOT)

    cam_hi = scaled_camera(cam0, SS)
    bg_hi = cv2.resize(bg, (M.W * SS, M.H * SS), interpolation=cv2.INTER_LINEAR)
    novel = look_at(NOVEL['pos'], NOVEL['target'], NOVEL['f'] * SS)
    novel.cx, novel.cy = M.W * SS / 2 - 0.5, M.H * SS / 2 - 0.5
    views = [(Composer(cam_hi, bg_hi), writer(f'{out_dir}/camera.mp4')),
             (Composer(novel, novel_background(bg, cam0, novel)), writer(f'{out_dir}/novel.mp4'))]
    plate = mounting_plate()
    for k, t in enumerate(rob['t']):
        q, g = RD.robot_state(rob, t)
        meshes = scene.cups(poses[k]) + scene.robot(q, g)
        for i, (comp, w) in enumerate(views):
            w.send(np.ascontiguousarray(comp.frame(meshes + (plate if i else []), poses[k])))
    for _, w in views:
        w.close()
