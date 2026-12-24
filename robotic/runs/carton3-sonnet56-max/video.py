"""camera.mp4 and novel.mp4. All textures come from first.png of the run being simulated."""
import time
import numpy as np
import cv2
import imageio_ffmpeg
import scene
import render
from scene import CAL, Camera

LIGHT = np.array([0.25, 0.12, 1.0]) / np.linalg.norm([0.25, 0.12, 1.0])
FRONT = np.array([0.65, 0.2, 0.75]) / np.linalg.norm([0.65, 0.2, 0.75])  # main light on the robot
# outlines in the fixed camera image (static scene)
TABLE = [(214, 276), (452, 283), (461, 290), (560, 486), (86, 486), (208, 281)]
WOOD = [(-5, 270), (212, 274), (208, 281), (86, 462), (-5, 462)]
TAPE_OUT = [(295, 368), (371.5, 371), (380, 443.5), (276.5, 434)]
TAPE_IN = [(301, 376), (358, 377.5), (364.5, 431), (290, 426)]
TAPE_LEFT = [(175, 337), (188, 337), (134, 431), (121, 431)]
HOME = [0.0, -0.436, -0.021, 0.454, 0.0, 0.875, 0.0]


def poly(shape, pts):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.array(pts) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    return m.astype(bool)


def clean_plate(first, mask_box, cam, hand, motion):
    """first frame without the robot and the box"""
    H, W = mask_box.shape
    rob = np.zeros((H, W), bool)
    joints, fingers = motion.at([0.0, 0.3, 0.6, 0.8, 1.0])
    for q, f in list(zip(joints, fingers)) + [(np.array(HOME), fingers[0])]:
        z, _ = render.trace(cam, render.robot_prims(hand, q, f))
        rob |= np.isfinite(z)
    rob = cv2.dilate(rob.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    # plus bright pixels close to the model (the real outline differs a little, e.g. a fingertip at the start)
    near = cv2.dilate(rob.astype(np.uint8), np.ones((51, 51), np.uint8)).astype(bool)
    bright = (first.min(2) > 135) & near & (np.arange(mask_box.shape[1])[None, :] < 455) & (np.arange(mask_box.shape[0])[:, None] < 272)
    rob |= cv2.dilate(bright.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    box = cv2.dilate(mask_box.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
    xs = np.arange(W)
    edge = 275.5 + (xs - 210) * 0.031  # far edge of the table
    rows = np.arange(H)[:, None]
    upper = rows < edge - 1
    img = first.copy()
    # curtain: stripes are vertical, so extend each column downwards
    m = rob & upper
    idx = np.maximum.accumulate(np.where(m, 0, rows), axis=0)
    fill = img[idx, xs[None, :].repeat(H, 0)]
    fill = cv2.blur(fill, (1, 9))
    img[m] = fill[m]
    # table: fill without the tape as a source (it would bleed), then put the tape back
    tape = poly((H, W), TAPE_OUT) & ~poly((H, W), TAPE_IN)
    wide = cv2.dilate(tape.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    top = 278
    m = ((rob | box | wide) & ~upper)[top:]
    sub = img[top:].copy()
    img[top:] = cv2.inpaint(sub, m.astype(np.uint8), 4, cv2.INPAINT_TELEA)
    seen = tape & ~box
    if seen.sum() > 50:
        color = np.median(first[seen], axis=0)
        img[wide & ~box] = first[wide & ~box]
        img[tape & box] = color  # the tape square continues under the box
    return img


# ------------------------------------------------------------------ box texture
def _face_grid(half, k, s, nu, nv):
    i, j = [a for a in range(3) if a != k]
    u, v = np.meshgrid((np.arange(nu) + .5) / nu, (np.arange(nv) + .5) / nv)
    P = np.zeros((nv, nu, 3))
    P[..., k] = s * half[k]
    P[..., i] = (2 * u - 1) * half[i] * 0.95
    P[..., j] = (2 * v - 1) * half[j] * 0.95
    return P


def box_textures(first, cam, center, Rm, half):
    tex, seen = {}, []
    for k in range(3):
        i, j = [a for a in range(3) if a != k]
        for s in (-1, 1):
            n = Rm[:, k] * s
            c = center + n * half[k]
            facing = n @ (cam.C - c) / np.linalg.norm(cam.C - c)
            if facing > 0.15:
                nu, nv = int(half[i] * 900), int(half[j] * 900)
                uv = cam.project(_face_grid(half, k, s, nu, nv) @ Rm.T + center).astype(np.float32)
                t = cv2.remap(first, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)
                tex[(k, s)] = (t, shade(n))
                seen.append(t.reshape(-1, 3))
    px = np.concatenate(seen) if seen else np.array([[95, 122, 150]])
    plain = px[px.sum(1) < 520] if (px.sum(1) < 520).any() else px
    mean = np.median(plain, axis=0)
    ref = float(np.mean([r for _, r in tex.values()])) if tex else 0.9
    rng = np.random.default_rng(0)
    for k in range(3):
        for s in (-1, 1):
            if (k, s) not in tex:
                t = np.clip(mean + rng.normal(0, 2.0, (32, 32, 1)), 0, 255).astype(np.uint8)
                tex[(k, s)] = (t, ref)
    return tex


def shade(n):
    return 0.66 + 0.40 * max(0.0, float(n @ LIGHT))


# ------------------------------------------------------------------ foreground
def draw(cam, prims, box, tex):
    """robot and box: color image, coverage, depth"""
    color = np.zeros((cam.H, cam.W, 3), np.float32)
    z = np.full((cam.H, cam.W), np.inf)
    center, Rm, half = box
    every = prims + [('box', half, center, Rm, None)]
    for kind, s, p, Q, col in every:
        bb = render.screen_box(cam, kind, s, p, Q, (0, 0, cam.W, cam.H))
        if bb is None:
            continue
        x0, y0, x1, y1 = bb
        o = (cam.C - p) @ Q
        d = cam.D[y0:y1, x0:x1] @ Q
        t, n = render.hit(kind, s, o, d)
        m = t < z[y0:y1, x0:x1]
        if not m.any():
            continue
        z[y0:y1, x0:x1][m] = t[m]
        nw = n[m] @ Q.T
        lam = np.clip(nw @ FRONT, 0, 1)
        V = cam.C - p
        hv = LIGHT + V / np.linalg.norm(V)
        spec = np.clip(nw @ (hv / np.linalg.norm(hv)), 0, 1) ** 24
        if col is not None:
            base = np.array(col, np.float32)
            bright = base.mean() > 120
            out = base * ((0.76 + 0.30 * lam) if bright else (0.72 + 0.6 * lam))[:, None] + ((16 if bright else 55) * spec)[:, None]
            if kind == 'box' and not bright:  # lighter edges, so the servo blocks stay apart
                loc = o + d[m] * t[m][:, None]
                e = np.sort(np.abs(loc) / s, axis=1)[:, 1]
                out += np.where(e > 0.84, 26, 0)[:, None]
        else:
            loc = o + d[m] * t[m][:, None]
            face = np.argmax(np.abs(loc) / s, axis=1)
            sign = np.sign(loc[np.arange(len(loc)), face])
            out = np.zeros((len(loc), 3), np.float32)
            for k in range(3):
                i, j = [a for a in range(3) if a != k]
                for sg in (-1, 1):
                    sel = (face == k) & (sign == sg)
                    if not sel.any():
                        continue
                    img, ref = tex[(k, sg)]
                    h, w = img.shape[:2]
                    u = np.clip(((loc[sel, i] / s[i] / 0.95 + 1) / 2 * w - .5), 0, w - 1.001)
                    v = np.clip(((loc[sel, j] / s[j] / 0.95 + 1) / 2 * h - .5), 0, h - 1.001)
                    a, b = u.astype(int), v.astype(int)
                    fu, fv = (u - a)[:, None], (v - b)[:, None]
                    c = (img[b, a] * (1 - fu) * (1 - fv) + img[b, a + 1] * fu * (1 - fv)
                         + img[b + 1, a] * (1 - fu) * fv + img[b + 1, a + 1] * fu * fv)
                    nn = Rm[:, k] * sg
                    gain = np.clip(shade(nn) / ref, 0.75, 1.3)
                    edge = np.maximum(np.abs(loc[sel, i]) / s[i], np.abs(loc[sel, j]) / s[j])
                    out[sel] = c * gain * np.where(edge > 0.975, 0.86, 1.0)[:, None]
        color[y0:y1, x0:x1][m] = out
    return np.clip(color, 0, 255), np.isfinite(z)


def shadows(cam, prims, box):
    zt = CAL['zt']
    m = np.zeros((cam.H, cam.W), np.uint8)
    center, Rm, half = box
    for kind, s, p, Q, _ in prims + [('box', half, center, Rm, None)]:
        P = (render._SIGNS * render.half_extent(kind, s)) @ Q.T + p
        if P[:, 2].max() < zt + 0.012:
            continue
        P = P - LIGHT * (np.maximum(P[:, 2] - zt, 0) / LIGHT[2])[:, None]
        uv = cam.project(P).astype(np.float32)
        hull = cv2.convexHull(uv)[:, 0]
        cv2.fillConvexPoly(m, np.round(hull).astype(np.int32), 255)
    return cv2.GaussianBlur(m, (0, 0), 6).astype(np.float32) / 255


def compose(cam, cam2, background, table, prims, box, tex):
    """supersampled foreground over the background"""
    color, cov = draw(cam2, prims, box, tex)
    a = cv2.resize(cov.astype(np.float32), (cam.W, cam.H), interpolation=cv2.INTER_AREA)
    c = cv2.resize(color * cov[..., None], (cam.W, cam.H), interpolation=cv2.INTER_AREA)
    sh = shadows(cam, prims, box) * table
    bg = background * (1 - 0.30 * sh)[..., None]
    out = bg * (1 - a)[..., None] + c
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def double(cam):
    c = Camera(cam.f * 2, scene.R.from_matrix(cam.Rm).as_rotvec(), cam.t, cam.cx * 2 + .5, cam.cy * 2 + .5, cam.k1, cam.W * 2, cam.H * 2)
    return c


# ------------------------------------------------------------------ static background of the new viewpoint
def novel_background(view, cam, plate):
    """table plane and curtain walls, textured from the plate by projecting each 3D point into the real camera"""
    zt = CAL['zt']
    H, W = view.H, view.W
    D, C = view.D, view.C

    def plane(axis, value):
        d = D[..., axis]
        t = (value - C[axis]) / np.where(np.abs(d) < 1e-9, 1e-9, d)
        return np.where(t > 0, t, np.inf)

    def back(uv):  # image outline -> table plane
        x, y = (np.array(uv, float) - [cam.cx, cam.cy]).T / cam.f
        s = 1 + cam.k1 * (x * x + y * y)
        d = np.stack([x / s, y / s, np.ones_like(x)], 1) @ cam.Rm
        return cam.C + d * ((zt - cam.C[2]) / d[:, 2])[:, None]

    tb, wd = back(TABLE), back(WOOD)
    wall_x = float(min(tb[:, 0].min(), wd[:, 0].min())) - 0.22
    wall_y = float(wd[:, 1].min()) - 0.25
    t_tab = plane(2, zt)
    t_bx, t_by = plane(0, wall_x), plane(1, wall_y)
    P = C + D * np.where(np.isfinite(t_tab), t_tab, 0)[..., None]

    def inside(Q):
        hull = cv2.convexHull(Q[:, :2].astype(np.float32))[:, 0]
        x, y = P[..., 0], P[..., 1]
        sgn = None
        m = np.ones((H, W), bool)
        for a, b in zip(hull, np.roll(hull, -1, 0)):
            cr = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
            ref = (b[0] - a[0]) * (hull[:, 1].mean() - a[1]) - (b[1] - a[1]) * (hull[:, 0].mean() - a[0])
            m &= cr * np.sign(ref) >= 0
        return m

    on_table = inside(tb) & np.isfinite(t_tab)
    on_wood = inside(wd) & np.isfinite(t_tab) & ~on_table
    out = np.zeros((H, W, 3), np.float32)
    out[:] = (26, 24, 24)

    def sample(Q, m):
        uv = cam.project(Q).astype(np.float32)
        img = cv2.remap(plate, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ok = m & (uv[..., 0] >= 1) & (uv[..., 0] <= cam.W - 2) & (uv[..., 1] >= 1) & (uv[..., 1] <= cam.H - 2)
        return img, ok

    img, ok = sample(P, on_table | on_wood)
    tcol = np.median(plate[poly(plate.shape[:2], TABLE)], axis=0)
    wcol = np.median(plate[poly(plate.shape[:2], WOOD)], axis=0)
    out[on_table] = tcol
    out[on_wood] = wcol
    out[ok] = img[ok]
    # curtain: mirror-repeat the striped part of the plate
    def mirror(x, lo, hi):
        L = hi - lo
        y = np.mod(x - lo, 2 * L)
        return lo + np.where(y > L, 2 * L - y, y)

    nearest_table = np.where(on_table | on_wood, t_tab, np.inf)
    for t_w, along in ((t_bx, 1), (t_by, 0)):
        Q = C + D * np.where(np.isfinite(t_w), t_w, 0)[..., None]
        other_ok = (Q[..., 1] > wall_y - 1e-6) if along == 1 else (Q[..., 0] > wall_x - 1e-6)
        m = np.isfinite(t_w) & (t_w < nearest_table) & (Q[..., 2] > zt - 0.5) & other_ok & (t_w <= np.minimum(t_bx, t_by) + 1e-9)
        u = mirror(Q[..., along] * 420 + (330 if along == 1 else 100), 45, 445).astype(np.float32)
        v = mirror(260 - (Q[..., 2] - zt) * 420, 5, 255).astype(np.float32)
        wall = cv2.remap(plate, u, v, cv2.INTER_LINEAR)
        out[m] = wall[m] * (1.0 if along == 1 else 0.8)
    table = (on_table | on_wood).astype(np.float32)
    return out, table


def writer(path, size=(640, 480)):
    w = imageio_ffmpeg.write_frames(path, size, fps=10, codec='libx264', pix_fmt_in='bgr24', pix_fmt_out='yuv420p',
                                    output_params=['-crf', '20', '-preset', 'veryfast', '-threads', '1'], macro_block_size=1)
    w.send(None)
    return w


def novel_camera():
    target = np.array([0.40, 0.0, CAL['zt'] + 0.20])
    a, e = np.radians(62), np.radians(30)
    pos = target + 1.40 * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    return Camera.look_at(pos, target, 640.0)


def render_videos(out_dir, first, mask_box, cam, hand, motion, sim, joints, budget=420.0):
    start = time.monotonic()
    plate = clean_plate(first, mask_box, cam, hand, motion)
    tex = box_textures(first, cam, sim['pos'][0], sim['rot'][0], sim['half'])
    table_cam = cv2.GaussianBlur((poly((480, 640), TABLE) | poly((480, 640), WOOD)).astype(np.float32), (0, 0), 1)
    view = novel_camera()
    bg2, table2 = novel_background(view, cam, plate)
    cams = [(cam, double(cam), plate.astype(np.float32), table_cam, writer(f'{out_dir}/camera.mp4')),
            (view, double(view), bg2, table2, writer(f'{out_dir}/novel.mp4'))]
    n, smooth, loop = len(joints), True, time.monotonic()
    for i in range(n):
        prims = render.robot_prims(hand, joints[i], sim['fingers'][i], sim['dev'][i])
        box = (sim['pos'][i], sim['rot'][i], sim['half'])
        for c, c2, bg, table, w in cams:
            w.send(np.ascontiguousarray(compose(c, c2 if smooth else c, bg, table, prims, box, tex)))
        # on a slow machine drop the supersampling rather than run out of time
        now = time.monotonic()
        if smooth and i >= 5 and (now - start) + (now - loop) / (i + 1) * (n - i - 1) > budget:
            smooth = False
    for *_, w in cams:
        w.close()
