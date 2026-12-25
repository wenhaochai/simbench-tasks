"""camera.mp4 (the recorded viewpoint over the cleaned first frame) and novel.mp4 (a viewpoint from the other side
of the table, with the whole scene rebuilt in 3D)."""
import cv2
import imageio_ffmpeg
import numpy as np
import background
import camera
import detect
import params as P
import render

NOVEL_POS, NOVEL_TARGET, NOVEL_F = (1.50, 0.72, 1.66), (0.60, 0.02, 0.99), 820.0


def writer(path, w=P.IMG_W, h=P.IMG_H):
    g = imageio_ffmpeg.write_frames(path, (w, h), fps=10, codec='libx264', pix_fmt_in='bgr24',
                                    pix_fmt_out='yuv420p', macro_block_size=16, quality=None,
                                    output_params=['-crf', '19', '-preset', 'veryfast', '-threads', '1'],
                                    ffmpeg_log_level='error')
    g.send(None)
    return g


def shadow_layer(cam, prims, sim_racket):
    """soft shadows on the table: every part is squashed onto it along the light direction"""
    L = render.LIGHT
    caps = []
    for pr in prims:
        if pr['kind'] == 'box':
            continue
        a, b = pr['a'].copy(), pr['b'].copy()
        if min(a[2], b[2]) < P.TABLE_Z - 0.02:
            continue
        for p in (a, b):
            p -= L * (p[2] - P.TABLE_Z) / L[2]
            p[2] = P.TABLE_Z
        caps.append((a, b, pr['r']))
    m = detect.draw_capsules(cam, caps).astype(np.float32)
    pos, R = sim_racket
    th = np.linspace(0, 2 * np.pi, 40)
    ring = pos + np.c_[P.NET_AX * np.cos(th), P.NET_AY * np.sin(th), 0 * th] @ R.T
    ring = ring - L * ((ring[:, 2] - P.TABLE_Z) / L[2])[:, None]
    net = np.zeros(m.shape, np.uint8)
    cv2.fillPoly(net, [np.round(cam.project(ring)).astype(np.int32)], 1)
    m = np.maximum(m, 0.3 * net)
    return cv2.GaussianBlur(m, (0, 0), 5.0)


def compose(cam, base, on_table, sim, rec, k, arm_pts, colours, extra=(), depth=None):
    ball = render.ball_prim(sim['ball'][k], colours)
    racket = (sim['racket_p'][k], sim['racket_R'][k])
    prims = (render.robot_prims(sim, rec, k, arm_pts) + render.racket_prims(*racket, colours))
    fallen = sim['ball'][k][2] < P.TABLE_Z - 0.01
    if not fallen:
        prims.append(ball)
    img = base.astype(np.float32)
    sh = shadow_layer(cam, prims, racket) * on_table
    img *= (1.0 - 0.34 * sh)[..., None]
    if not fallen:                                # the ball also has its own darker, soft shadow
        c = sim['ball'][k]
        foot = c - render.LIGHT * (c[2] - P.TABLE_Z) / render.LIGHT[2]
        dark = detect.draw_capsules(cam, [(foot, foot, 1.05 * ball['r'])]).astype(np.float32)
        img *= (1.0 - 0.3 * cv2.GaussianBlur(dark, (0, 0), 6.0) * on_table)[..., None]
    if fallen:                                    # below the table top: visible only where the table is not
        only = render.cast(cam, [ball])
        only.idx[on_table > 0.5] = -1
        render.shade(cam, [ball], only, img)
    buf = render.Buffers(cam)
    if depth is not None:                         # static geometry that may hide the robot
        buf.t[:] = depth
    buf = render.cast(cam, list(extra) + prims, buf)
    render.shade(cam, list(extra) + prims, buf, img)
    render.draw_net(cam, buf, img, *racket, (232, 232, 228))
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- the rebuilt scene for the other viewpoint
def toy_solids(cam0, img, hole):
    """the toys standing on the cloth: every coloured blob becomes either a low block with its outline (blocks,
    biscuits, discs) or, where it looks taller than wide, a cup with a rounded top (the cupcakes)"""
    cloth = background.cloth_region(cam0).astype(np.uint8)
    wide = cv2.dilate(cloth, np.ones((9, 9), np.uint8)) > 0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    colourful = (hsv[..., 1] > 100) | ((hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 72))
    m = (((colourful & wide) | ((hsv[..., 2] < 60) & (cloth > 0))) & ~hole).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    blobs = []
    hue = hsv[..., 0].astype(int)
    classes = [(hue < 10) | (hue > 170), (hue >= 10) & (hue < 27), (hue >= 27) & (hue < 90), (hue >= 90) & (hue <= 130)]
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_WIDTH] <= 130:
            blobs.append(lab == i)
            continue
        for cl in classes:                       # toys that touch in the picture: separate them by colour
            part = cv2.morphologyEx(((lab == i) & cl).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            k, sub = cv2.connectedComponents(part)
            blobs += [sub == j for j in range(1, k)]
    prisms, domes = [], []
    for blob in blobs:
        area = int(blob.sum())
        if area < 350:
            continue
        x, y, w, h = cv2.boundingRect(blob.astype(np.uint8))
        if w > 130 or h > 130:
            continue
        pix = img[blob].astype(float)
        width = w * cam0.depth(cam0.on_plane([(x + 0.5 * w, y + 0.5 * h)], P.TABLE_Z)[0]) / cam0.f
        if width > 0.065 and h > 0.95 * w:                                  # cupcake
            foot = cam0.on_plane([(x + 0.5 * w, y + h - 0.32 * w)], P.TABLE_Z)[0]
            r = 0.46 * w * cam0.depth(foot) / cam0.f
            th = np.linspace(0, 2 * np.pi, 15)[:-1]
            ring = foot[:2] + r * np.c_[np.cos(th), np.sin(th)]
            low = np.median(img[y + int(0.6 * h):y + h, x:x + w][blob[y + int(0.6 * h):y + h, x:x + w]], axis=0)
            high = np.median(img[y:y + int(0.6 * h), x:x + w][blob[y:y + int(0.6 * h), x:x + w]], axis=0)
            prisms.append(dict(poly=ring, z0=P.TABLE_Z, z1=P.TABLE_Z + 0.036, side=low, top=high, textured=False))
            domes.append(render.sphere(foot + [0, 0, 0.038], 0.9 * r, tuple(high), gloss=10))
            domes.append(render.sphere(foot + [0, 0, 0.038 + 0.85 * r], 0.35 * r, (40, 40, 190), gloss=30))
        else:
            height = 0.045 if h > 1.12 * w else 0.024                       # pegs and stacks are higher than blocks
            cnts, _ = cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            poly = cv2.approxPolyDP(max(cnts, key=cv2.contourArea), 1.8, True)[:, 0].astype(float)
            if len(poly) < 3:
                continue
            xy = cam0.on_plane(poly, P.TABLE_Z + 0.8 * height)[:, :2]
            col = np.percentile(pix, 60, axis=0)
            prisms.append(dict(poly=xy, z0=P.TABLE_Z, z1=P.TABLE_Z + height, side=0.75 * col, top=col, textured=True))
    return prisms, domes


def draw_prism(cam, cam0, img, pr, buf_t, out):
    """ray cast one upright prism into out (depth tested against buf_t)"""
    poly, z0, z1 = pr['poly'], pr['z0'], pr['z1']
    pts = np.vstack([np.c_[poly, np.full(len(poly), z)] for z in (z0, z1)])
    uv = cam.project(pts)
    x0, y0 = np.maximum(np.floor(uv.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(uv.max(0)).astype(int) + 1, [cam.w, cam.h])
    if x1 <= x0 or y1 <= y0:
        return
    d = cam.rays[y0:y1, x0:x1]
    o = cam.pos
    best = np.full(d.shape[:2], np.inf)
    shade = np.zeros(d.shape[:2])
    top = np.zeros(d.shape[:2], bool)
    edges = list(zip(poly, np.roll(poly, -1, 0)))
    for a, b in edges:                                   # walls
        e = b - a
        nrm = np.array([e[1], -e[0]]) / (np.linalg.norm(e) + 1e-9)
        den = d[..., 0] * nrm[0] + d[..., 1] * nrm[1]
        t = ((a - o[:2]) @ nrm) / np.where(np.abs(den) < 1e-9, 1e-9, den)
        X = o + d * t[..., None]
        s = ((X[..., 0] - a[0]) * e[0] + (X[..., 1] - a[1]) * e[1]) / (e @ e + 1e-12)
        hit = (t > 0) & (t < best) & (s >= 0) & (s <= 1) & (X[..., 2] >= z0) & (X[..., 2] <= z1)
        best[hit] = t[hit]
        shade[hit] = 0.62 + 0.38 * abs(nrm @ render.LIGHT[:2]) + 0.15 * abs(nrm[0])
    t = (z1 - o[2]) / np.minimum(d[..., 2], -1e-6)
    X = o + d * t[..., None]
    inside = np.zeros(t.shape, bool)
    for a, b in edges:                                   # even-odd rule
        if a[1] == b[1]:
            continue
        cross = ((a[1] > X[..., 1]) != (b[1] > X[..., 1])) & \
                (X[..., 0] < (b[0] - a[0]) * (X[..., 1] - a[1]) / (b[1] - a[1]) + a[0])
        inside ^= cross
    hit = inside & (t > 0) & (t < best)
    best[hit] = t[hit]
    top[hit] = True
    vis = best < buf_t[y0:y1, x0:x1]
    sub = out[y0:y1, x0:x1]
    side = vis & ~top
    sub[side] = np.clip(np.asarray(pr['side']) * shade[side][:, None], 0, 255)
    cap = vis & top
    if cap.any():
        col = np.tile(np.asarray(pr['top'], float), (cap.sum(), 1))
        if pr['textured']:                               # the top face is what the recorded camera saw
            X = o + d[cap] * best[cap][:, None]
            uv0 = np.round(cam0.project(X)).astype(int)
            ok = (uv0[:, 0] >= 0) & (uv0[:, 0] < cam0.w) & (uv0[:, 1] >= 0) & (uv0[:, 1] < cam0.h)
            col[ok] = img[uv0[ok, 1], uv0[ok, 0]]
        sub[cap] = col
    buf_t[y0:y1, x0:x1][vis] = best[vis]


def novel_background(cam0, cam, img, hole, cloth):
    """static part seen from the new viewpoint: room, floor, table, tablecloth and toys"""
    clean = img
    d = cam.rays
    out = np.zeros((cam.h, cam.w, 3), np.float32)
    out[:] = (96, 92, 90)
    out += (np.clip(d[..., 2] + 0.45, 0, 0.6) * 90)[..., None]        # wall gradient
    floor = d[..., 2] < -0.05
    t = -cam.pos[2] / np.minimum(d[..., 2], -0.05)
    F = cam.pos + d * t[..., None]
    check = ((np.floor(F[..., 0] / 0.4) + np.floor(F[..., 1] / 0.4)) % 2)[..., None]
    near = floor & (t < 6)
    out[near] = (np.array([48, 46, 46]) + 10 * check[near])
    # table top
    down = np.minimum(d[..., 2], -1e-4)
    tt = (P.TABLE_Z - cam.pos[2]) / down
    X = cam.pos + d * tt[..., None]
    uv = background.cloth_uv(cam, X)
    (u0, u1), (v0, v1) = P.CLOTH_U, P.CLOTH_V
    top = (d[..., 2] < 0) & (uv[..., 0] > u0) & (uv[..., 0] < u1) & (uv[..., 1] > v0) & (uv[..., 1] < v1)
    # legs and apron of the table
    yaw = P.CLOTH_GRID[2]
    Ry = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
    um, vm, hu, hv = (u0 + u1) / 2, (v0 + v1) / 2, (u1 - u0) / 2, (v1 - v0) / 2
    parts = [render.box(Ry @ [um, vm, P.TABLE_Z - 0.022], Ry, (hu, hv, 0.02), (60, 76, 104))]
    for su in (-1, 1):
        for sv in (-1, 1):
            c = Ry @ [um + su * (hu - 0.04), vm + sv * (hv - 0.04), (P.TABLE_Z - 0.04) / 2]
            parts.append(render.box(c, Ry, (0.022, 0.022, (P.TABLE_Z - 0.04) / 2), (52, 66, 92)))
    buf = render.cast(cam, parts)
    render.shade(cam, parts, buf, out)
    out[top] = cloth.colour(uv[top])
    depth = buf.t.copy()
    depth[top] = np.minimum(depth[top], tt[top])
    # where the recorded camera saw the cloth itself, use the real pixels
    seen = background.cloth_region(cam0) & ~hole
    seen = cv2.erode(seen.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    hsv = cv2.cvtColor(clean, cv2.COLOR_BGR2HSV)
    toyish = cv2.dilate(((hsv[..., 1] > 105) | (hsv[..., 2] < 60)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    uv0 = np.round(cam0.project(X[top])).astype(int)
    ok = (uv0[:, 0] >= 0) & (uv0[:, 0] < cam0.w) & (uv0[:, 1] >= 0) & (uv0[:, 1] < cam0.h)
    ok[ok] = (seen & ~toyish)[uv0[ok, 1], uv0[ok, 0]]
    col = out[top]
    col[ok] = clean[uv0[ok, 1], uv0[ok, 0]]
    out[top] = col
    # the toys as solids
    prisms, domes = toy_solids(cam0, clean, hole)
    for pr in prisms:
        draw_prism(cam, cam0, clean, pr, depth, out)
    buf = render.Buffers(cam)
    buf.t[:] = depth
    render.cast(cam, domes, buf)
    render.shade(cam, domes, buf, out)
    depth = buf.t
    return np.clip(out, 0, 255).astype(np.uint8), top, depth


def torso(cam0):
    """the parts of the robot that are not in the recording: column, shoulders, head with the camera"""
    I = np.eye(3)
    white, dark = (205, 205, 200), (60, 58, 58)
    parts = [render.box((-0.03, -0.02, 1.22), I, (0.075, 0.13, 0.16), white),
             render.box((-0.05, -0.02, 0.60), I, (0.05, 0.07, 0.47), dark),
             render.box((-0.05, -0.02, 0.09), I, (0.22, 0.20, 0.09), white),
             render.capsule((0.06, 0.10, 1.31), (0.08, 0.14, 1.31), 0.055, dark),
             render.capsule((0.06, -0.14, 1.31), (0.13, -0.18, 1.31), 0.055, dark)]
    # the head sits just behind the recorded camera, which looks along cam0.R[2]
    fwd, right, down = cam0.R[2], cam0.R[0], cam0.R[1]
    c = cam0.pos - 0.06 * fwd
    parts.append(render.box(c, np.stack([right, down, fwd], 1), (0.085, 0.045, 0.045), white))
    parts.append(render.capsule(c - 0.02 * down, (0.0, -0.01, 1.40), 0.03, dark))
    parts.append(render.sphere(cam0.pos - 0.012 * fwd, 0.017, (30, 26, 26)))
    return parts


def render_videos(out_dir, cam0, img, rec, ball_mask, pose, sim, arm_pts, colours):
    base, hole, cloth = background.make(cam0, img, rec, ball_mask, pose)
    on_table = background.cloth_region(cam0).astype(np.float32)
    n = len(rec['t'])
    w = writer(f'{out_dir}/camera.mp4')
    for k in range(n):
        w.send(np.ascontiguousarray(compose(cam0, base, on_table, sim, rec, k, arm_pts, colours)))
    w.close()
    cam = camera.look_at(NOVEL_POS, NOVEL_TARGET, NOVEL_F)
    nbase, ntop, ndepth = novel_background(cam0, cam, base, hole, cloth)
    body = torso(cam0)
    w = writer(f'{out_dir}/novel.mp4')
    for k in range(n):
        w.send(np.ascontiguousarray(compose(cam, nbase, ntop.astype(np.float32), sim, rec, k, arm_pts, colours,
                                            extra=body, depth=ndepth)))
    w.close()
