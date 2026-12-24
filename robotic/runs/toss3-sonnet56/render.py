"""camera.mp4 (recorded viewpoint) and novel.mp4 (another viewpoint), by ray casting the
convex parts over a background plate / textured planes made from the first frame."""
import os
import numpy as np, cv2, imageio_ffmpeg
from model import Camera, arm_parts, body_poses, cube_part, cast, depth_of, RED, BLACK
from physics import rows_at

LIGHT = np.array([-0.55, 0.15, 0.82]); LIGHT /= np.linalg.norm(LIGHT)

def table_edge(img):
    """Row of the far table edge in each column: the table is warm, the wall is bluish."""
    warm = cv2.blur(img[..., 2].astype(np.float32) - img[..., 0], (9, 3)) > 2
    xs, ys = [], []
    for x in range(100, 620, 4):
        col = warm[250:350, x]
        for y in range(90):
            if col[y:y + 10].all():
                xs.append(x); ys.append(250 + y); break
    if len(xs) < 20:
        return np.full(640, 300.0)
    xs, ys = np.array(xs), np.array(ys, float)
    w = np.ones_like(ys)
    for _ in range(6):
        c = np.polyfit(xs, ys, 1, w=w)
        w = 1 / np.maximum(1, np.abs(np.polyval(c, xs) - ys))
    return np.polyval(c, np.arange(640))

def background(img, remove):
    """The first frame with the movable things replaced by smooth fits of wall and table."""
    edge = table_edge(img)
    v, u = np.mgrid[0:480, 0:640]
    table = v >= edge[None, :]
    A = np.stack([(u / 640.0 - .5) ** i * (v / 480.0 - .5) ** j for i in range(4) for j in range(4 - i)], -1)
    out = img.astype(np.float32).copy()
    for region in (table, ~table):
        known = region & ~remove
        idx = np.flatnonzero(known)[::23]
        a = A.reshape(-1, A.shape[-1])[idx]; b = out.reshape(-1, 3)[idx]
        w = np.ones(len(a))
        for _ in range(4):
            c = np.linalg.lstsq(a * w[:, None], b * w[:, None], rcond=None)[0]
            w = 1 / np.maximum(1, np.abs(a @ c - b).mean(1) / 3)
        fill = region & remove
        out[fill] = np.clip(A[fill] @ c, 0, 255)
    soft = cv2.GaussianBlur(remove.astype(np.float32), (9, 9), 0)[..., None]
    blurred = cv2.GaussianBlur(out, (5, 5), 0)
    return (out * (1 - soft) + blurred * soft).astype(np.uint8), edge

def shadows(cam, items):
    m = np.zeros((cam.h, cam.w), np.float32)
    for part, T in items:
        V = part.v @ T[:3, :3].T + T[:3, 3]
        V = V - LIGHT * (np.maximum(V[:, 2:], 0) / LIGHT[2])
        if np.any((V - cam.C) @ cam.R[2] < 0.05):
            continue
        uv = np.clip(cam.project(V), -2000, 3000)
        cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1.0)
    return cv2.GaussianBlur(m, (15, 15), 0)

def draw(cam, bg, items):
    """bg is RGB; returns the composed frame."""
    out = bg.astype(np.float32) * (1 - 0.22 * shadows(cam, items))[..., None]
    z = np.full((cam.h, cam.w), np.inf)
    for part, T in items:
        r = cast(cam, part, T)
        if not r:
            continue
        sl, hit, tn, n = r
        front = hit & (tn < z[sl])
        z[sl] = np.where(front, tn, z[sl])
        shade = 0.62 + 0.45 * np.clip(n @ LIGHT, 0, 1)
        out[sl][front] = np.clip(part.color * shade[front][:, None], 0, 255)
    return out.astype(np.uint8)

def plane_hits(cam, axis, value):
    d = cam.rays[..., axis]
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    s = (value - cam.C[axis]) / d
    return s, cam.C + cam.rays * s[..., None]

def novel_background(rec, plate, edge, cam):
    """Table plane z=0 and wall plane x=const, textured from the background plate."""
    # far table edge in the world: back-project the middle of the image edge onto z=0
    ray = rec.rays[int(edge[320]), 320]
    wall_x = float(np.clip(rec.C[0] - rec.C[2] / ray[2] * ray[0], 0.15, 1.5)) if ray[2] < -1e-6 else 0.6
    table_col = np.median(plate[400:470, 100:540].reshape(-1, 3), 0)
    wall_col = np.median(plate[60:200, 200:600].reshape(-1, 3), 0)

    def sample(X, fallback, rows):
        p = (X - rec.C) @ rec.R.T
        zc = np.maximum(p[..., 2], 1e-3)
        uv = (rec.f * p[..., :2] / zc[..., None] + [320, 240]).astype(np.float32)
        col = cv2.remap(plate, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        # fade to a flat colour outside what the recorded camera saw
        outside = np.maximum.reduce([-uv[..., 0], uv[..., 0] - 639, rows[0] - uv[..., 1], uv[..., 1] - rows[1],
                                     np.where(p[..., 2] < 0.05, 100.0, 0.0)])
        a = np.clip(outside / 30, 0, 1)[..., None]
        return col * (1 - a) + fallback * a

    out = np.empty((cam.h, cam.w, 3), np.float32); out[:] = wall_col * 0.9
    sw, Xw = plane_hits(cam, 0, wall_x)
    wall = (sw > 0) & (Xw[..., 2] >= 0)
    out[wall] = sample(Xw, wall_col, (0, edge.min() - 4))[wall]
    st, Xt = plane_hits(cam, 2, 0.0)
    table = (st > 0) & (Xt[..., 0] <= wall_x) & (Xt[..., 0] > -0.75) & (np.abs(Xt[..., 1] + 0.3) < 0.75)
    out[table] = sample(Xt, table_col, (edge.max() + 4, 479))[table]
    return out.astype(np.uint8)

def writer(path, w, h):
    g = imageio_ffmpeg.write_frames(path, (w, h), fps=30, macro_block_size=2, quality=7,
                                    output_params=['-threads', '1'])
    g.send(None)
    return g

def render_videos(outp, img, mask, robot, poses, size, black_size, ph):
    rec = Camera.recorded(); parts = arm_parts()
    red = cube_part('red', size, RED); black = cube_part('black', black_size, BLACK)

    def scene(k):
        B = body_poses(*rows_at(robot, k, ph))
        items = [(p, B[p.body]) for p in parts]
        items.append((red, poses[k][0]))
        if len(poses[k]) > 1:
            items.append((black, poses[k][1]))
        return items

    def grow(m, n):
        return cv2.dilate(m.astype(np.uint8), np.ones((n, n), np.uint8)) > 0

    first = scene(0)
    z0 = depth_of(rec, first[:len(parts)])
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    colored = (hsv[..., 1] > 140) & (hsv[..., 2] > 35)
    remove = grow(np.isfinite(z0), 21) | grow(colored & (np.arange(640) < 250) & (np.arange(480)[:, None] < 320), 9)
    # the thin cable of the arm: dark or coloured pixels next to the arm
    remove |= grow(np.isfinite(z0), 61) & grow((hsv[..., 2] < 95) | ((hsv[..., 1] > 90)), 7)
    plate, edge = background(img, remove)
    # the cubes and their reflections on the table: filled from their surroundings
    cubes = grow(mask, 9)
    if len(poses[0]) > 1:
        cubes |= grow(np.isfinite(depth_of(rec, [first[-1]])), 9)
    down = cubes.copy()
    for s in range(3, 34, 3):
        down[s:] |= cubes[:-s]
    plate = cv2.inpaint(plate, down.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    plate = cv2.cvtColor(plate, cv2.COLOR_BGR2RGB)

    novel = Camera.look_at((-0.55, -0.82, 0.46), (-0.04, -0.34, 0.03), 650.0)
    nbg = novel_background(rec, plate, edge, novel)
    a = writer(os.path.join(outp, 'camera.mp4'), 640, 480)
    b = writer(os.path.join(outp, 'novel.mp4'), 640, 480)
    for k in range(len(poses)):
        items = scene(k)
        a.send(np.ascontiguousarray(draw(rec, plate, items)))
        b.send(np.ascontiguousarray(draw(novel, nbg, items)))
    a.close(); b.close()
