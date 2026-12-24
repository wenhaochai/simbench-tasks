"""Videos: the recorded camera's view and a second viewpoint of the same simulated run."""
import cv2
import imageio_ffmpeg
import numpy as np
from scipy.spatial.transform import Rotation as R

from view import H, W, Camera, Scene, cast

TEX_X, TEX_Y, TEX_RES = (0.30, 1.02), (-0.52, 0.60), 0.0015   # table area kept as a top-down texture (m, m/pixel)
TOYS = [  # pixel of the base in the first frame, shape, size (m), colour RGB
    ((142, 92), 'cup', 0.030, (232, 170, 70)), ((496, 82), 'cup', 0.031, (225, 140, 50)),
    ((213, 82), 'box', (0.022, 0.034, 0.012), (190, 45, 50)), ((294, 92), 'disc', 0.019, (205, 160, 80)),
    ((353, 80), 'stack', 0.021, (90, 160, 80)), ((411, 80), 'box', (0.020, 0.028, 0.006), (45, 110, 190)),
    ((72, 420), 'box', (0.030, 0.036, 0.007), (235, 190, 30)), ((136, 468), 'box', (0.026, 0.036, 0.007), (200, 45, 45)),
    ((190, 468), 'disc', 0.027, (80, 50, 35)), ((238, 464), 'disc', 0.022, (140, 190, 60)),
    ((478, 450), 'box', (0.030, 0.034, 0.007), (50, 140, 60)), ((537, 405), 'can', 0.022, (185, 30, 45)),
]


def scene_from_model(model, frame, what):
    """Ray-caster primitives from the MuJoCo geoms. `what`: 'occluders' (no ball, table or strings) or 'all'."""
    sc = Scene()
    for g in range(model.ngeom):
        name = model.geom(g).name
        if name == 'table' or name == 'strings' or (name == 'ball' and what == 'occluders'):
            continue
        kind = int(model.geom_type[g])
        pos = frame['geom_xpos'][g]
        Rm = frame['geom_xmat'][g].reshape(3, 3)
        size = model.geom_size[g]
        col = model.geom_rgba[g][:3] * 255
        if kind == 2:                                        # sphere
            sc.sphere(pos, size[0], col, name)
        elif kind == 3:                                      # capsule
            sc.capsule(pos - Rm[:, 2] * size[1], pos + Rm[:, 2] * size[1], size[0], col, name)
        elif kind == 6:                                      # box
            sc.box(pos, Rm, size[:3], col, name)
    for side in ('r', 'l'):                                  # the green lamp on each thumb
        g = model.geom(f'{side}t1').id
        Rm = frame['geom_xmat'][g].reshape(3, 3)
        sc.sphere(frame['geom_xpos'][g] + Rm[:, 0] * 0.007, 0.0045, (60, 245, 90), 'lamp')
    return sc


def table_texture(img, cam, zt, masks_out):
    """Top-down picture of the table from the first frame; removed objects are filled with the cloth's plaid."""
    xs = np.arange(TEX_X[1], TEX_X[0], -TEX_RES)
    ys = np.arange(TEX_Y[1], TEX_Y[0], -TEX_RES)
    gx, gy = np.meshgrid(xs, ys, indexing='ij')
    pts = np.stack([gx, gy, np.full_like(gx, zt)], -1)
    uv = cam.project(pts)[0].astype(np.float32)
    tex = cv2.remap(img, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR).astype(float)
    inside = (uv[..., 0] >= 0) & (uv[..., 0] < W - 1) & (uv[..., 1] >= 0) & (uv[..., 1] < H - 1)
    removed = cv2.remap(masks_out.astype(np.uint8), uv[..., 0], uv[..., 1], cv2.INTER_NEAREST) > 0
    hsv = cv2.cvtColor(np.clip(tex, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    cloth = inside & ~removed & ((hsv[..., 1] < 120) & (hsv[..., 2] > 60))
    # plaid = stripes along x plus stripes along y (robust, a few rounds of alternating medians)
    model = np.zeros_like(tex)
    base = np.median(tex[cloth], axis=0)
    a = np.zeros((len(xs), 3))
    b = np.zeros((len(ys), 3))
    masked = np.where(cloth[..., None], tex, np.nan)
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for _ in range(2):
                a = np.nan_to_num(np.nanmedian(masked - base - b[None, :, :], axis=1))
                b = np.nan_to_num(np.nanmedian(masked - base - a[:, None, :], axis=0))
    model = base + a[:, None, :] + b[None, :, :]
    # keep the lighting: low-frequency difference between picture and model
    w = cv2.GaussianBlur(cloth.astype(float), (0, 0), 30)
    diff = cv2.GaussianBlur(np.where(cloth[..., None], tex - model, 0.0), (0, 0), 30)
    model = np.clip(model + diff / np.maximum(w, 1e-3)[..., None] * (w > 0.02)[..., None], 0, 255)
    return tex, model, inside, removed


def rays_on_plane(cam, zt):
    d = cam.rays
    t = (zt - cam.C[2]) / np.where(d[..., 2] < -1e-6, d[..., 2], -1e-6)
    t = np.where(d[..., 2] < -1e-6, t, np.inf)
    P = cam.C + d * np.where(np.isfinite(t), t, 0)[..., None]
    return P, t


def camera_background(img, cam, zt, removed_img, tex_model):
    """The first frame with the racket, ball and hands taken out."""
    P, t = rays_on_plane(cam, zt)
    col = ((TEX_Y[1] - P[..., 1]) / TEX_RES).astype(np.float32)
    row = ((TEX_X[1] - P[..., 0]) / TEX_RES).astype(np.float32)
    fill = cv2.remap(tex_model.astype(np.float32), col, row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.GaussianBlur(removed_img.astype(np.float32), (0, 0), 2.0)
    m = np.maximum(m, removed_img.astype(np.float32))[..., None]
    out = img.astype(np.float32) * (1 - m) + fill * m
    # off the table: dark floor, as in the picture
    off = removed_img & ((P[..., 1] > 0.42) | (P[..., 1] < -0.33))
    out[off] = (22, 24, 38)
    return out


def toy_scene(cam, zt):
    sc = Scene()
    for (u, v), shape, size, col in TOYS:
        d = cam.rays[min(v, H - 1), min(u, W - 1)]
        p = cam.C + d * ((zt + 0.012 - cam.C[2]) / d[2])
        p[2] = zt
        up = np.array([0, 0, 1.0])
        if shape == 'cup':
            sc.capsule(p + up * 0.016, p + up * 0.030, size * 0.95, col)
            sc.sphere(p + up * 0.055, size * 0.8, (245, 235, 220))
            sc.sphere(p + up * 0.082, size * 0.35, (200, 35, 40))
        elif shape == 'box':
            sc.box(p + up * size[2], np.eye(3), np.array(size), col)
        elif shape == 'disc':
            for k in range(14):
                a = 2 * np.pi * k / 14
                sc.capsule(p + up * 0.008, p + up * 0.008 + 0.7 * size * np.array([np.cos(a), np.sin(a), 0]), 0.008, col)
        elif shape == 'stack':
            for k, c in enumerate([(60, 110, 190), (225, 190, 50), col]):
                sc.capsule(p + up * (0.012 + 0.014 * k), p + up * (0.014 + 0.014 * k), size, c)
        else:
            sc.capsule(p + up * size, p + up * (size + 0.022), size, col)
    return sc


def draw_strings(rgb, depth, cam, frame, rc=0.106, zc=-0.009):
    """The string bed as a thin square mesh."""
    Rm, c = frame['racket_R'], frame['racket']
    n = Rm[:, 2]
    o = c + n * zc
    d = cam.rays
    den = d @ n
    t = ((o - cam.C) @ n) / np.where(np.abs(den) < 1e-6, 1e-6, den)
    local = (cam.C + d * t[..., None] - o) @ Rm
    r = np.hypot(local[..., 0], local[..., 1])
    m = (t > 0) & (r < rc) & (t < depth)
    cell = 0.0065
    fx = np.abs((local[..., 0] / cell) % 1 - 0.5)
    fy = np.abs((local[..., 1] / cell) % 1 - 0.5)
    line = (fx > 0.33) | (fy > 0.33)
    alpha = np.where(line, 0.78, 0.10)
    a = (alpha * m)[..., None]
    rgb[:] = rgb * (1 - a) + np.array([236, 240, 244]) * a


def shadows(rgb, cam, zt, frame, ball_r):
    """Soft contact shadows, straight below the ball and the racket."""
    sh = np.zeros((H, W), np.float32)
    c = frame['ball']
    uv = cam.project(np.array([c[0], c[1], zt]))[0]
    Rm, o = frame['racket_R'], frame['racket']
    th = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    ring = np.c_[0.11 * np.cos(th), 0.11 * np.sin(th), np.zeros(80)] @ Rm.T + o
    handle = np.array([[-0.11, 0, 0], [-0.19, 0, 0], [-0.27, 0, 0]]) @ Rm.T + o
    for pts, thick, closed in ((ring, 9, True), (handle, 12, False)):
        flat = pts.copy()
        flat[:, 2] = zt
        p = np.round(cam.project(flat)[0]).astype(np.int32)
        cv2.polylines(sh, [p], closed, float(np.clip(0.45 - (o[2] - zt - 0.02) * 2.0, 0.15, 0.45)), thick)
    under_racket = np.hypot(*((c - o) @ Rm)[:2]) < 0.11 and c[2] > o[2]
    if not under_racket:
        cv2.circle(sh, (int(uv[0]) + 3, int(uv[1]) + 4), int(ball_r * cam.f / max(0.2, np.linalg.norm(c - cam.C)) * 0.9),
                   float(np.clip(0.55 - (c[2] - zt - ball_r) * 3.0, 0.12, 0.55)), -1)
    sh = cv2.GaussianBlur(sh, (0, 0), 6)
    rgb *= (1 - sh)[..., None]


def look_at(pos, target, f):
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    z = (target - pos) / np.linalg.norm(target - pos)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    Rm = np.stack([x, y, z])
    return Camera(Rm, -Rm @ pos, f, 0.0)


def writer(path):
    w = imageio_ffmpeg.write_frames(path, (W, H), fps=10, codec='libx264', quality=7, macro_block_size=16,
                                    output_params=['-threads', '1'])
    w.send(None)
    return w


def render_videos(out_dir, img, ball_first, cam, model, frames, zt, ball_r):
    f0 = frames[0]
    # what to take out of the first frame: racket, ball and hands at their start poses
    depth = np.full((H, W), np.inf)
    ids = np.full((H, W), -1)
    start = scene_from_model(model, f0, 'all')
    cast(cam, start, depth=depth, ids=ids)
    obj = (ids >= 0)
    strings = np.zeros((H, W, 3), np.float32)
    draw_strings(strings, depth, cam, f0)
    obj |= strings[..., 0] > 5
    obj |= ball_first
    hands = np.isin(ids, [i for i, p in enumerate(start.prims) if p[3] and p[3][0] in 'rl' and not p[3].startswith('ring')])
    obj = cv2.dilate(obj.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    obj |= cv2.dilate(hands.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    # the contact shadows of the racket and ball in the photograph go too
    obj |= cv2.warpAffine(obj.astype(np.uint8), np.float32([[1, 0, 4], [0, 1, 12]]), (W, H)) > 0
    tex, tex_model, inside, removed = table_texture(img, cam, zt, obj)
    bg = camera_background(img, cam, zt, obj, tex_model)

    w = writer(f'{out_dir}/camera.mp4')
    for fr in frames:
        rgb = bg.astype(float)[..., ::-1].copy()
        shadows(rgb, cam, zt, fr, ball_r)
        depth = np.full((H, W), np.inf)
        cast(cam, scene_from_model(model, fr, 'all'), depth=depth, rgb=rgb)
        draw_strings(rgb, depth, cam, fr)
        w.send(np.ascontiguousarray(np.clip(rgb, 0, 255).astype(np.uint8)))
    w.close()

    # a second viewpoint: from the far side of the table, looking back at the robot
    cam2 = look_at([1.08, -0.30, 1.40], [0.62, 0.0, 0.98], 620)
    P, t = rays_on_plane(cam2, zt)
    col = ((TEX_Y[1] - P[..., 1]) / TEX_RES).astype(np.float32)
    row = ((TEX_X[1] - P[..., 0]) / TEX_RES).astype(np.float32)
    plain = tex_model.astype(np.float32)
    table = cv2.remap(plain, col, row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    on = np.isfinite(t) & (P[..., 0] > 0.36) & (P[..., 0] < 0.90) & (P[..., 1] > -0.32) & (P[..., 1] < 0.40)
    bg2 = np.where(on[..., None], table[..., ::-1], np.array([42.0, 30.0, 26.0]))
    bg2[~np.isfinite(t)] = (120, 112, 108)
    toys = toy_scene(cam, zt)
    w = writer(f'{out_dir}/novel.mp4')
    for fr in frames:
        rgb = bg2.astype(float).copy()
        shadows(rgb, cam2, zt, fr, ball_r)
        depth = np.full((H, W), np.inf)
        cast(cam2, toys, depth=depth, rgb=rgb)
        cast(cam2, scene_from_model(model, fr, 'all'), depth=depth, rgb=rgb)
        draw_strings(rgb, depth, cam2, fr)
        w.send(np.ascontiguousarray(np.clip(rgb, 0, 255).astype(np.uint8)))
    w.close()
