"""camera.mp4 (recorded viewpoint) and novel.mp4 (another viewpoint) rendering by ray casting."""
import os
import numpy as np
import cv2
import raycast
import robot as RB
import render
from scene import P, mw_axes, R_WC, CAM_POS

LIGHT = np.array([0.3, 0.4, 0.85]); LIGHT /= np.linalg.norm(LIGHT)
CREAM = np.array([0.80, 0.84, 0.88])      # BGR-ish (0..1) of the microwave body
INTERIOR = np.array([0.62, 0.70, 0.86])   # lit cavity (pinkish)


def shade(nrm, col, amb=0.55):
    lam = np.clip(np.abs(nrm @ LIGHT), 0, 1)
    return col * (amb + (1 - amb) * lam)[..., None]


def writer(path, W=640, H=480, fps=10):
    import imageio_ffmpeg
    w = imageio_ffmpeg.write_frames(path, (W, H), fps=fps, codec='libx264', pix_fmt_in='rgb24',
                                    pix_fmt_out='yuv420p', quality=7, macro_block_size=8)
    w.send(None)
    return w


def door_texture(first, cam, loc_info, q):
    """colour of the door front face (door-local grid) sampled from the first frame"""
    loc, res, x0, z0 = loc_info
    X, Y, psi = q
    M = mw_axes(psi); o = np.array([X, Y, P['hinge_z']])
    xs = x0 + (np.arange(loc.shape[1]) + 0.5) * res; zs = z0 + (np.arange(loc.shape[0]) + 0.5) * res
    XX, ZZ = np.meshgrid(xs, zs)
    pts = o + P['hinge_b'] * M[:, 1] + XX[..., None] * M[:, 0] + ZZ[..., None] * M[:, 2]
    uv, _ = cam.project(pts)
    tex = cv2.remap(first, uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    return tex.astype(np.float32) / 255.0


def plane_hit(cam, origin, ex, ey, bbox=None):
    H, W = cam.H, cam.W
    if bbox is None: bbox = (0, 0, W, H)
    bx0, by0, bx1, by1 = bbox
    d = cam.dir[by0:by1, bx0:bx1]
    n = np.cross(ex, ey)
    den = d @ n
    with np.errstate(divide='ignore', invalid='ignore'):
        t = ((origin - cam.pos) @ n) / den
    Pp = cam.pos + d * t[..., None] - origin
    return t, Pp @ ex, Pp @ ey


def microwave_boxes(q):
    """static microwave body parts (world boxes) built around the door frame"""
    X, Y, psi = q
    M = mw_axes(psi); o = np.array([X, Y, P['hinge_z']])
    W, H, a, b = P['door_W'], P['door_H'], P['hinge_a'], P['hinge_b']
    depth = 0.34; panel = 0.105; top = 0.035; side = 0.012; bottom = P['hinge_z']
    x0 = a - side; x1 = a + W + panel; y0 = b; y1 = b + depth; z0 = -bottom; z1 = H + top
    boxes = []
    def box(xa, xb, ya, yb, za, zb, col, name):
        c = o + M @ np.array([(xa + xb) / 2, (ya + yb) / 2, (za + zb) / 2])
        T = np.eye(4); T[:3, :3] = M; T[:3, 3] = c
        boxes.append((T, np.array([(xb - xa) / 2, (yb - ya) / 2, (zb - za) / 2]), col, name))
    box(x0, x1, y0, y1, H, z1, CREAM, 'top')
    box(x0, x1, y0, y1, z0, 0.0, CREAM, 'bottom')
    box(x0, a, y0, y1, 0.0, H, CREAM, 'left')
    box(a + W, x1, y0 - 0.004, y1, 0.0, H, CREAM * 0.97, 'panel')
    box(a, a + W, y1 - 0.01, y1, 0.0, H, CREAM, 'back')
    # interior walls (slightly inset), pinkish lit cavity
    box(a + 0.01, a + W - 0.01, y1 - 0.012, y1 - 0.01, 0.01, H - 0.01, INTERIOR * 0.9, 'cav_back')
    box(a + 0.01, a + W - 0.01, y0 + 0.02, y1 - 0.01, 0.0, 0.012, INTERIOR * 0.8, 'cav_floor')
    box(a + 0.01, a + W - 0.01, y0 + 0.02, y1 - 0.01, H - 0.012, H, INTERIOR, 'cav_ceil')
    box(a, a + 0.012, y0 + 0.02, y1 - 0.01, 0.0, H, INTERIOR * 0.85, 'cav_left')
    box(a + W - 0.012, a + W, y0 + 0.02, y1 - 0.01, 0.0, H, INTERIOR * 0.85, 'cav_right')
    # button
    import physics
    ph = physics.PH
    box(ph['btn_x'] - ph['btn_hx'], ph['btn_x'] + ph['btn_hx'], ph['btn_front'] - 0.004, ph['btn_front'] + 0.004,
        ph['btn_z'] - ph['btn_hz'], ph['btn_z'] + ph['btn_hz'], CREAM * 0.9, 'button')
    return boxes


def arm_parts(T, g, side):
    """hand parts + a simple forearm / elbow / upper arm (visual only)"""
    out = []
    for kind, Tl, dims, col, name in RB.hand_parts(g):
        out.append((kind, T @ Tl, dims, col, name))
    # upper arm: from elbow towards a fixed shoulder point (world)
    el = (T @ RB._T(None, (0.0, RB.GEO['el_a'], 0.0)))[:3, 3]
    sh = np.array([-0.10, 0.20 if side == 'left' else -0.20, 0.38])
    d = sh - el; L = np.linalg.norm(d); z = d / L
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x) + 1e-9; y = np.cross(z, x)
    Tu = np.eye(4); Tu[:3, :3] = np.stack([x, y, z], 1); Tu[:3, 3] = el + z * L / 2
    out.append(('cyl', Tu, (0.05, L / 2), RB.BROWN, 'upper'))
    return out


def body_parts():
    """robot torso / head / shoulders (visual only, static)"""
    out = []
    def bx(c, h, col, name):
        T = np.eye(4); T[:3, 3] = c; out.append(('box', T, np.array(h), col, name))
    bx((-0.16, 0.0, 0.25), (0.08, 0.15, 0.17), RB.WHITE, 'torso')
    bx((-0.07, 0.0, 0.61), (0.07, 0.075, 0.07), RB.WHITE, 'head')
    bx((-0.10, 0.0, 0.50), (0.03, 0.03, 0.05), RB.SILVER, 'neck')
    for s in (1, -1):
        bx((-0.10, 0.20 * s, 0.38), (0.06, 0.05, 0.06), RB.BROWN, 'shoulder')
    return out


def build_scene(HF, grip, f, q=None, with_mw=False, with_table=False):
    sc = raycast.Scene(); cols = []
    pid = 0
    if with_mw:
        for kind, Tw, dims, col, name in body_parts():
            sc.add_poly(raycast.box_planes(Tw, dims), pid, col); cols.append(np.array(col)[::-1]); pid += 1
    for side in ('left', 'right'):
        for kind, Tw, dims, col, name in arm_parts(HF[side][f], grip[side][f], side):
            pl = raycast.box_planes(Tw, dims) if kind == 'box' else raycast.prism_planes(Tw, dims[0], dims[1], 16)
            sc.add_poly(pl, pid, col); cols.append(np.array(col)[::-1]); pid += 1
    if with_mw:
        for T, h, col, name in microwave_boxes(q):
            sc.add_poly(raycast.box_planes(T, h), pid, col); cols.append(np.array(col)); pid += 1
    return sc, cols


def render_frame(cam, sc, cols, door, bg=None, table=True, tex=None, loc_info=None, q=None, th=0.0):
    H, W = cam.H, cam.W
    if bg is not None:
        img = bg.copy()
        zbuf = np.full((H, W), np.inf)
    else:
        img = np.zeros((H, W, 3), np.float32); img[:] = (0.93, 0.93, 0.93)
        zbuf = np.full((H, W), np.inf)
        if table:
            t, lx, ly = plane_hit(cam, np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
            ok = t > 0
            chk = ((np.floor(lx * 5) + np.floor(ly * 5)) % 2 == 0)
            tc = np.where(chk, 0.86, 0.80)
            img[ok] = tc[ok][:, None] * np.array([[1.0, 1.0, 1.0]])
            zbuf[ok] = t[ok]
    dep, ids, nrm = raycast.cast(cam, sc, want_normal=True)
    hit = ids >= 0
    if hit.any():
        colmap = np.array(cols, np.float32)
        c = colmap[ids[hit]]
        img[hit & (dep < zbuf)] = shade(nrm[hit & (dep < zbuf)], colmap[ids[hit & (dep < zbuf)]])
        zbuf = np.where(hit, np.minimum(zbuf, dep), zbuf)
    if door is not None:
        loc, res, x0, z0 = loc_info
        o, ex, ez, ny = render.door_pose(q, th)
        # outer face layer (textured), edge layers
        dd = render.door_depth(cam, loc_info, q, th)
        vis = np.isfinite(dd) & (dd < zbuf)
        t, lx, lz = plane_hit(cam, o + (P['hinge_b'] + render.DOOR_T) * ny, ex, ez)
        ix = np.clip(((lx - x0) / res).astype(int), 0, loc.shape[1] - 1); iz = np.clip(((lz - z0) / res).astype(int), 0, loc.shape[0] - 1)
        outer = vis & np.isfinite(t) & (np.abs(t - dd) < 0.004)
        img[outer] = tex[iz[outer], ix[outer]]
        edge = vis & ~outer
        # door edge: cream, shaded by the door's side normal
        img[edge] = CREAM * 0.8
    return np.clip(img, 0, 1)


def render_videos(out, rb, first, mask, cam, q, loc_info, theta, HF, grip, S):
    n = len(theta)
    tex = door_texture(first, cam, loc_info, q)
    # background plate for the recorded view: first frame without robot and with the cavity behind the door
    bgf = first.astype(np.float32) / 255.0
    sc0, cols0 = build_scene(HF, grip, 0)
    _, ids0, _ = raycast.cast(cam, sc0)
    rob = (ids0 >= 0).astype(np.uint8)
    hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
    darkish = ((hsv[..., 2] < 110) | (hsv[..., 1] > 60)).astype(np.uint8)
    darkish[:280] = 0
    near = cv2.dilate(rob, np.ones((61, 61), np.uint8))
    rmask = cv2.dilate(((rob > 0) | ((darkish > 0) & (near > 0))).astype(np.uint8), np.ones((9, 9), np.uint8))
    plate = cv2.inpaint(first, rmask * 255, 9, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
    # cavity: render microwave interior (ray cast) where the closed door was
    scm = raycast.Scene(); colm = []
    for i, (T, h, col, name) in enumerate(microwave_boxes(q)):
        if name.startswith('cav'):
            scm.add_poly(raycast.box_planes(T, h), i, col); colm.append(col)
    dep, ids, nrm = raycast.cast(cam, scm, want_normal=True)
    cav = plate.copy()
    hit = ids >= 0
    if hit.any():
        cm = {i: c for i, c in zip([i for i, (T, h, col, name) in enumerate(microwave_boxes(q)) if name.startswith('cav')], colm)}
        cc = np.array([cm[i] for i in ids[hit]], np.float32)
        cav[hit] = shade(nrm[hit], cc, 0.75)
    dm = mask > 0
    plate_open = plate.copy(); plate_open[dm] = cav[dm]
    w1 = writer(os.path.join(out, 'camera.mp4'))
    for f in range(n):
        sc, cols = build_scene(HF, grip, f)
        bg = plate if theta[f] < 0.01 else plate_open
        img = render_frame(cam, sc, cols, True, bg=bg, tex=tex, loc_info=loc_info, q=q, th=theta[f])
        w1.send(np.ascontiguousarray((img[..., ::-1] * 255).astype(np.uint8)))
    w1.close()
    # novel viewpoint: from the left side, higher up
    X, Y, psi = q
    target = np.array([0.45 * X, 0.5 * Y - 0.04, 0.18])
    eye = np.array([-0.3, 1.0, 0.95])
    z = target - eye; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x); y = np.cross(z, x)
    camN = raycast.Camera(520.0, 320.0, 240.0, 0.0, np.stack([x, y, z], 1), eye)
    w2 = writer(os.path.join(out, 'novel.mp4'))
    for f in range(n):
        sc, cols = build_scene(HF, grip, f, q=q, with_mw=True)
        img = render_frame(camN, sc, cols, True, bg=None, tex=tex, loc_info=loc_info, q=q, th=theta[f])
        w2.send(np.ascontiguousarray((img[..., ::-1] * 255).astype(np.uint8)))
    w2.close()
