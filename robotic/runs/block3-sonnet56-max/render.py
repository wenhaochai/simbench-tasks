"""camera.mp4 and novel.mp4: the simulated run drawn with the ray caster. The static background (backdrop,
table, tape) is taken from first.png, with robot and block painted out, and is laid on a table plane
and a backdrop plane for the second view."""
import os
import numpy as np
import cv2
import imageio_ffmpeg
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve

import masks
import raycast as rc
import scene as S

KEY = np.array([0.12, -0.55, 0.82])
KEY = KEY / np.linalg.norm(KEY)
FILL = np.array([-0.65, -0.55, 0.3])
FILL = FILL / np.linalg.norm(FILL)
BACK_Y = 0.118                     # the cloth behind the table (where the table ends in the image)
RED_SIDE = np.array([253, 70, 45]) / 255.0
RED_TOP = np.array([254, 146, 86]) / 255.0
SHADED_TOP = np.array([142, 26, 14]) / 255.0


# ---------------------------------------------------------------- background plate
def _smooth_fit(img, known, region):
    """fill `region` with a cubic colour surface fitted to the `known` pixels"""
    h, w = img.shape[:2]
    v, u = np.mgrid[0:h, 0:w] / float(w)
    basis = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v, u ** 3, u * u * v, u * v * v, v ** 3], -1)
    A = basis[known]
    weight = np.ones(len(A))
    for _ in range(4):                                       # down-weight outliers (tape, glare)
        coef = np.linalg.lstsq(A * weight[:, None], img[known] * weight[:, None], rcond=None)[0]
        res = np.linalg.norm(A @ coef - img[known], axis=1)
        weight = 1.0 / np.maximum(res / 0.02, 1.0)
    return basis[region] @ coef


def _membrane(values, known, region):
    """smoothest (harmonic) continuation into `region` of the `values` on the known pixels touching it"""
    h, w = region.shape
    rr, cc = np.nonzero(region)
    n = len(rr)
    index = np.full((h, w), -1)
    index[rr, cc] = np.arange(n)
    diag = np.full(n, 1e-6)
    rhs = np.zeros((n, values.shape[2]))
    rows, cols = [], []
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        k = np.nonzero((rr + dr >= 0) & (rr + dr < h) & (cc + dc >= 0) & (cc + dc < w))[0]
        r2, c2 = rr[k] + dr, cc[k] + dc
        other = index[r2, c2]
        inner = other >= 0
        rows.extend(k[inner])
        cols.extend(other[inner])
        edge = ~inner & known[r2, c2]
        diag[k[inner | edge]] += 1
        rhs[k[edge]] += values[r2[edge], c2[edge]]
    A = sparse.csc_matrix((-np.ones(len(rows)), (rows, cols)), shape=(n, n)) + sparse.diags(diag)
    out = np.zeros_like(values)
    if n:
        out[rr, cc] = spsolve(A.tocsc(), rhs).reshape(n, -1)
    return out


def clean_plate(image, mask, run, init):
    """the first image without robot, block, and their reflections"""
    img = image.astype(np.float32) / 255.0
    H, W = img.shape[:2]
    cam = masks.camera()
    prims = masks.robot_prims(run, 0, 0.022)
    _, _, ids, _ = rc.trace(prims, cam, (0, 0, W, H), 2)
    model = cv2.resize((ids >= 0).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.05

    def grow(m, k):
        return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0

    blue = grow((img[..., 2] > 0.55) & (img[..., 2] - img[..., 0] > 0.25), 3)
    block = ndimage.binary_fill_holes(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE,
                                                       np.ones((5, 5), np.uint8)) > 0)
    ys, xs = np.nonzero(mask)
    if len(xs):
        x0, x1, y1 = xs.min(), xs.max() + 1, ys.max() + 1
        block[max(y1 - 6, 0):min(y1 + 24, H), max(x0 - 2, 0):min(x1 + 2, W)] = True
    block = grow(block, 7)
    bright = (img.max(-1) > 0.55) & ~block
    # the real robot: the model's silhouette, plus white or silver pixels close to it
    robot = grow(model, 11) | (grow(model, 25) & (img.min(-1) > 0.45))
    robot = cv2.morphologyEx(grow(robot, 3).astype(np.uint8), cv2.MORPH_CLOSE,
                             np.ones((31, 31), np.uint8)) > 0              # also the gap between the fingers
    robot &= ~blue

    # table / backdrop boundary in the image
    horizon = int(round(cam.project(np.array([[cam.pos[0], BACK_Y, 0.0]]))[0][0, 1]))

    # robot: seamless clone of the cloth / table from further right at the same height
    region = grow(robot, 5) & ~blue
    bad = region | block
    cols = np.nonzero(region.any(0))[0]
    shift = int(cols.max() - cols.min()) + 6 if len(cols) else 0
    source = img.copy()
    usable = ~(block | blue | bright)
    for r, c in zip(*np.nonzero(grow(region, 3))):
        for k in (1, 2, 3, -1):
            s = c + k * shift
            if 0 <= s < W and not bad[r, s] and not (r >= horizon - 2 and (blue[r, s] or bright[r, s])):
                source[r, c] = img[r, s]
                break
        else:
            usable[r, c] = False
            source[r, c] = np.median(img[r][~bad[r]], axis=0) if (~bad[r]).any() else 0.1
    correction = _membrane(img - source, usable & ~region, region)
    out = img.copy()
    out[region] = np.clip(source + correction, 0, 1)[region]

    # block with its reflection, and the gripper's glare in the glossy table (it moves with the robot)
    table = np.zeros((H, W), bool)
    table[horizon + 3:] = True
    known = table & ~bad & ~blue & ~bright
    u_grip = cam.project(np.array([run['grip_pos'][0] * [1, 1, 0]]))[0][0]
    glare = np.zeros((H, W), bool)
    glare[horizon + 22:, int(np.clip(u_grip[0] - 28, 0, W)):int(np.clip(u_grip[0] + 42, 0, W))] = True
    glare &= table & ~blue
    if known.sum() > 500:
        fill = _smooth_fit(img, known & ~glare, table)
        full = np.zeros_like(img)
        full[table] = fill
        target = (block | glare) & table & ~blue
        alpha = cv2.GaussianBlur(target.astype(np.float32), (0, 0), 3.0)
        alpha = np.maximum(alpha, (block & table).astype(np.float32))
        alpha[blue | bright] = 0
        grain = out - cv2.GaussianBlur(out, (0, 0), 1.2)
        grain[block | region] = 0
        out = out * (1 - alpha[..., None]) + (full + grain) * alpha[..., None]
    if (block & ~table).any():
        out = cv2.inpaint(np.clip(out * 255, 0, 255).astype(np.uint8), (block & ~table).astype(np.uint8), 4,
                          cv2.INPAINT_TELEA).astype(np.float32) / 255.0
    return np.clip(out, 0, 1).astype(np.float32), horizon


class Background:
    """plate as a texture: table plane z = 0 and backdrop plane y = BACK_Y"""

    def __init__(self, plate):
        self.plate = plate
        self.cam = masks.camera()
        H, W = plate.shape[:2]
        self.table_colour = np.median(plate[int(H * 0.6):].reshape(-1, 3), 0)
        self.wall_colour = np.median(plate[:int(H * 0.4)].reshape(-1, 3), 0)

    def sample(self, P, fallback):
        uv, z = self.cam.project(P)
        H, W = self.plate.shape[:2]
        mapx = (uv[..., 0] - 0.5).astype(np.float32)
        mapy = (uv[..., 1] - 0.5).astype(np.float32)
        col = cv2.remap(self.plate, mapx.reshape(1, -1) if mapx.ndim == 1 else mapx,
                        mapy.reshape(1, -1) if mapy.ndim == 1 else mapy, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE).reshape(P.shape)
        # fade to a plain colour outside the recorded view
        out = np.maximum.reduce([-mapx, mapx - (W - 1), -mapy, mapy - (H - 1), np.zeros_like(mapx)])
        w = np.clip(out / 25.0, 0, 1)[..., None]
        w = np.where(z[..., None] > 0.05, w, 1.0)
        return col * (1 - w) + fallback * w


# ---------------------------------------------------------------- shading
def shade(prims, ids, normal, view, exposure=1.0):
    """colour of every hit pixel; view = unit vectors towards the camera. exposure < 1 gives the white
    parts less of the recording's burnt-out look, so that their shape shows"""
    col = np.zeros(ids.shape + (3,), np.float32)
    for i in np.unique(ids):
        if i < 0:
            continue
        pr = prims[i]
        sel = ids == i
        n = normal[sel]
        d1 = np.clip(n @ KEY, 0, 1)
        d2 = np.clip(n @ FILL, 0, 1)
        h = KEY + view[sel]
        h /= np.linalg.norm(h, axis=1, keepdims=True)
        sp = np.clip((n * h).sum(1), 0, 1)
        if pr.tag == 1:                                                          # the block
            up = np.clip((n[:, 2] - 0.6) / 0.3, 0, 1)[:, None]                  # the face that looks up is pale
            side = RED_SIDE * (0.61 + 0.42 * d1 + 0.20 * np.clip(-n[:, 1], 0, 1))[:, None]
            top = RED_TOP * (0.62 + 0.45 * d1)[:, None]
            c = side * (1 - up) + top * up
        else:
            lum = 0.50 + 0.45 * d1 + 0.18 * d2
            if pr.emit:
                emit = pr.emit * exposure
                lum = lum * (1 - emit) + emit * (0.99 + 0.12 * d1)
            c = pr.color[None, :] * lum[:, None]
            if pr.spec:                                                          # brushed metal
                band = 0.5 + 0.5 * np.cos(5.0 * np.arctan2(n[:, 0], -n[:, 1]) + 0.7)
                c = c * (0.82 + 0.30 * band)[:, None] + pr.spec * (sp ** 30)[:, None]
        col[sel] = np.clip(c, 0, 1)
    return col


def shadow_map(prims, centre, size=0.9, n=170, toward=KEY):
    """fraction of light reaching a grid of table points around `centre`"""
    xs = centre[0] + (np.arange(n) / (n - 1) - 0.5) * size
    ys = centre[1] + (np.arange(n) / (n - 1) - 0.5) * size
    X, Y = np.meshgrid(xs, ys)
    lit = np.ones((n, n), np.float32)
    for pr in prims:
        pts = pr.bound_points()
        lam = pts[:, 2:] / toward[2]
        foot = pts[:, :2] - lam * toward[:2]                     # shadow of the bounding box
        x0 = np.searchsorted(xs, foot[:, 0].min())
        x1 = np.searchsorted(xs, foot[:, 0].max()) + 1
        y0 = np.searchsorted(ys, foot[:, 1].min())
        y1 = np.searchsorted(ys, foot[:, 1].max()) + 1
        x1, y1 = min(x1, n), min(y1, n)
        if x1 <= x0 or y1 <= y0:
            continue
        P = np.stack([X[y0:y1, x0:x1], Y[y0:y1, x0:x1], np.full((y1 - y0, x1 - x0), 1e-4)], -1).reshape(-1, 3)
        # rays from each table point towards the light (parallel rays: shift the origin per point)
        t = _intersect_parallel(pr, P, toward)
        hit = np.isfinite(t)
        if hit.any():
            strength = np.clip(1.0 - (P[hit, 2] + t[hit] * toward[2]) / 0.55, 0.25, 1.0)
            sub = lit[y0:y1, x0:x1].reshape(-1)
            sub[hit] = np.minimum(sub[hit], 1.0 - strength.astype(np.float32))
            lit[y0:y1, x0:x1] = sub.reshape(y1 - y0, x1 - x0)
    lit = cv2.GaussianBlur(lit, (0, 0), 0.012 / (size / n))
    return lit, xs[0], ys[0], xs[1] - xs[0]


def _intersect_parallel(pr, origins, direction):
    """ray parameter for many origins and one direction (inf = miss)"""
    ol = (origins - pr.p) @ pr.R
    dl = direction @ pr.R
    N = len(origins)
    if pr.kind == 'poly':
        num = pr.d[None, :] - ol @ pr.n.T
        den = pr.n @ dl
        te = np.full(N, -np.inf)
        tl = np.full(N, np.inf)
        ok = np.ones(N, bool)
        for k in range(len(den)):
            if den[k] < -1e-12:
                te = np.maximum(te, num[:, k] / den[k])
            elif den[k] > 1e-12:
                tl = np.minimum(tl, num[:, k] / den[k])
            else:
                ok &= num[:, k] >= 0
        return np.where(ok & (te <= tl) & (te > 0), te, np.inf)
    out = np.full(N, np.inf)
    if pr.kind == 'sph':
        segs, r = [(np.zeros(3), np.zeros(3))], pr.r
    elif pr.kind == 'cap':
        segs, r = [(np.asarray(pr.a, float), np.asarray(pr.b, float))], pr.r
    else:
        segs, r = [(np.array([0, 0, -pr.h]), np.array([0, 0, pr.h]))], pr.r
    for a, b in segs:
        for s in np.linspace(0, 1, max(int(np.linalg.norm(b - a) / (0.5 * r)) + 2, 2)):   # chain of spheres
            rel = ol - (a + s * (b - a))
            B = rel @ dl
            C = (rel * rel).sum(1) - r * r
            disc = B * B - C
            t = -B - np.sqrt(np.maximum(disc, 0))
            hit = (disc > 0) & (t > 0)
            out[hit] = np.minimum(out[hit], t[hit])
    return out


def scene_prims(run, i):
    R = run['block_R'][i]
    block = rc.hex_prism(S.BLOCK_W + 0.0012, -S.BLOCK_H / 2 - 0.0004, S.BLOCK_H / 2, R=R, p=run['block_pos'][i],
                         color=RED_SIDE, tag=1)
    return [block] + masks.robot_prims(run, i)            # the gripper as the masks see it


def mirrored(prims):
    Mz = np.diag([1.0, 1.0, -1.0])
    out = []
    for pr in prims:
        q = rc.Prim(pr.kind, Mz @ pr.R, Mz @ pr.p, color=pr.color, tag=pr.tag)
        for k, v in pr.__dict__.items():
            if k not in ('R', 'p'):
                setattr(q, k, v)
        out.append(q)
    return out


def render_frame(cam, run, i, bg, plate_is_view, ss=3):
    W, H = cam.size
    exposure = 1.0 if plate_is_view else 0.55
    prims = scene_prims(run, i)
    d, depth, ids, normal = rc.trace(prims, cam, (0, 0, W, H), ss)
    view = -d / np.linalg.norm(d, axis=2, keepdims=True)

    # static background: table plane, backdrop
    with np.errstate(divide='ignore', invalid='ignore'):
        t_table = np.where(d[..., 2] < -1e-9, -cam.pos[2] / d[..., 2], np.inf)
        t_wall = np.where(d[..., 1] > 1e-9, (BACK_Y - cam.pos[1]) / d[..., 1], np.inf)
    on_table = t_table <= t_wall
    t_bg = np.where(on_table, t_table, t_wall)
    P = cam.pos + np.where(np.isfinite(t_bg), t_bg, 50.0)[..., None] * d
    if plate_is_view:
        back = cv2.resize(bg.plate, (W * ss, H * ss), interpolation=cv2.INTER_CUBIC)
        back = np.clip(back, 0, 1)
    else:
        P32 = P.reshape(-1, 3)
        fallback = np.where(on_table.reshape(-1, 1), bg.table_colour, bg.wall_colour)
        back = np.empty_like(P32)
        for k in range(0, len(P32), 16000):
            back[k:k + 16000] = bg.sample(P32[k:k + 16000], fallback[k:k + 16000])
        back = back.reshape(H * ss, W * ss, 3).astype(np.float32)
        dark = np.clip(1.15 - 0.35 * np.hypot(P[..., 0] - 0.35, P[..., 1] + 0.2), 0.55, 1.0)
        out_of_view = dark[..., None]
        src_uv, _ = bg.cam.project(P)
        inside = ((src_uv >= 0) & (src_uv < S.IMG)).all(-1)
        back = np.where(inside[..., None], back, back * out_of_view).astype(np.float32)

    table_px = on_table & np.isfinite(t_table)
    # shadows on the table
    centre = run['grip_pos'][i][:2]
    lit, x0, y0, step = shadow_map(prims, centre)
    mx = ((P[..., 0] - x0) / step).astype(np.float32)
    my = ((P[..., 1] - y0) / step).astype(np.float32)
    shade_bg = cv2.remap(lit, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
    back = back * np.where(table_px, 0.45 + 0.55 * shade_bg, 1.0)[..., None].astype(np.float32)

    # glossy reflection of block and robot in the table
    mir = mirrored(prims)
    md, mdepth, mids, mnormal = rc.trace(mir, cam, (0, 0, W, H), 1)
    if (mids >= 0).any():
        Mz = np.array([1.0, 1.0, -1.0])
        mview = -md / np.linalg.norm(md, axis=2, keepdims=True)
        mcol = shade(prims, mids, mnormal * Mz, mview * Mz, exposure)
        hit_z = -(cam.pos[2] + np.where(mids >= 0, mdepth, 0) * md[..., 2])        # height of the mirrored point
        is_block = np.zeros(mids.shape, bool)
        for k, pr in enumerate(prims):
            if pr.tag == 1:
                is_block |= mids == k
        hit_z = np.maximum(hit_z, 0)
        lum = np.zeros((H, W, 3), np.float32)
        fade = np.zeros((H, W), np.float32)
        # the block stands close to the table (fairly sharp); the robot is high above it (a soft glow)
        for part, weight, blur in ((is_block, 0.55 * np.exp(-hit_z / 0.022), 1.4),
                                   (~is_block, 0.13 * np.exp(-np.maximum(hit_z - 0.05, 0) / 0.20), 6.0)):
            f = np.where((mids >= 0) & part, weight, 0).astype(np.float32)
            blur = blur * W / 224.0
            lum += cv2.GaussianBlur(mcol * f[..., None], (0, 0), blur)
            fade += cv2.GaussianBlur(f, (0, 0), blur)
        fade = np.minimum(fade, 0.8)
        lum = cv2.resize(lum, (W * ss, H * ss), interpolation=cv2.INTER_LINEAR)
        fade = cv2.resize(fade, (W * ss, H * ss), interpolation=cv2.INTER_LINEAR)
        refl = back * (1 - fade[..., None]) + lum
        back = np.where(table_px[..., None], refl, back).astype(np.float32)

    col = shade(prims, ids, normal, view, exposure)
    # the block under the gripper lies in its shadow
    block_px = ids == 0
    if block_px.any():
        Pb = cam.pos + depth[block_px][:, None] * d[block_px] + normal[block_px] * 1e-4
        blocked = np.zeros(len(Pb), bool)
        for pr in prims[1:]:
            blocked |= np.isfinite(_intersect_parallel(pr, Pb, KEY))
        c = col[block_px]
        c[blocked] *= np.array([0.66, 0.55, 0.55], np.float32)
        # between the fingers the top gets little light, except at its front edge
        offset = run['grip_pos'][i] - run['block_pos'][i]
        dim = (np.clip((0.075 - offset[2]) / 0.03, 0, 1) * np.clip((offset[2] + 0.04) / 0.02, 0, 1)
               * np.clip((0.035 - np.hypot(offset[0], offset[1])) / 0.02, 0, 1))
        up = normal[block_px][:, 2] > 0.8
        front = np.clip((run['block_pos'][i][1] - Pb[up, 1] - 0.003) / 0.012, 0, 1)[:, None]
        under = SHADED_TOP + front * (RED_TOP - SHADED_TOP)
        c[up] = c[up] * (1 - dim) + under * dim
        col[block_px] = c
    img = np.where((ids >= 0)[..., None], col, back)
    img = cv2.resize(img.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    if plate_is_view:
        img = cv2.GaussianBlur(img, (0, 0), 0.45)           # match the softness of the recording
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def write_mp4(path, frames):
    h, w = frames[0].shape[:2]
    writer = imageio_ffmpeg.write_frames(path, (w, h), fps=5, codec='libx264', pix_fmt_out='yuv420p',
                                         quality=8, macro_block_size=8,
                                         output_params=['-threads', '1'])
    writer.send(None)
    for f in frames:
        writer.send(np.ascontiguousarray(f))
    writer.close()


def write_videos(dst, image, mask, run, init):
    plate, _ = clean_plate(image, mask, run, init)
    bg = Background(plate)
    cam = masks.camera()
    novel = rc.Camera.look_at((0.85, -0.72, 0.38), (0.34, -0.13, 0.09), 36.0, 448)
    n = len(run['block_pos'])
    write_mp4(os.path.join(dst, 'camera.mp4'), [render_frame(cam, run, i, bg, True) for i in range(n)])
    write_mp4(os.path.join(dst, 'novel.mp4'), [render_frame(novel, run, i, bg, False, ss=2) for i in range(n)])
