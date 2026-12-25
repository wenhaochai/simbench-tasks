"""camera.mp4 (recorded viewpoint) and novel.mp4 (a side view) of the simulated run.

The static scene comes from the first frame only: the cups are cut out and the hole is filled with
table texture. Everything that moves is drawn from the simulation state.
"""
import os
import numpy as np
import cv2
import imageio_ffmpeg
import robot
from render import pixel_rays, Camera, Scene, rasterize, hull_faces
from world import CUP_LABEL, behind_table

LIGHT = np.array([0.30, 0.10, 1.0]) / np.linalg.norm([0.30, 0.10, 1.0])
TABLE_EDGE_PX = ((546.0, 0.0), (622.0, 478.0))        # right table edge in the recorded view
SHADOW_DIR = np.array([0.08, 0.03, 1.0]) / np.linalg.norm([0.08, 0.03, 1.0])
# corners of the black tape frame in the recorded view (outer, inner)
FRAME_PX = (((200.0, 301.5), (452.5, 304.5), (461.5, 480.5), (180.0, 476.5)),
            ((216.0, 318.0), (437.0, 321.5), (440.5, 458.0), (202.5, 456.0)))
FLOOR_DROP = 0.72


# ------------------------------------------------------------------ static scene
def background_plate(first, mask, robot_mask):
    """first frame without cups (and without robot), filled with neighbouring table texture"""
    gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    moving = mask | robot_mask
    hole = cv2.dilate(moving.astype(np.uint8), k) > 0
    hole &= ~((gray < 75) & ~moving)                     # keep the black tape and base plate
    hole8 = hole.astype(np.uint8)
    table = (gray > 90) & (gray < 165) & ~hole
    clean = first.copy()
    clean[gray < 90] = np.median(first[table], 0).astype(np.uint8)      # dark things must not bleed in
    low = cv2.inpaint(clean, hole8, 6, cv2.INPAINT_TELEA)
    low = cv2.GaussianBlur(low, (0, 0), 5).astype(np.float32)
    detail = first.astype(np.float32) - cv2.GaussianBlur(first, (0, 0), 2.5).astype(np.float32)
    usable = ~cv2.dilate(hole8, np.ones((5, 5), np.uint8)).astype(bool) & (gray > 90) & (np.abs(detail).max(2) < 22)
    out = first.astype(np.float32)
    todo = hole.copy()
    ys, xs = np.nonzero(hole)
    h, w = gray.shape
    for dx, dy in ((-190, 0), (-260, 30), (-150, -90), (-330, 0), (-120, 120), (0, -130), (90, 0), (0, 150)):
        sx, sy = xs + dx, ys + dy
        ok = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h) & todo[ys, xs]
        ok[ok] = usable[sy[ok], sx[ok]]
        out[ys[ok], xs[ok]] = low[ys[ok], xs[ok]] + detail[sy[ok], sx[ok]]
        todo[ys[ok], xs[ok]] = False
    out[todo] = low[todo]
    return np.clip(out, 0, 255).astype(np.uint8)


def on_plane(cam, uv, z):
    d = pixel_rays(cam, uv[..., 0], uv[..., 1])
    s = (z - cam.pos[2]) / d[..., 2]
    return cam.pos + s[..., None] * d, s


class TableTexture:
    """top-down texture of the table plane, taken from the plate seen by the recorded camera"""

    X = (-0.20, 0.95)
    Y = (-0.65, 0.45)
    RES = 0.001

    def __init__(self, cam, plate, zt):
        nx, ny = int((self.X[1] - self.X[0]) / self.RES), int((self.Y[1] - self.Y[0]) / self.RES)
        gx, gy = np.meshgrid(self.X[0] + self.RES * np.arange(nx), self.Y[0] + self.RES * np.arange(ny))
        P = np.stack([gx, gy, np.full(gx.shape, zt)], -1)
        uv, depth = cam.project(P)
        uv = uv.astype(np.float32)
        seen = cv2.remap(plate, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        inside = (depth > 0.1) & (uv[..., 0] > 3) & (uv[..., 0] < cam.w - 4) & (uv[..., 1] > 3) & (uv[..., 1] < cam.h - 4)
        # plain table elsewhere: mirror-tile a clean square of it
        patch_w = np.array([0.22, -0.27]), np.array([0.40, -0.09])
        i0 = ((patch_w[0] - [self.X[0], self.Y[0]]) / self.RES).astype(int)
        i1 = ((patch_w[1] - [self.X[0], self.Y[0]]) / self.RES).astype(int)
        patch = seen[i0[1]:i1[1], i0[0]:i1[0]]
        tile = np.concatenate([patch, patch[:, ::-1]], 1)
        tile = np.concatenate([tile, tile[::-1]], 0)
        fill = np.tile(tile, (ny // tile.shape[0] + 1, nx // tile.shape[1] + 1, 1))[:ny, :nx]
        w = cv2.distanceTransform(np.pad(inside.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        w = np.clip(w / 30.0, 0, 1)[..., None]
        self.img = (seen * w + fill * (1 - w)).astype(np.uint8)
        # the tape frame is redrawn from its corners on the table, sharp and complete
        quads = []
        for q in FRAME_PX:
            P, _ = on_plane(cam, np.array(q), zt)
            quads.append(np.round((P[:, :2] - [self.X[0], self.Y[0]]) / self.RES * 16).astype(np.int32))
        ring = np.zeros((ny, nx), np.uint8)
        cv2.fillConvexPoly(ring, quads[0], 255, cv2.LINE_AA, 4)
        cv2.fillConvexPoly(ring, quads[1], 0, cv2.LINE_AA, 4)
        a = (ring / 255.0)[..., None]
        tape = np.median(plate[304:314, 260:400].reshape(-1, 3), 0)
        grain = (fill.astype(np.float32) - fill.reshape(-1, 3).mean(0)) * 0.25
        self.img = np.clip(self.img * (1 - a) + (tape + grain) * a, 0, 255).astype(np.uint8)
        P, _ = on_plane(cam, np.array([(224.0, 24.0), (436.0, 26.5)]), zt)
        corners = np.array([[-0.09, P[0, 1]], [-0.09, P[1, 1]], P[1, :2], P[0, :2]])
        corners = np.round((corners - [self.X[0], self.Y[0]]) / self.RES * 16).astype(np.int32)
        cv2.fillConvexPoly(self.img, corners, (30, 32, 34), cv2.LINE_AA, 4)

    def sample(self, P):
        m = ((P[..., :2] - [self.X[0], self.Y[0]]) / self.RES).astype(np.float32)
        return cv2.remap(self.img, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def scene_backdrop(view, texture, zt, edge):
    """what a new viewpoint sees without robot and cups: table, its edge, floor tiles, wall"""
    u, v = np.meshgrid(np.arange(view.w, dtype=float), np.arange(view.h, dtype=float))
    d = pixel_rays(view, u, v)
    out = np.zeros((view.h, view.w, 3), np.float32)
    # wall / room behind
    out[:] = np.array([152, 156, 158], np.float32) - 40 * np.clip(v / view.h, 0, 1)[..., None]
    down = d[..., 2] < -1e-3
    a, b = edge                                    # edge line: y = a + b x, table on the smaller y side
    s = np.where(down, (zt - FLOOR_DROP - view.pos[2]) / np.minimum(d[..., 2], -1e-3), 0)
    Pf = view.pos + s[..., None] * d
    floor = down & (s < 6)
    tile = np.array([128, 132, 138], np.float32)     # BGR
    grout = (((Pf[..., 0] + 0.05) % 0.3) < 0.006) | (((Pf[..., 1] + 0.02) % 0.3) < 0.006)
    out[floor] = np.where(grout[floor][:, None], tile * 0.55, tile)
    # side face of the table top
    den = d[..., 1] - b * d[..., 0]
    se = np.where(np.abs(den) > 1e-6, (a + b * view.pos[0] - view.pos[1]) / np.where(np.abs(den) > 1e-6, den, 1), -1)
    Pe = view.pos + se[..., None] * d
    face = (se > 0) & (Pe[..., 2] <= zt) & (Pe[..., 2] > zt - 0.035) & (Pe[..., 0] > -0.2) & (Pe[..., 0] < 0.95)
    out[face] = (70, 78, 90)
    st = np.where(down, (zt - view.pos[2]) / np.minimum(d[..., 2], -1e-3), 0)
    P = view.pos + st[..., None] * d
    table = down & (P[..., 1] < a + b * P[..., 0]) & (P[..., 0] > -0.2) & (P[..., 0] < 0.95) & (P[..., 1] > -0.65)
    tex = texture.sample(P)
    out[table] = tex[table]
    return out.astype(np.uint8)


# ------------------------------------------------------------------ moving things
def details():
    """visual-only details in the hand frame: camera vents, screw slots, marks on the wrist label"""
    th, xa = robot.CAMQ[0], robot.CAMQ[1]
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    o = np.array([-0.080, -0.0378, 0.0062])
    out = []
    # two rows of vent slots on the silver face below the screw plate (positions measured in the video)
    for z, half in ((0.0180, 0.0019), (0.0222, 0.0006)):
        for y in np.linspace(-0.0305, 0.0305, 20):
            v = [[x, y + a * 0.00075, z + b * half] for x in (xa - 0.0007, xa - 0.0001) for a in (-1, 1) for b in (-1, 1)]
            out.append((np.array(v) @ R.T + o, (55, 58, 60)))
    for sy in (-1, 1):
        for dy, dz in ((0.0030, 0.0007), (0.0007, 0.0030)):
            v = [[x, sy * 0.0222 + a * dy, b * dz] for x in (-0.0042, -0.0036) for a in (-1, 1) for b in (-1, 1)]
            out.append((np.array(v, float) @ R.T + o, (70, 72, 74)))
    r, _, _, cx, cy = robot.PARAMS['w6']
    z0, z1 = robot.PARAMS['lab']
    rng = np.random.default_rng(3)
    for _ in range(46):
        a = rng.uniform(0, 2 * np.pi)
        z = rng.uniform(z0 + 0.005, z1 - 0.005)
        da, dz = rng.uniform(0.02, 0.09), rng.uniform(0.0008, 0.002)
        v = [[cx + rr * np.cos(a + i * da), cy + rr * np.sin(a + i * da), z + k * dz]
             for rr in (r + 0.0003, r + 0.0011) for i in (-1, 1) for k in (-1, 1)]
        out.append((np.array(v), (60, 62, 64)))
    return [(v, hull_faces(v), col) for v, col in out]


def cable_tail(q, zt):
    """continuation of the camera cable from its far end down to the table behind the base"""
    p = np.array(robot.USB)
    p0, d = p[6:9], p[9:12]
    p1, p2, p3 = p0 - 0.45 * d, np.array([-0.10, 0.07, 0.14]), np.array([-0.075, 0.06, zt + 0.004])
    s = np.linspace(0, 1, 20)[:, None]
    pts = (1 - s) ** 3 * p0 + 3 * (1 - s) ** 2 * s * p1 + 3 * (1 - s) * s ** 2 * p2 + s ** 3 * p3
    return robot.tube(pts, 0.0029)


def shadows(view, zt, poses, cups, rob_parts):
    """multiplier image for the table: soft contact shadows of cups and robot"""
    small = view.scaled(0.25)
    m_cup = np.zeros((small.h, small.w), np.float32)
    m_rob = np.zeros_like(m_cup)

    def stamp(target, v, grow=1.0):
        h = v[:, 2] - zt
        g = v - SHADOW_DIR * (h / SHADOW_DIR[2])[:, None]
        g = g.mean(0) + (g - g.mean(0)) * grow
        uv, depth = small.project(g)
        if (depth < 0.05).any():
            return
        hull = cv2.convexHull(np.round(uv * 16).astype(np.int32))
        cv2.fillConvexPoly(target, hull, 1.0, 8, 4)

    for T in poses:
        v = cups.world(T)
        if v[:, 2].max() < zt:
            continue                                  # fell off the table
        low = v[:len(v) // 2]
        if np.ptp(low[:, 2]) < 0.03 and low[:, 2].mean() < zt + 0.015:
            stamp(m_cup, low, 1.12)
        else:
            stamp(m_cup, v, 1.0)
    for v in rob_parts:
        stamp(m_rob, v, 1.05)
    m_cup = cv2.GaussianBlur(m_cup, (0, 0), 1.6)
    m_rob = cv2.GaussianBlur(m_rob, (0, 0), 5.0)
    s = (1 - 0.14 * m_cup) * (1 - 0.11 * np.minimum(m_rob, 1))
    return cv2.resize(s, (view.w, view.h), interpolation=cv2.INTER_LINEAR)[..., None]


def shade_cups(cam, cfg, poses, pix, inv, tri_cup, out):
    """per pixel shading of the cups from the 3D point that each pixel shows"""
    cup = cfg['cup']
    H, rb, rt = cup['height'], cup['base_r'], cup['rim_r']
    u, v = pix % cam.w, pix // cam.w
    P = cam.pos + pixel_rays(cam, u.astype(float), v.astype(float)) / inv[pix][:, None]
    view = cam.pos - P
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    for i, T in enumerate(poses):
        sel = tri_cup == i
        if not sel.any():
            continue
        R = T[:3, :3]
        q = (P[sel] - T[:3, 3]) @ R
        r = np.hypot(q[:, 0], q[:, 1])
        top = q[:, 2] > H - 0.0015
        under = q[:, 2] < 0.0006                      # open end, seen when a cup tips over
        n = np.stack([q[:, 0] / np.maximum(r, 1e-6), q[:, 1] / np.maximum(r, 1e-6),
                      np.full(len(r), (rt - rb) / H)], 1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        n[top] = (0, 0, 1)
        n[under] = (0, 0, -1)
        nw = n @ R.T
        lam = np.clip(nw @ LIGHT, 0, 1)
        facing = np.clip((nw * view[sel]).sum(1), 0, 1)
        col = np.empty((len(r), 3), np.float32)
        col[:] = (137, 140, 137)                      # BGR, translucent white wall
        col += (26 * lam + 16 * facing)[:, None]
        warm = np.clip(1 - q[:, 2] / (0.5 * H), 0, 1)
        col += warm[:, None] * np.array([-4, 2, 5], np.float32)
        lip = (q[:, 2] < 0.0045) & ~top & ~under
        col[lip] += 38
        cap = np.array([221, 218, 213], np.float32) + 8 * np.clip(1 - r / rb, 0, 1)[:, None]
        col[top] = cap[top]
        col[top & (r > rb - 0.0032)] -= 3
        col[top & (r > rb - 0.0045) & (r <= rb - 0.0032)] -= 9
        col[under & (r < rt - 0.004)] = (120, 124, 128)
        col[under & (r >= rt - 0.004)] = (200, 204, 206)
        out[pix[sel]] = col


def render_frame(cam, cfg, backdrop, rob, cups, extra, q, grip, poses, tail=()):
    sc = Scene()
    for T in poses:
        cups.add(sc, [T])
    ncup = len(cups.faces)
    rob.add(sc, q, grip)
    F = robot.frames(q)
    for v, faces, col in extra:
        sc.add(v @ F[6][:3, :3].T + F[6][:3, 3], faces, col, 4)
    for v, faces in tail:
        sc.add(v, faces, (30, 30, 30), 5)
    tri, nrm, col, lab = sc.arrays()
    inv, idx = rasterize(cam, tri, nrm)
    parts = [v @ F[f][:3, :3].T + F[f][:3, 3] for f, v, _, _ in robot.parts(robot.PARAMS, grip)]
    img = (backdrop * shadows(cam, cfg['table_z'], poses, cups, parts)).reshape(-1, 3)
    pix = np.nonzero(idx >= 0)[0]
    if any(T[2, 3] < cfg['table_z'] - 0.012 for T in poses):
        pix = pix[~((lab[idx[pix]] == CUP_LABEL) & behind_table(cam, cfg, pix, inv))]
    t = idx[pix]
    is_cup = lab[t] == CUP_LABEL
    # robot, cables and details: flat shading with a soft highlight (colours are RGB)
    r = t[~is_cup]
    n = nrm[r]
    lam = np.clip(n @ LIGHT, 0, 1)
    base = col[r][:, ::-1]
    dark = base.mean(1) < 100
    rc = base * np.where(dark, 0.72 + 0.55 * lam, 0.66 + 0.42 * lam)[:, None]
    rc += (np.where(dark, 26, 14) * np.clip(n @ np.array([0.45, -0.1, 0.89]), 0, 1) ** 8)[:, None]
    img[pix[~is_cup]] = rc
    shade_cups(cam, cfg, poses, pix[is_cup], inv, t[is_cup] // ncup, img)
    return np.clip(img, 0, 255).astype(np.uint8).reshape(cam.h, cam.w, 3)


def writer(path, size):
    w = imageio_ffmpeg.write_frames(path, size, fps=10, codec='libx264', pix_fmt_in='bgr24', pix_fmt_out='yuv420p',
                                    quality=None, macro_block_size=1,
                                    output_params=['-crf', '19', '-preset', 'veryfast', '-threads', '1'])
    w.send(None)
    return w


def render_videos(out, cfg, first, mask, t, joints, grip, poses, rob, cups):
    cam = Camera.from_params(cfg['cam'])
    zt = cfg['table_z']
    # robot parts visible in the first frame are cut out of the plate, except the static base
    sc = Scene()
    F = robot.frames(joints[0])
    for (f, v, _, _), faces in zip(robot.parts(robot.PARAMS, grip[0]), rob.faces):
        if f > 1:
            sc.add(v @ F[f][:3, :3].T + F[f][:3, 3], faces, (0, 0, 0), 2)
    tri, nrm, _, _ = sc.arrays()
    rmask = (rasterize(cam, tri, nrm)[1] >= 0).reshape(cam.h, cam.w)
    gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    plate = background_plate(first, mask, rmask & (gray < 90))
    extra = details()

    edge_pts, _ = on_plane(cam, np.array(TABLE_EDGE_PX), zt)
    b = (edge_pts[1, 1] - edge_pts[0, 1]) / (edge_pts[1, 0] - edge_pts[0, 0])
    edge = (edge_pts[0, 1] - b * edge_pts[0, 0], b)

    views = {}
    hi = cam.scaled(2)
    plate_hi = cv2.resize(plate, (hi.w, hi.h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    views['camera'] = (hi, plate_hi)
    side = Camera.look_at((0.90, -0.40, 0.34), (0.34, 0.02, 0.085), 700.0).scaled(2)
    texture = TableTexture(cam, plate, zt)
    views['novel'] = (side, scene_backdrop(side, texture, zt, edge).astype(np.float32))

    tail = [(v, hull_faces(v)) for v in cable_tail(joints[0], zt)]

    for name, (view, backdrop) in views.items():
        w = writer(os.path.join(out, name + '.mp4'), (640, 480))
        for k in range(len(t)):
            img = render_frame(view, cfg, backdrop, rob, cups, extra, joints[k], grip[k], poses[k],
                               tail if name == 'novel' else ())
            img = cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)
            w.send(np.ascontiguousarray(img))
        w.close()
