"""camera.mp4 (as the recorded camera sees the scene) and novel.mp4 (another viewpoint).

The still scenery comes from the first frame, with the places hidden by the arm and the rope filled from
background.png (one still image of the empty table).  Arm and rope are drawn from the simulation."""
import os
import numpy as np, cv2, imageio_ffmpeg
from scipy.ndimage import gaussian_filter
import robot, render, simcore

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = render.W, render.H
ROPE_COLOUR = (150, 200, 208)
BEAD_COLOUR = (38, 40, 44)
SS = 2                                    # supersampling


def writer(path, fps):
    w = imageio_ffmpeg.write_frames(path, (W, H), pix_fmt_in='rgb24', fps=fps, macro_block_size=8,
                                    output_params=['-crf', '20', '-preset', 'veryfast', '-threads', '1'], ffmpeg_log_level='error')
    w.send(None)
    return w


# ---------------------------------------------------------------- still scenery
def clean_plate(first, mask, obs, R, p):
    """the first frame with the arm and the rope removed"""
    plate = cv2.imread(os.path.join(HERE, 'background.png'))
    buf = render.Buffer(render.Camera(), 1)
    T, C = render.robot_triangles(R, p, bodies=range(1, 7))
    T = render.subdivide(T, 0.03)
    buf.draw(T, np.zeros((len(T), 3)), 1)
    hide = cv2.dilate((buf.ids > 0).astype(np.uint8), np.ones((13, 13))) > 0
    hide |= cv2.dilate((obs['seg'] | (mask > 0)).astype(np.uint8), np.ones((27, 27))) > 0     # with its shadow and halo
    # match the stored plate to this recording: the difference seen around each hole is carried into it
    keep = (~(cv2.dilate(hide.astype(np.uint8), np.ones((15, 15))) > 0)).astype(np.float32)      # away from shadows
    diff = (first.astype(np.float32) - plate.astype(np.float32))
    diff = np.clip(diff, -30, 30) * keep[..., None]
    fill = np.zeros_like(diff); done = np.zeros(keep.shape, np.float32)
    for sigma in (4, 12, 40, 120):                      # nearest reliable neighbourhood first
        wsum = cv2.GaussianBlur(keep, (0, 0), sigma)
        est = cv2.GaussianBlur(diff, (0, 0), sigma) / np.maximum(wsum, 1e-6)[..., None]
        use = np.clip(wsum / 0.15, 0, 1) * (1 - done)
        fill += est * use[..., None]; done += use
    plate = np.clip(plate + fill / np.maximum(done, 1e-6)[..., None], 0, 255)
    soft = cv2.GaussianBlur(hide.astype(np.float32), (0, 0), 5)
    soft = np.maximum(soft, hide)[..., None]
    return (first * (1 - soft) + plate * soft).astype(np.uint8)


def look_at(pos, target, f, shift=(0.0, 0.0)):
    pos, target = np.array(pos, float), np.array(target, float)
    z = target - pos; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return render.Camera(R, -R @ pos, f * SS, False, (W / 2 - shift[0]) * SS - 0.5, (H / 2 - shift[1]) * SS - 0.5)


def wall_planes():
    """the two walls at the back of the counter, from their foot lines in the recorded image"""
    walls = []
    for a, b, top in (((188, 130), (324, 89), None), ((324, 89), (639, 129), (336, 21))):
        A, B = robot.pixels_to_plane(np.array([a, b], float))
        d = B - A; d[2] = 0; d /= np.linalg.norm(d)
        n = np.cross(d, [0, 0, 1.0])
        if np.dot(robot.CAM_POS - A, n) < 0:
            n = -n
        h = 0.5
        if top is not None:                    # the stone backsplash ends below the painted wall
            r = robot.pixel_rays(np.array(top, float))
            s = np.dot(A - robot.CAM_POS, n) / np.dot(r, n)
            h = float(robot.CAM_POS[2] + s * r[2])
        walls.append(dict(A=A, d=d, n=n, length=np.linalg.norm((B - A)[:2]), stone=h if top is not None else 0.0))
    return walls


def granite_texture(plate, n=1024):
    """speckled stone with the colours of the counter, used where the recorded camera saw nothing"""
    patch = plate[360:478, 5:240].reshape(-1, 3).astype(float)      # the colours of the counter, near the camera
    patch = 0.8 * (patch - patch.mean(0)) + patch.mean(0) + 18
    patch = patch[np.argsort(patch @ [0.11, 0.59, 0.3])]
    rng = np.random.default_rng(3)
    noise = sum(amp * sig * gaussian_filter(rng.standard_normal((n, n)).astype(np.float32), sig, mode='wrap')
                for sig, amp in ((1.2, 1.0), (2.8, 1.0), (7.0, 0.35)))
    rank = np.argsort(np.argsort(noise.ravel())).reshape(n, n)
    tex = patch[(rank * (len(patch) - 1) // (n * n - 1))].astype(np.uint8)
    return cv2.GaussianBlur(tex, (0, 0), 0.9), 0.0009


def sample_tile(tile, scale, a, b):
    n = len(tile)
    i = np.mod(np.floor(a / scale).astype(np.int64), n)
    j = np.mod(np.floor(b / scale).astype(np.int64), n)
    return tile[j, i]


# the sheet in its own coordinates: u along the edge with the holes, v towards it (measured on the recording)
PX_PER_M = 3000


def sheet_coordinates(P):
    """table points -> (u, v) on the sheet of paper, in metres from its corner"""
    px, py, a, _ = robot.C['paper']
    s = robot.table_to_base(P)[..., :2] - (px, py)
    return s @ np.array([np.cos(a), np.sin(a)]), s @ np.array([np.sin(a), -np.cos(a)])


def paper_texture(plate):
    """college-ruled sheet with margin and three holes; its shade is fitted to the recorded one"""
    px, py, a, _ = robot.C['paper']
    L, Wd = robot.C['paper_size']
    ta, tb, tc = robot.C['table']
    u, v = np.meshgrid(np.linspace(0.01, L - 0.01, 60), np.linspace(0.01, Wd - 0.03, 40))
    x = px + u * np.cos(a) + v * np.sin(a); y = py + u * np.sin(a) - v * np.cos(a)
    uv = robot.project(robot.base_to_table(np.stack([x, y, ta + tb * x + tc * (y + 0.25)], -1))).astype(np.float32)
    seen = cv2.remap(plate, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR).astype(float).reshape(-1, 3)
    A = np.c_[np.ones(u.size), u.ravel(), v.ravel()]
    ok = np.ones(u.size, bool)
    for _ in range(3):                                   # leave out whatever is not plain paper
        coef = np.linalg.lstsq(A[ok], seen[ok], rcond=None)[0]
        err = np.abs(A @ coef - seen).sum(1)
        ok = err < 2.0 * np.median(err) + 3
    nu, nv = int(L * PX_PER_M), int(Wd * PX_PER_M)
    gu, gv = np.meshgrid(np.arange(nu) / PX_PER_M, np.arange(nv) / PX_PER_M)
    tex = np.stack([np.ones(gu.shape), gu, gv], -1) @ coef
    ruled = (np.abs((gu - 0.032 + 0.00356) % 0.00711 - 0.00356) < 0.00025) & (gu > 0.030) & (gu < L - 0.012) & (gv < 0.1865)
    tex[ruled] *= (0.93, 0.91, 0.91)
    tex[np.abs(gv - 0.1865) < 0.0003] *= (0.87, 0.86, 0.90)
    for hole in (0.025, 0.130, 0.240):
        tex[np.hypot(gu - hole, gv - 0.195) < 0.0036] = (60, 58, 58)
    return np.clip(tex, 0, 255).astype(np.float32)


def novel_background(cam, plate):
    """the scene without arm and rope from another side: ray-cast table and walls, drawn from the measured
    layout with the recorded colours (pasting recorded pixels would smear them at a new angle)"""
    u, v = np.meshgrid(np.arange(W * SS), np.arange(H * SS))
    rays = np.stack([(u - cam.cx) / cam.f, (v - cam.cy) / cam.f, np.ones(u.shape)], -1) @ cam.R
    origin = cam.pos
    best = np.full(u.shape, np.inf)
    img = np.zeros((H * SS, W * SS, 3), np.float32) + np.array((200, 198, 196), np.float32)
    tile, scale = granite_texture(plate)

    # table
    with np.errstate(divide='ignore', invalid='ignore'):
        s = -origin[2] / rays[..., 2]
    P = origin + np.where(np.isfinite(s), s, 0)[..., None] * rays
    walls = wall_planes()
    inside = s > 0
    for wl in walls:
        inside &= ((P - wl['A']) @ wl['n'] > 0)
    col = sample_tile(tile, scale, P[..., 0], P[..., 1]).astype(np.float32)
    su, sv = sheet_coordinates(P)
    L, Wd = robot.C['paper_size']
    sheet = paper_texture(plate)
    paper = cv2.remap(sheet, (su * PX_PER_M).astype(np.float32), (sv * PX_PER_M).astype(np.float32),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    on = (su >= 0) & (su <= L) & (sv >= 0) & (sv <= Wd)
    col[on] = paper[on]
    for cu, cv in ((0.004, Wd - 0.002), (L - 0.004, 0.006)):     # blue tape on two corners
        col[(np.abs(su - cu) < 0.008) & (np.abs(sv - cv) < 0.008)] = (150, 82, 32)
    img[inside] = col[inside]
    best[inside] = s[inside]
    # walls
    for i, wl in enumerate(walls):
        den = rays @ wl['n']
        with np.errstate(divide='ignore', invalid='ignore'):
            s = ((wl['A'] - origin) @ wl['n']) / den
        s = np.where(np.isfinite(s), s, -1)
        Q = origin + s[..., None] * rays
        along = (Q - wl['A']) @ wl['d']
        hit = (s > 0) & (Q[..., 2] >= 0) & (Q[..., 2] < 0.6) & (s < best) & (den < 0)
        # walls meet at the corner and run on to the sides
        other = walls[1 - i]
        hit &= (Q - other['A']) @ other['n'] > -1e-3
        if not hit.any():
            continue
        stone = Q[..., 2] < wl['stone']
        paint = np.zeros(Q.shape, np.float32) + np.array((196, 194, 190), np.float32)
        paint *= (1 - 0.12 * np.clip(Q[..., 2] / 0.6, 0, 1))[..., None]
        speck = sample_tile(tile, scale, along, Q[..., 2] * 1.0).astype(np.float32)
        col = np.where(stone[..., None], speck, paint)
        img[hit] = col[hit]
        best[hit] = s[hit]
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- moving things
def refine(X, m=3):
    """Catmull-Rom points between the particles"""
    Q = np.r_[X[:1] * 2 - X[1:2], X, X[-1:] * 2 - X[-2:-1]]
    t = np.arange(m) / m
    B = 0.5 * np.stack([-t ** 3 + 2 * t ** 2 - t, 3 * t ** 3 - 5 * t ** 2 + 2, -3 * t ** 3 + 4 * t ** 2 + t, t ** 3 - t ** 2], 1)
    seg = np.stack([Q[i:i + 4] for i in range(len(X) - 1)])
    return np.r_[np.einsum('mk,nkd->nmd', B, seg).reshape(-1, 3), X[-1:]]


def torus(centre, axis, radius, thick, n=14, m=6):
    a = axis / max(np.linalg.norm(axis), 1e-9)
    e = np.cross(a, [0.2, 0.3, 1.0]); e /= np.linalg.norm(e); f = np.cross(a, e)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)[:, None]; ph = np.linspace(0, 2 * np.pi, m, endpoint=False)[:, None, None]
    ring = np.cos(th) * e + np.sin(th) * f
    P = centre + ring * radius + thick * (np.cos(ph) * ring + np.sin(ph) * a)     # (m, n, 3)
    a0 = P; a1 = np.roll(P, -1, 1); b0 = np.roll(P, -1, 0); b1 = np.roll(np.roll(P, -1, 0), -1, 1)
    return np.concatenate([np.stack([a0, a1, b1], 2).reshape(-1, 3, 3), np.stack([a0, b1, b0], 2).reshape(-1, 3, 3)])


def pretty_rope(Xk, S, uk, P):
    """the same rope as the masks, drawn finer: smooth tube, knots as two crossed loops, frayed ends"""
    Y = refine(Xk)
    sy = np.interp(np.arange(len(Y)) / 3, np.arange(len(Xk)), S['s'])
    r = P['r_render'] * np.ones(len(Y))
    tip = np.clip(1 - np.minimum(sy, S['s'][-1] - sy) / 0.014, 0, 1)
    r = r + (P['r_render_knot'] * 0.8 - r) * np.sqrt(tip)
    T = [render.tube(Y, r)]
    for s0 in S['knots']:
        pts = np.array([[np.interp(s0 + d, S['s'], Xk[:, k]) for k in range(3)] for d in (-0.004, 0, 0.004)])
        axis = pts[2] - pts[0]; axis /= max(np.linalg.norm(axis), 1e-9)
        side = np.cross(axis, [0, 0, 1.0]); side /= max(np.linalg.norm(side), 1e-9)
        rk = P['r_render_knot']
        for off, tilt in ((-0.0022, 0.6), (0.0022, -0.6)):
            T.append(torus(pts[1] + axis * off, axis + side * tilt, rk * 0.55, rk * 0.47))
    bead = render.bead_mesh(Xk, S, uk, P['r_render_bead'], P['bead_half'])
    return np.concatenate(T), bead


def shadows(cam, tris, size):
    """soft shadow on the table: the objects pushed down along the light"""
    d = np.array([0.25, 0.18, -1.0])
    s = tris[..., 2:3] / -d[2]
    flat = tris + s * d
    flat[..., 2] = 0.0
    buf = render.Buffer(cam, 1, size=size)
    buf.draw(flat, np.zeros((len(flat), 3)), 1)
    m = (buf.ids > 0).astype(np.float32)
    k = 7 if cam.recorded else 7 * SS
    return cv2.GaussianBlur(m, (0, 0), k / 2.0)


def draw_frame(cam, background, scale, Xk, S, uk, R, p, P, bodies):
    body, bead = pretty_rope(Xk, S, uk, P)
    if cam.recorded:
        parts = [render.robot_triangles_split(R, p, b, 0.03) for b in bodies]
    else:
        parts = [render.robot_triangles(R, p, bodies=[b]) for b in bodies]
    rob = np.concatenate([a for a, _ in parts]); rcol = np.concatenate([c for _, c in parts])
    near = rob[rob[..., 2].mean(1) < 0.12]
    low = np.concatenate([body, bead, near]) if len(near) else np.concatenate([body, bead])
    sh = shadows(cam, low, (background.shape[1], background.shape[0]))
    bg = (background * (1 - 0.28 * sh[..., None])).astype(np.uint8)
    size = (background.shape[1], background.shape[0])
    big = cv2.resize(bg, (W * SS, H * SS), interpolation=cv2.INTER_LINEAR) if size != (W * SS, H * SS) else bg
    buf = render.Buffer(cam, scale, big)
    buf.draw(rob, rcol, render.ROBOT_ID)
    buf.draw(body, render.shade(body, ROPE_COLOUR, 0.45), render.ROPE_ID)
    buf.draw(bead, render.shade(bead, BEAD_COLOUR, 0.55), render.BEAD_ID)
    return cv2.resize(buf.image, (W, H), interpolation=cv2.INTER_AREA)


def render_videos(out, first, mask, obs, X, u, S, t, joints, gripper):
    P = simcore.PARAMS
    R, p = robot.poses(*robot.resample(t, joints, gripper, simcore.frame_times(t)))
    fps = int(round(1 / np.median(np.diff(t)))) if len(t) > 1 else 10
    plate = clean_plate(first, mask, obs, R[0], p[0])

    cam = render.Camera()
    w = writer(os.path.join(out, 'camera.mp4'), fps)
    for k in range(len(t)):
        img = draw_frame(cam, plate, SS, X[k], S, u[k], R[k], p[k], P, list(range(1, 7)))
        w.send(np.ascontiguousarray(img[:, :, ::-1]))
    w.close()

    # (table frame) seen from 70 degrees further round than the recorded camera and from much higher
    nv = look_at((0.09, -0.54, 0.62), (-0.01, 0.022, 0.135), 850.0, (10.0, 36.0))
    bg = novel_background(nv, plate)
    w = writer(os.path.join(out, 'novel.mp4'), fps)
    for k in range(len(t)):
        img = draw_frame(nv, bg, 1, X[k], S, u[k], R[k], p[k], P, list(range(0, 7)))
        w.send(np.ascontiguousarray(img[:, :, ::-1]))
    w.close()
