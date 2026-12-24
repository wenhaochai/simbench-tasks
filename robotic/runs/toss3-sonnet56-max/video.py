"""Videos of the simulated scene, drawn with a small z-buffered ray caster (no OpenGL).

camera.mp4: the recorded camera. The still background (wall, table) is taken from the given first frame,
with robot and cubes painted out. novel.mp4: another viewpoint; table and wall textures are projected from
the same first frame onto a table plane and a wall plane."""
import numpy as np
import cv2
import imageio_ffmpeg
import model as M
import render as Rd
import perceive as Pc

LIGHT = np.array([-0.30, 0.18, 1.0])
LIGHT /= np.linalg.norm(LIGHT)
COLOURS = {M.RED: (132, 9, 13), M.BLUE: (10, 36, 92), M.BLACK: (13, 13, 14), M.SILVER: (150, 140, 120)}  # RGB
CUBE_RED = (146, 4, 2)
CUBE_BLACK = (17, 17, 18)
WALL_X = 0.42
SS = 2                                                   # super-sampling of the objects


class Camera:
    def __init__(self, Rm, pos, f, c, w, h, k1=0.0):
        self.R, self.pos, self.f, self.c, self.w, self.h, self.k1 = Rm, pos, f, np.asarray(c, float), w, h, k1
        # super-sampled pixel rays
        u, v = np.meshgrid((np.arange(w * SS) + 0.5) / SS - 0.5, (np.arange(h * SS) + 0.5) / SS - 0.5)
        d0 = (np.stack([u, v], -1) - self.c) / f
        d = d0.copy()
        for _ in range(8):
            d = d0 / (1 + k1 * (d * d).sum(-1, keepdims=True))
        self.rays = (np.concatenate([d, np.ones((h * SS, w * SS, 1))], -1) @ Rm).astype(np.float64)
        rays1 = self.rays[SS // 2::SS, SS // 2::SS]
        # table hit point of every output pixel
        with np.errstate(divide='ignore', invalid='ignore'):
            s = (M.TABLE_Z - pos[2]) / rays1[..., 2]
        self.table_s = np.where(s > 0, s, np.inf)
        hit_x = pos[0] + np.where(np.isfinite(self.table_s), self.table_s, 1e3) * rays1[..., 0]
        self.is_table = np.isfinite(self.table_s) & (hit_x < WALL_X)
        self.rays1 = rays1

    def project(self, X):
        return Rd.project(X, self.R, -self.R @ self.pos, self.f, self.c, self.k1)

    def depth_of(self, X):
        return (X - self.pos) @ self.R[2]


def recorded_camera():
    return Camera(Rd.CAM_R, Rd.CAM_POS, M.CAM_F, M.CAM_C, M.W, M.H, M.CAM_K1)


def novel_camera():
    target = np.array([-0.04, -0.33, 0.06])
    az, el, dist = np.radians(52), np.radians(31), 0.66
    pos = target + dist * np.array([-np.cos(el) * np.cos(az), -np.cos(el) * np.sin(az), np.sin(el)])
    fwd = (target - pos) / np.linalg.norm(target - pos)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    return Camera(np.stack([right, down, fwd]), pos, 640.0, (M.W / 2, M.H / 2), M.W, M.H)


def clean_background(img, erase, is_table):
    """Paint out `erase` with a smooth colour field fitted to the wall and to the table around it."""
    out = img.copy()
    rng = np.random.default_rng(0)
    v, u = np.mgrid[0:M.H, 0:M.W].astype(float)
    feat = np.stack([np.ones_like(u), u / 320 - 1, v / 240 - 1, (u / 320 - 1) ** 2,
                     (u / 320 - 1) * (v / 240 - 1), (v / 240 - 1) ** 2], -1)
    far = cv2.dilate(erase.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    n, lab = cv2.connectedComponents(erase.astype(np.uint8))
    for i in range(1, n):
        comp = lab == i
        border = comp[:, 0].any() or comp[:, -1].any()
        width = 121 if border else 41                     # holes at the image edge have neighbours on one side only
        ring = cv2.dilate(comp.astype(np.uint8), np.ones((width, width), np.uint8)).astype(bool) & ~far
        for region in (is_table, ~is_table):
            todo = comp & region
            if not todo.any():
                continue
            cand = np.flatnonzero((ring & region & (u > 2) & (u < M.W - 3)).ravel())
            if len(cand) < 60:
                cand = np.flatnonzero((~far & region & (u < 420) & (u > 2)).ravel())
            pick = rng.choice(cand, min(len(cand), 4000), replace=False)
            A, y = feat.reshape(-1, 6)[pick], img.reshape(-1, 3)[pick].astype(float)
            terms = [0, 1, 2, 5] if border else [0, 1, 2]                # no terms that run away past the edge
            use = np.ones(len(A), bool)
            for _ in range(4):
                coef = np.linalg.lstsq(A[use][:, terms], y[use], rcond=None)[0]
                res = np.abs(A[:, terms] @ coef - y).max(1)
                use = res < max(6.0, np.percentile(res, 75))
            pred = feat[todo][:, terms] @ coef + rng.normal(0, 0.8, (todo.sum(), 1))
            out[todo] = np.clip(pred, 0, 255).astype(np.uint8)
    soft = cv2.GaussianBlur(out, (0, 0), 2.0)
    seam = cv2.dilate(erase.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    out[seam] = soft[seam]
    return out


def background_plate(img, mask_cube, black_mask, joints0, gripper0, is_table):
    sil = Pc.robot_silhouette(M.pieces(), joints0, float(M.jaw_angle(gripper0)))
    k = lambda n: np.ones((n, n), np.uint8)
    erase = cv2.dilate(sil.astype(np.uint8), k(17))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    robotish = ((hsv[..., 1] > 100) | (hsv[..., 2] < 80)).astype(np.uint8)        # cable, edges of the printed parts
    n, lab, stats, _ = cv2.connectedComponentsWithStats(robotish)
    small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < 40)                       # keep the screw holes of the table
    robotish[np.isin(lab, small)] = 0
    near = cv2.dilate(sil.astype(np.uint8), k(81))
    erase |= cv2.dilate(robotish & near, k(9))
    # if the log's first pose does not match the picture, still remove the arm: large strongly red or blue areas
    h, sat, val = cv2.split(hsv)
    paint = ((sat > 140) & (val > 45) & ((h < 10) | (h > 170) | ((h > 100) & (h < 135)))).astype(np.uint8)
    paint[cv2.dilate(mask_cube.astype(np.uint8), k(15)) > 0] = 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(paint)
    large = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= 150)
    found = np.isin(lab, large[large > 0]).astype(np.uint8)
    erase |= cv2.dilate(found | (robotish & cv2.dilate(found, k(41))), k(9))      # plus dark motors next to them
    bgr = img.astype(int)
    for m, is_red in ((mask_cube, True), (black_mask, False)):
        if m is None:
            continue
        ys = np.nonzero(m)[0]
        down = int(0.8 * (ys.max() - ys.min()))                                   # the mirror image below a cube
        shifted = np.zeros_like(erase)
        shifted[down:] = m[:M.H - down]
        shifted = cv2.dilate(shifted, k(7))
        body = cv2.dilate(m.astype(np.uint8), k(9))
        ring = (cv2.dilate(shifted, k(31)) > 0) & (shifted == 0) & (body == 0) & is_table
        if is_red:
            tint = bgr[..., 2] - bgr[..., 1]                                      # reflection: redder than the table
            odd = (tint > np.median(tint[ring]) + 8) if ring.any() else shifted > 0
        else:
            val = hsv[..., 2].astype(int)                                         # reflection: darker than the table
            odd = (val < np.median(val[ring]) - 8) if ring.any() else shifted > 0
        odd = cv2.morphologyEx(odd.astype(np.uint8), cv2.MORPH_OPEN, k(5))       # holes are smaller than this
        erase |= body | (shifted & cv2.dilate(odd, k(5)))
    return clean_background(img, erase.astype(bool), is_table)


def novel_background(plate, cam, src):
    """Project the plate onto the table and wall planes and view them from `cam`."""
    rays = cam.rays1
    s = np.where(cam.is_table, np.where(np.isfinite(cam.table_s), cam.table_s, 0), 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        sw = (WALL_X - cam.pos[0]) / rays[..., 0]
    wall = ~cam.is_table & (sw > 0)
    s = np.where(wall, sw, s)
    X = cam.pos + s[..., None] * rays
    X[~cam.is_table & ~wall] = [WALL_X, 0, 0.5]
    uv = src.project(X.reshape(-1, 3)).reshape(M.H, M.W, 2).astype(np.float32)
    front = src.depth_of(X) > 0.05
    inside = front & (uv[..., 0] >= 1) & (uv[..., 0] <= M.W - 2) & (uv[..., 1] >= 1) & (uv[..., 1] <= M.H - 2)
    warped = cv2.remap(plate, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    table_col = np.median(plate[340:470, 150:620].reshape(-1, 3), 0)
    wall_col = np.median(plate[40:260, 150:620].reshape(-1, 3), 0)
    rng = np.random.default_rng(0)
    base = np.where(cam.is_table[..., None], table_col, wall_col) + rng.normal(0, 1.5, (M.H, M.W, 1))
    # soft transition to flat colour where the recorded camera saw nothing
    du = np.minimum(uv[..., 0], M.W - 1 - uv[..., 0])
    dv = np.minimum(uv[..., 1], M.H - 1 - uv[..., 1])
    alpha = np.clip(np.minimum(du, dv) / 45.0, 0, 1) * inside
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (9, 9), 0)[..., None]
    out = alpha * warped + (1 - alpha) * base
    return np.clip(out, 0, 255).astype(np.uint8)


class Painter:
    def __init__(self, cam):
        self.cam = cam

    def draw(self, objects, zbuf, col, alpha_buf, weights=None):
        cam = self.cam
        for n, (piece, R, t, colour) in enumerate(objects):
            w = piece.v @ R.T + t
            if cam.depth_of(w).min() < 0.03:
                continue
            uv = cam.project(w)
            x0, y0 = np.floor(uv.min(0) * SS).astype(int) - 2
            x1, y1 = np.ceil(uv.max(0) * SS).astype(int) + 3
            x0, y0 = max(x0, 0), max(y0, 0)
            x1, y1 = min(x1, M.W * SS), min(y1, M.H * SS)
            if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) > 4 * 250000:
                continue
            depth, face = Rd.cast(piece.planes, R, t, cam.pos, cam.rays[y0:y1, x0:x1])
            zb = zbuf[y0:y1, x0:x1]
            upd = depth < zb
            if not upd.any():
                continue
            normals = piece.planes[:, :3] @ R.T
            view = cam.pos - t
            view = view / np.linalg.norm(view)
            half = LIGHT + view
            half /= np.linalg.norm(half)
            diff = 0.74 + 0.38 * np.clip(normals @ LIGHT, -0.25, 1)
            spec = 14.0 * np.clip(normals @ half, 0, 1) ** 30
            shade = np.clip(np.asarray(colour, float)[None] * diff[:, None] + spec[:, None], 0, 255)
            zb[upd] = depth[upd]
            col[y0:y1, x0:x1][upd] = shade[face[upd]]
            alpha_buf[y0:y1, x0:x1][upd] = 1.0 if weights is None else weights[n]

    def shadow(self, objects):
        cam = self.cam
        mask = np.zeros((M.H, M.W), np.float32)
        for piece, R, t, _ in objects:
            w = piece.v @ R.T + t
            h = np.clip(w[:, 2] - M.TABLE_Z, 0, None)
            flat = w - LIGHT * (h / LIGHT[2])[:, None]
            flat[:, 2] = M.TABLE_Z
            if cam.depth_of(flat).min() < 0.03:
                continue
            uv = np.clip(cam.project(flat), -3000, 3000)
            hull = Pc._hull(uv)
            one = np.zeros((M.H, M.W), np.uint8)
            cv2.fillConvexPoly(one, np.round(hull).astype(np.int32), 1)
            strength = 0.34 * float(np.clip(1.0 - h.mean() / 0.22, 0.25, 1))
            np.maximum(mask, one.astype(np.float32) * strength, out=mask)
        mask = cv2.GaussianBlur(mask, (0, 0), 4)
        return mask * cam.is_table

    def frame(self, background, objects, cubes):
        """background (H,W,3) BGR; objects and cubes = [(piece, R, t, rgb)]."""
        cam = self.cam
        bg = background.astype(np.float32)
        # faint mirror image in the glossy table
        Mz = np.diag([1.0, 1.0, -1.0])
        zbuf = np.full((M.H * SS, M.W * SS), np.inf)
        col = np.zeros((M.H * SS, M.W * SS, 3), np.float32)
        a = np.zeros((M.H * SS, M.W * SS), np.float32)
        mirrored, weights = [], []
        for piece, R, t, colour in cubes:
            mp = M.Piece(piece.link, piece.v * [1, 1, -1], colour)
            tm = Mz @ t + [0, 0, 2 * M.TABLE_Z]
            mirrored.append((mp, Mz @ R @ Mz, tm, colour))
            weights.append(float(np.exp(-max(t[2] - M.TABLE_Z - 0.016, 0) / 0.025)))
        self.draw(mirrored, zbuf, col, a, weights)      # fades as the cube leaves the table
        if a.any():
            am = cv2.resize(a, (M.W, M.H), interpolation=cv2.INTER_AREA)
            cm = cv2.resize(col * a[..., None], (M.W, M.H), interpolation=cv2.INTER_AREA)[..., ::-1]
            am = cv2.GaussianBlur(am, (0, 0), 1.5)
            cm = cv2.GaussianBlur(cm, (0, 0), 1.5)
            w = (0.12 * am * cam.is_table)[..., None]
            bg = bg * (1 - w) + 0.12 * cm * cam.is_table[..., None]
        bg *= (1 - self.shadow(objects + cubes))[..., None]
        zbuf.fill(np.inf)
        col.fill(0)
        a.fill(0)
        self.draw(objects + cubes, zbuf, col, a)
        am = cv2.resize(a, (M.W, M.H), interpolation=cv2.INTER_AREA)[..., None]
        cm = cv2.resize(col, (M.W, M.H), interpolation=cv2.INTER_AREA)[..., ::-1]   # premultiplied, BGR
        out = bg * (1 - am) + cm
        return np.clip(out, 0, 255).astype(np.uint8)


def cable_points(T):
    """The servo cable that loops in front of the wrist."""
    def at(link, p):
        return T[link][:3, :3] @ p + T[link][:3, 3]
    p0 = at(4, np.array([-0.015, -0.383, 0.108]))
    p1 = at(4, np.array([-0.015, -0.412, 0.145]))
    p2 = at(5, np.array([-0.015, -0.445, 0.135]))
    p3 = at(5, np.array([-0.017, -0.404, 0.112]))
    s = np.linspace(0, 1, 24)[:, None]
    return (1 - s) ** 3 * p0 + 3 * (1 - s) ** 2 * s * p1 + 3 * (1 - s) * s ** 2 * p2 + s ** 3 * p3


def scene_objects(robot, T, th, red, black, cubes_pieces):
    objs = [(p, *M.piece_pose(p, T, th), COLOURS[p.colour]) for p in robot]
    cubes = [(cubes_pieces[0], Rd.quat2mat(red[3:]), red[:3], CUBE_RED)]
    if black is not None:
        cubes.append((cubes_pieces[1], Rd.quat2mat(black[3:]), black[:3], CUBE_BLACK))
    return objs, cubes


def write_videos(out_dir, sim, t, img, mask_cube, black_mask, joints0, gripper0):
    cam = recorded_camera()
    plate = background_plate(img, mask_cube, black_mask, joints0, gripper0, cam.is_table)
    cam2 = novel_camera()
    views = [(f'{out_dir}/camera.mp4', Painter(cam), plate),
             (f'{out_dir}/novel.mp4', Painter(cam2), novel_background(plate, cam2, cam))]
    robot = M.pieces()
    cube_pieces = (M.cube_piece(M.RED_SIZE), M.cube_piece(M.BLACK_SIZE, M.BLACK))
    q, g = sim['traj'](t)
    T = M.fk(q)
    fps = 30.0
    for path, painter, bg in views:
        writer = imageio_ffmpeg.write_frames(path, (M.W, M.H), fps=fps, codec='libx264', pix_fmt_in='bgr24',
                                             quality=None, macro_block_size=1,
                                             output_params=['-crf', '19', '-preset', 'veryfast', '-threads', '1'])
        writer.send(None)
        for i in range(len(t)):
            Ti = [a[i] for a in T]
            black = None if sim['black'] is None else sim['black'][i]
            objs, cubes = scene_objects(robot, Ti, float(sim['jaw'][i]), sim['cube'][i], black, cube_pieces)
            frame = painter.frame(bg, objs, cubes)
            pts = cable_points(Ti)
            if painter.cam.depth_of(pts).min() > 0.05:
                uv = np.clip(painter.cam.project(pts), -2000, 2000)
                pl = np.round(uv * 8).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(frame, [pl], False, (32, 14, 52), 2, cv2.LINE_AA, 3)
                cv2.polylines(frame, [pl], False, (90, 75, 125), 1, cv2.LINE_AA, 3)
            writer.send(np.ascontiguousarray(frame))
        writer.close()
