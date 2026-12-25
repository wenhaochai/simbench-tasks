"""Ray-cast videos of the simulated run: the recorded camera and a second viewpoint.

Static scene: the table and the curtain, textured with the first frame after the robot and block
are painted out. Moving things: the simulated block and a model of the robot.
"""
import numpy as np
import cv2
import imageio_ffmpeg

import calib as C
import geom

# colours, BGR 0..255
WHITE = (252, 255, 253)
SILVER = (222, 218, 205)
BLACK = (30, 28, 27)
KNOB = (170, 170, 165)
PADFACE = (170, 165, 160)

LIGHT = np.array([0.05, -0.45, 0.89])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


class Part:
    def __init__(self, solid, color, ambient=0.72, face_colors=None, shine=0.0):
        self.s, self.color = solid, np.array(color, float)
        self.ambient, self.shine = ambient, shine
        self.face_colors = None if face_colors is None else np.array(face_colors, float)


# ---------------------------------------------------------------- robot model
def _housing_outline():
    """Counter-clockwise outline (x, z) of the white gripper housing: a soft barrel."""
    right = [(0.41, 0.675), (0.49, 0.71), (0.525, 0.79), (0.545, 0.95), (0.54, 1.20), (0.505, 1.48),
             (0.455, 1.66), (0.39, 1.74)]
    return right + [(-x, z) for x, z in reversed(right)]


def _bar(a, b, half_y, half_w):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    length = np.linalg.norm(d)
    d = d / length
    u = np.cross([0, 1.0, 0], d)
    u /= np.linalg.norm(u)
    R = np.stack([u, [0, 1.0, 0], d], 1)
    return geom.box((half_w, half_y, length / 2), (a + b) / 2, R)


def gripper_parts(pos, R, half, z0, g):
    out = []
    at = lambda p: pos + R @ np.asarray(p, float)

    def rbox(half_size, centre, color, ambient=0.72):
        out.append(Part(geom.box(half_size, at(centre), R), color, ambient))

    def cyl(a, b, r, color, ambient=0.6, n=14):
        out.append(Part(geom.cylinder(at(a), at(b), r, n), color, ambient))

    # fingers: black carrier, pale pad face, linkage knobs
    for s in (-1, 1):
        rbox((0.05, C.PAD_HALF_DEPTH * 0.8, 0.27), (s * (half + 0.085), 0, z0 + 0.29), BLACK)
        rbox((0.018, C.PAD_HALF_DEPTH * 0.55, 0.22), (s * (half + 0.018), 0, z0 + 0.23), PADFACE, 0.8)
        k1 = (s * (g / 2 + 0.25), 0, 0.57 + 0.18 * g)
        k2 = (s * (g / 2 + 0.12), 0, 0.40 + 0.19 * g)
        for a, b, w in ((k1, k2, 0.07), (k1, (s * 0.30, 0, 0.66), 0.055), (k2, (s * 0.14, 0, 0.62), 0.055)):
            out.append(Part(_bar(at(a), at(b), 0.11, w), BLACK))
        for k in (k1, k2):
            cyl((k[0], -0.20, k[2]), (k[0], -0.02, k[2]), 0.045, KNOB, 0.75, 8)
    rbox((0.38, 0.21, 0.07), (0, 0, 0.66), BLACK)
    # white housing and its screws
    poly = _housing_outline()
    out.append(Part(geom.prism(poly, -0.25, 0.25, R @ [1, 0, 0], R @ [0, 0, 1], R @ [0, 1, 0], pos),
                    WHITE, 0.96))
    for a, h in ((0.41, 1.30), (0.41, 0.96), (0.334, 1.49)):
        for s in (-1, 1):
            cyl((s * a, -0.262, h), (s * a, -0.245, h), 0.022, (125, 125, 125), 0.9, 8)
    # flange adapter
    cyl((0, 0, 1.74), (0, 0, 1.79), 0.37, BLACK)
    out.append(Part(geom.cylinder(at((0, 0, 1.79)), at((0, 0, 2.36)), 0.39, 28), SILVER, 0.6, shine=75))
    cyl((0, 0, 2.02), (0, 0, 2.06), 0.396, (120, 118, 112), 0.6, 24)
    cyl((-0.56, -0.05, 1.93), (-0.36, -0.05, 1.93), 0.075, SILVER, 0.6, 8)
    cyl((-0.50, -0.05, 1.93), (-0.46, -0.05, 1.93), 0.11, SILVER, 0.6, 8)
    for s in (-1, 1):                                             # black side plates
        out.append(Part(_bar(at((s * (g / 2 + 0.27), 0.05, 0.60 + 0.18 * g)), at((s * 0.46, 0.05, 1.02)),
                             0.08, 0.055), BLACK))
    cyl((-0.80, 0.05, 0.78), (-0.52, 0.05, 1.18), 0.014, (120, 120, 112), 0.8, 6)
    return out


def arm_parts(tcp):
    """An xArm6-like arm that reaches the recorded tool position from a base at the origin."""
    out = []
    cyl = lambda a, b, r, col=WHITE, amb=0.9: out.append(Part(geom.cylinder(a, b, r, 24), col, amb))
    top = tcp + [0, 0, 2.36]
    wrist = tcp + [0, 0, 2.86]
    cyl(top, wrist + [0, 0, 0.18], 0.41)
    radial = np.array([tcp[0], tcp[1], 0.0])
    radial /= max(np.linalg.norm(radial), 1e-6)
    side = np.cross([0, 0, 1.0], radial)
    back = wrist - 0.78 * radial
    cyl(wrist + 0.40 * radial, back - 0.40 * radial, 0.40)
    base, shoulder = np.zeros(3), np.array([0, 0, 2.67])
    l1, l2 = 2.89, 3.51
    v = back - shoulder
    d = np.clip(np.linalg.norm(v), abs(l1 - l2) + 0.05, l1 + l2 - 0.05)
    v = v / max(np.linalg.norm(v), 1e-6)
    a = (d * d + l1 * l1 - l2 * l2) / (2 * d)
    up = np.array([0, 0, 1.0]) - v * v[2]
    up /= max(np.linalg.norm(up), 1e-6)
    elbow = shoulder + a * v + np.sqrt(max(l1 * l1 - a * a, 0)) * up
    cyl(back - 0.45 * side, back + 0.45 * side, 0.44)
    cyl(back, elbow, 0.40)
    cyl(elbow - 0.55 * side, elbow + 0.55 * side, 0.50)
    cyl(shoulder, elbow, 0.45)
    cyl(shoulder - 0.6 * side, shoulder + 0.6 * side, 0.55)
    cyl(base, shoulder, 0.60)
    return out


def block_part(state, colors, tcp):
    side, top = colors
    # the gripper right above the block keeps the overhead light off its top
    d = np.hypot(*(tcp[:2] - state['pos'][:2]))
    above = np.clip((0.35 - d) / 0.25, 0, 1) * np.clip((1.0 - (tcp[2] - state['pos'][2])) / 0.4, 0, 1)
    top = top * (1 - 0.45 * above) + side * 0.1 * above
    fc = [side] * 6 + [top, side]
    return Part(geom.hex_solid(state['pos'], state['R']), side, 0.85, face_colors=fc)


def robot_parts(motion, state, frame):
    pos, quat, g = motion.at(frame)
    _, z0 = geom.finger_offsets(g)
    grip = gripper_parts(pos, geom.quat2mat(quat), state['half'], z0, g)
    return grip + arm_parts(pos), len(grip)


# ---------------------------------------------------------------- ray casting of a set of parts
def trace(cam, parts, size_ss, ss):
    """Colour, depth and coverage of the parts on the supersampled grid."""
    n = size_ss
    depth = np.full((n, n), np.inf)
    color = np.zeros((n, n, 3))
    for p in parts:
        if np.any((p.s.verts - cam.c) @ cam.R[2] < 0.3):
            x0, y0, x1, y1 = 0, 0, cam.size, cam.size
        else:
            x0, y0, x1, y1 = geom.bbox_px(cam, p.s.verts)
        if x1 <= x0 or y1 <= y0:
            continue
        d = cam.rays(x0, y0, x1, y1, ss)
        t, face = p.s.cast(cam.c, d)
        t = t.reshape((y1 - y0) * ss, (x1 - x0) * ss)
        face = face.reshape(t.shape)
        sl = (slice(y0 * ss, y1 * ss), slice(x0 * ss, x1 * ss))
        win = depth[sl]
        near = t < win
        if not near.any():
            continue
        win[near] = t[near]
        normals = p.s.N[face[near]]
        shade = p.ambient + (1 - p.ambient) * 1.25 * np.clip(normals @ LIGHT, 0, 1)
        base = p.color if p.face_colors is None else p.face_colors[face[near]]
        lit = base * shade[:, None]
        if p.shine:
            half = LIGHT - cam.R[2]
            half = half / np.linalg.norm(half)
            flat = normals @ (half * [1, 1, 0]) / np.linalg.norm(half[:2])
            lit = lit + p.shine * np.clip(flat, 0, 1)[:, None] ** 6 - 0.25 * p.shine
        color[sl][near] = np.clip(lit, 0, 255)
    return color, depth


def occluded(o, d, parts):
    """Which of the rays (o[i], common direction d) hit a part."""
    hit = np.zeros(len(o), bool)
    for p in parts:
        lo, hi = p.s.verts.min(0), p.s.verts.max(0)
        t = (np.array([(lo[2] + hi[2]) / 2]) - o[:, 2:3]) / d[2]
        mid = o[:, :2] + t * d[:2]
        rad = np.linalg.norm(hi - lo) / 2 * 1.6
        cand = np.nonzero(~hit & (np.hypot(*(mid - (lo + hi)[:2] / 2).T) < rad))[0]
        if not len(cand):
            continue
        # per-ray origin: intersect in closed form
        den = p.s.N @ d
        num = p.s.D[None] - o[cand] @ p.s.N.T
        with np.errstate(divide='ignore', invalid='ignore'):
            tt = num / den
        tn = np.where(den < 0, tt, -np.inf).max(1)
        tf = np.where(den > 0, tt, np.inf).min(1)
        ok = (tn < tf) & (tf > 1e-3) & ~(((np.abs(den) < 1e-12) & (num < 0)).any(1))
        hit[cand[ok]] = True
    return hit


class Scene:
    def __init__(self, first, mask0, motion, state0):
        self.cam = geom.recorded_camera()
        self.colors = self._block_colors(first, mask0)
        self.plate = self._plate(first, mask0, motion, state0)

    @staticmethod
    def _block_colors(first, mask0):
        ys, xs = np.nonzero(mask0)
        px = first[mask0].astype(float)
        hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)[mask0]
        bright = hsv[:, 2] > 200
        top = px[bright & (hsv[:, 0] >= 9) & (hsv[:, 0] <= 26)]
        side = px[bright & ((hsv[:, 0] < 9) | (hsv[:, 0] > 165))]
        top = np.median(top, 0) if len(top) > 5 else np.array([80, 140, 252.0])
        side = np.median(side, 0) if len(side) > 5 else np.array([35, 60, 248.0])
        return side / 0.97, top / 1.08

    def _plate(self, first, mask0, motion, state0):
        cam = self.cam
        parts, n_grip = robot_parts(motion, state0, 0)
        _, depth = trace(cam, parts, cam.size * 2, 2)
        hole = cv2.resize(np.isfinite(depth).astype(np.float32), (cam.size, cam.size),
                          interpolation=cv2.INTER_AREA) > 0.05
        hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
        white = ((hsv[..., 2] > 170) & (hsv[..., 1] < 70)).astype(np.uint8)
        n, lab = cv2.connectedComponents(white)
        near = cv2.dilate(hole.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        for i in range(1, n):
            if (near & (lab == i)).sum() > 8:
                hole |= lab == i
        hole = cv2.dilate(hole.astype(np.uint8), np.ones((7, 7), np.uint8))
        block = cv2.dilate(mask0.astype(np.uint8), np.ones((7, 7), np.uint8))
        refl = np.zeros_like(block)
        ys, xs = np.nonzero(mask0)
        h = ys.max() - ys.min()
        refl[ys.max() - 3:ys.max() + int(1.7 * h), max(xs.min() - 5, 0):xs.max() + 6] = 1
        # plus any reddish pixel around there: the rest of the block's reflection
        reddish = ((hsv[..., 0] < 25) | (hsv[..., 0] > 160)) & (hsv[..., 1] > 60)
        around = np.zeros_like(block)
        around[max(ys.min() - 5, 0):ys.max() + int(2.5 * h), max(xs.min() - 9, 0):xs.max() + 10] = 1
        red = cv2.dilate((reddish & (around > 0)).astype(np.uint8), np.ones((5, 5), np.uint8))
        hole = (hole | block | refl | red).astype(np.uint8)
        plate = cv2.inpaint(first, hole, 5, cv2.INPAINT_TELEA)
        soft = cv2.GaussianBlur(plate, (0, 0), 2.0)
        noise = np.random.default_rng(0).normal(0, 1.2, plate.shape[:2])[..., None]
        plate = np.where(hole[..., None] > 0, np.clip(soft + noise, 0, 255), plate).astype(float)
        # remove the robot's own reflection at frame 0; it is added back where the robot is
        return np.clip(plate - self._robot_glow(cam, parts[:n_grip], motion.at(0)[0][2], cam.size), 0, 255)

    # ---- table effects
    def _table_points(self, cam, n):
        ss = n / cam.size
        u = (np.arange(n) + 0.5) / ss - 0.5
        U, V = np.meshgrid(u, u)
        d = np.stack([(U - cam.cxy) / cam.f, (V - cam.cxy) / cam.f, np.ones_like(U)], -1).reshape(-1, 3) @ cam.R
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (C.TABLE_Z - cam.c[2]) / d[:, 2]
        P = cam.c + t[:, None] * d
        on = (d[:, 2] < 0) & (P[:, 1] < C.WALL_Y)
        return d, P, on, t

    def _reflect(self, cam, parts, n):
        """Colour and coverage seen in the table mirror, on an n x n grid."""
        d, P, on, _ = self._table_points(cam, n)
        col = np.zeros((n * n, 3))
        cov = np.zeros(n * n)
        r = d * np.array([1, 1, -1.0])
        r /= np.linalg.norm(r, axis=1, keepdims=True)
        o = P
        depth = np.full(n * n, np.inf)
        for p in parts:
            lo, hi = p.s.verts.min(0), p.s.verts.max(0)
            c, rad = (lo + hi) / 2, np.linalg.norm(hi - lo) / 2
            w = c - o
            along = (w * r).sum(1)
            dist2 = (w * w).sum(1) - along ** 2
            idx = np.nonzero(on & (dist2 < rad * rad))[0]
            if not len(idx):
                continue
            den = r[idx] @ p.s.N.T
            num = p.s.D[None] - o[idx] @ p.s.N.T
            with np.errstate(divide='ignore', invalid='ignore'):
                tt = num / den
            tn = np.where(den < 0, tt, -np.inf).max(1)
            tf = np.where(den > 0, tt, np.inf).min(1)
            ok = (tn < tf) & (tn > 0) & (tn < depth[idx])
            sel = idx[ok]
            depth[sel] = tn[ok]
            col[sel] = p.color
            cov[sel] = 1
        return col.reshape(n, n, 3), cov.reshape(n, n)

    def _robot_glow(self, cam, parts, height, size):
        """Blurred glare of the white gripper in the glossy table; it fades as the gripper rises."""
        col, cov = self._reflect(cam, parts, 112)
        white = col * (col.mean(-1, keepdims=True) > 120)
        glow = cv2.GaussianBlur(white, (0, 0), 5.0) * (0.20 * np.exp(-max(height - 0.2, 0) / 0.9))
        return cv2.resize(glow, (size, size), interpolation=cv2.INTER_LINEAR)

    def _shadow(self, cam, parts, block, size):
        n = 112
        d, P, on, _ = self._table_points(cam, n)
        idx = np.nonzero(on)[0]
        sh = np.zeros(n * n)
        up = np.array([0.03, -0.30, 1.0])              # the overhead light sits a little in front
        sh[idx] = occluded(P[idx], up / np.linalg.norm(up), parts + [block])
        sh = cv2.GaussianBlur(sh.reshape(n, n), (0, 0), 2.6)
        return cv2.resize(sh, (size, size), interpolation=cv2.INTER_LINEAR)

    def _surfaces(self):
        """Textures for other viewpoints: an even table that keeps the tapes, and the curtain."""
        hsv = cv2.cvtColor(self.plate.astype(np.uint8), cv2.COLOR_BGR2HSV)
        tape = ((hsv[..., 0] > 80) & (hsv[..., 0] < 125) & (hsv[..., 1] > 45) & (hsv[..., 2] > 125)).astype(np.uint8)
        tape = cv2.morphologyEx(tape, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        outlines, _ = cv2.findContours(tape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(tape, outlines, -1, 1, -1)                # keep what a tape frame encloses
        rows = np.arange(C.IMG)[:, None] * np.ones(C.IMG)[None]
        _, P, on, _ = self._table_points(self.cam, C.IMG)
        on = on.reshape(C.IMG, C.IMG)
        other = cv2.dilate(tape, np.ones((7, 7), np.uint8)) == 0
        base = np.median(self.plate[on & other & (rows > 130)], 0)
        table = np.tile(base, (C.IMG, C.IMG, 1))
        soft = cv2.GaussianBlur(tape.astype(np.float32), (0, 0), 0.6)[..., None]
        table = table * (1 - soft) + self.plate * soft
        return table.astype(np.float32), base

    def background(self, cam):
        """The static scene seen from any camera, by projecting textures onto table and curtain."""
        if cam.size == C.IMG and np.allclose(cam.c, self.cam.c):
            return self.plate.copy()
        table, table_col = self._surfaces()
        u = np.arange(cam.size, dtype=float)
        U, V = np.meshgrid(u, u)
        d = np.stack([(U - cam.cxy) / cam.f, (V - cam.cxy) / cam.f, np.ones_like(U)], -1) @ cam.R
        with np.errstate(divide='ignore', invalid='ignore'):
            tt = (C.TABLE_Z - cam.c[2]) / d[..., 2]
            tw = (C.WALL_Y - cam.c[1]) / d[..., 1]
        tt = np.where(tt > 0, tt, np.inf)
        tw = np.where(tw > 0, tw, np.inf)
        t = np.minimum(tt, tw)
        P = cam.c + np.where(np.isfinite(t), t, 100.0)[..., None] * d
        uv = self.cam.project(P).astype(np.float32)
        mapx, mapy = uv[..., 0], uv[..., 1]
        on_table = cv2.remap(table, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                             borderValue=tuple(float(c) for c in table_col))
        # curtain: the upper part of the plate, mirrored outwards
        curtain = self.plate[:92].astype(np.float32)
        wx = P[..., 0].astype(np.float32)
        px = self.cam.project(np.stack([wx, np.full_like(wx, C.WALL_Y), np.full_like(wx, 1.6)], -1))[..., 0]
        py = self.cam.project(P)[..., 1]
        on_wall = cv2.remap(curtain, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT)
        return np.where((tt < tw)[..., None], on_table, on_wall).astype(float)

    def frame(self, cam, bg, motion, state, i, table_cache=None):
        n = cam.size
        recorded = cam.size == C.IMG and np.allclose(cam.c, self.cam.c)
        robot, n_grip = robot_parts(motion, state, i)
        if not recorded:
            for p in robot:
                p.ambient *= 0.84
        block = block_part(state, self.colors, motion.at(i)[0])
        img = bg.copy()
        _, P, on, _ = self._table_points(cam, n)
        table = cv2.GaussianBlur(on.reshape(n, n).astype(np.float32), (0, 0), 0.6)[..., None]
        sh = self._shadow(cam, robot[:n_grip], block, n)[..., None]
        img = img * (1 - 0.6 * sh * table)
        glow = self._robot_glow(cam, robot[:n_grip], motion.at(i)[0][2], n)
        img = img + glow * table * (1.0 if recorded else 0.45)
        col, cov = self._reflect(cam, [block], n)
        height = max(state['pos'][2] - C.BLOCK_H / 2 - C.TABLE_Z, 0.0)
        sigma = (0.9 + 2.5 * min(height, 1.0)) * n / C.IMG
        alpha = 0.20 * np.exp(-height / 0.5)
        col = cv2.GaussianBlur(col, (0, 0), sigma)
        cov = cv2.GaussianBlur(cov, (0, 0), sigma)[..., None]
        img = img * (1 - alpha * cov * table) + alpha * col * table
        ss = 3 if n <= C.IMG else 2
        col, depth = trace(cam, robot + [block], n * ss, ss)
        hit = np.isfinite(depth).astype(np.float32)
        a = cv2.resize(hit, (n, n), interpolation=cv2.INTER_AREA)[..., None]
        c = cv2.resize((col * hit[..., None]).astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
        img = img * (1 - a) + c
        return np.clip(cv2.GaussianBlur(img, (0, 0), 0.45), 0, 255).astype(np.uint8)


def novel_camera(size=448):
    target = np.array([3.4, -1.3, 0.9])
    azim, elev, dist = np.radians(29.0), np.radians(43.0), 10.5
    pos = target + dist * np.array([np.sin(azim) * np.cos(elev), -np.cos(azim) * np.cos(elev), np.sin(elev)])
    return geom.look_at(pos, target, 36.0, size)


def _write(path, frames, size, fps):
    w = imageio_ffmpeg.write_frames(path, (size, size), fps=fps, codec='libx264', macro_block_size=1,
                                    pix_fmt_in='rgb24', pix_fmt_out='yuv420p',
                                    output_params=['-crf', '18', '-threads', '1'])
    w.send(None)
    for f in frames:
        w.send(np.ascontiguousarray(f[..., ::-1]))
    w.close()


def render_videos(first, mask0, motion, traj, model, outdir, fps):
    scene = Scene(first, mask0, motion, traj[0])
    for name, cam in (('camera.mp4', geom.recorded_camera()), ('novel.mp4', novel_camera())):
        bg = scene.background(cam)
        frames = (scene.frame(cam, bg, motion, s, i) for i, s in enumerate(traj))
        _write(f'{outdir}/{name}', frames, cam.size, fps)
