"""camera.mp4 (the recorded viewpoint) and novel.mp4 (a different viewpoint) of one simulation run.

Camera view: the static scene is taken from the first frame (mug and arm painted out); robot, mug and pegs are
rendered in 3D on top, with depth tests against the 3D tree and soft shadows on the table.
Novel view: everything is rendered in 3D; the table is textured by back-projecting the first frame."""
import os
import numpy as np
import cv2
import imageio_ffmpeg
from scipy.spatial.transform import Rotation

from camera import raster, look_at, W, H
import meshes
import physics
from perception import CAM, pose_matrix
from render import xform, gripper_world

SS = 2  # supersampling
LIGHT = np.array([-0.25, -0.35, 0.90])
LIGHT = LIGHT / np.linalg.norm(LIGHT)

# colours (BGR) and gloss
MATERIAL = {'metal': ((184, 188, 192), 0.9), 'black': ((50, 53, 56), 0.45), 'white': ((228, 232, 233), 0.15),
            'orange': ((30, 122, 232), 0.15), 'grey': ((162, 166, 168), 0.45), 'cap': ((226, 208, 172), 0.45), 'screw': ((215, 218, 220), 0.6),
            'green_plug': ((95, 150, 60), 0.2), 'cable': ((62, 62, 64), 0.1),
            'mug': ((92, 200, 148), 0.25), 'wood': ((128, 192, 232), 0.1), 'peg': ((160, 212, 240), 0.1)}


class Scene:
    """Triangles with a colour each."""

    def __init__(self):
        self.parts = []

    def add(self, material, V, F, colour=None):
        col, gloss = MATERIAL[material]
        # ambient and diffuse share: the mug is translucent and therefore evenly lit
        amb, dif = (0.82, 0.24) if material == 'mug' else (0.56, 0.50)
        self.parts.append((V, F, np.array(colour if colour is not None else col, float), (gloss, amb, dif)))

    def render(self, cam, ss=SS):
        """-> colour (h*ss, w*ss, 3) float, depth (inf where empty)."""
        V, F, C, G, n = [], [], [], [], 0
        for v, f, col, light in self.parts:
            V.append(v)
            F.append(f + n)
            C.append(np.repeat(col[None], len(f), 0))
            G.append(np.repeat(np.array(light)[None], len(f), 0))
            n += len(v)
        V, F, C, G = np.concatenate(V), np.concatenate(F), np.concatenate(C), np.concatenate(G)
        Xc = cam.to_cam(V)
        uv = cam.project_cam(Xc) * ss
        ids, depth = raster(uv[F], Xc[F][:, :, 2], cam.w * ss, cam.h * ss)
        tri = V[F]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        view = cam.pos - tri.mean(1)
        view /= np.linalg.norm(view, axis=1, keepdims=True)
        nrm[(nrm * view).sum(1) < 0] *= -1  # two sided
        diff = np.clip(nrm @ LIGHT, 0, 1)
        half = view + LIGHT
        half /= np.linalg.norm(half, axis=1, keepdims=True)
        spec = np.clip((nrm * half).sum(1), 0, 1) ** 24
        shade = np.clip(C * (G[:, 1] + G[:, 2] * diff)[:, None] + (160 * G[:, 0] * spec)[:, None], 0, 255)
        img = np.zeros((cam.h * ss, cam.w * ss, 3), np.float32)
        hit = ids >= 0
        img[hit] = shade[ids[hit]]
        return img, depth


def tree_world(tree, T, peg_q):
    """(name, (V, F)) of the tree; the pegs are bent by their hinge angles (4, 2)."""
    out = []
    for name, (V, F) in meshes.tree_parts(tree):
        if name.startswith('peg'):
            k = int(name[3:])
            a0, a1 = meshes.tree_pegs(tree)[k]
            d = (a1 - a0) / np.linalg.norm(a1 - a0)
            side = np.cross(d, [0, 0, 1.0])
            side /= np.linalg.norm(side)
            up = np.cross(side, d)
            R = Rotation.from_rotvec(side * peg_q[k][0]).as_matrix() @ Rotation.from_rotvec(up * peg_q[k][1]).as_matrix()
            V = (V - a0) @ R.T + a0
        out.append((name, (xform(V, T), F)))
    return out


def robot_world(mot, t_robot, hand, opening):
    frames = physics.fk_all(mot.joints(t_robot))
    parts = meshes.arm_parts(frames) + gripper_world(hand, opening)
    # screw heads on the side of the gripper
    for x in (-0.062, -0.043, -0.023, -0.003, 0.017):
        V, F = meshes.cylinder((x, -0.025, 0.070), (x, -0.0262, 0.070), 0.0026, n=8)
        parts.append(('screw', (xform(V, hand), F)))
    # dark seam between the wrist and the flange ring of the gripper
    V, F = meshes.cylinder((0, 0, -0.004), (0, 0, 0.0005), 0.0447, n=20)
    parts.append(('black', (xform(V, hand), F)))
    # the two air plugs on the end face of the gripper and their hoses, which sag up to the first wrist joint
    for k, y in enumerate((-0.016, -0.001)):
        V, F = meshes.cylinder((0.082, y, 0.040), (0.082, y, 0.012), 0.0065, n=8)
        parts.append(('green_plug', (xform(V, hand), F)))
        p0 = xform(np.array([[0.082, y, 0.012]]), hand)[0]
        p1 = xform(np.array([[0.090 + 0.025 * k, y, -0.075]]), hand)[0]
        p3 = frames[3][:3, 3] - 0.030 * frames[3][:3, 2] + 0.035 * hand[:3, 0]
        p2 = p3 + (0.035 + 0.025 * k) * hand[:3, 0] + np.array([0, 0, -0.035])
        pts = [(1 - s) ** 3 * p0 + 3 * s * (1 - s) ** 2 * p1 + 3 * s * s * (1 - s) * p2 + s ** 3 * p3
               for s in np.linspace(0, 1, 16)]
        for a, b in zip(pts[:-1], pts[1:]):
            if np.linalg.norm(b - a) > 1e-4:
                parts.append(('cable', meshes.cylinder(a, b, 0.0028, n=6)))
    return parts


def clean_plate(first, mask, robot_parts0, table_z):
    """First frame without the mug (and without the moving part of the arm)."""
    hole = cv2.dilate((mask > 0).astype(np.uint8), np.ones((9, 9), np.uint8))
    # the mug's contact shadow and its green reflection on the mat
    near = cv2.dilate(hole, np.ones((21, 21), np.uint8))
    near = np.maximum(near, np.roll(near, 8, axis=0))
    hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
    green = ((hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 40)).astype(np.uint8)
    hole = np.maximum(hole, cv2.dilate(green & near, np.ones((5, 5), np.uint8)))
    hole = np.maximum(hole, np.roll(hole, 4, axis=0))
    mug_hole = hole.copy()
    s = Scene()
    for name, (V, F) in robot_parts0:
        if name != 'metal' or V[:, 2].min() > 0.1:
            s.add(name, V, F)
    if s.parts:
        _, depth = s.render(CAM, 1)
        arm = np.isfinite(depth).astype(np.uint8)
        hole = np.maximum(hole, cv2.dilate(arm, np.ones((5, 5), np.uint8)))
    out = cv2.inpaint(first, hole, 5, cv2.INPAINT_TELEA)
    # give the painted area the grain of the mat again
    rng = np.random.default_rng(1)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.0) * 9
    soft = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.0)
    out = np.clip(out + (grain * soft)[..., None], 0, 255)
    return patch_mat(out.astype(np.uint8), first, mug_hole, hole, table_z), hole


def patch_mat(plate, first, mug_hole, hole, table_z):
    """Where the mug stood: the brightness of the clean mat around it, with the tread pattern of the mat."""
    area = cv2.dilate(mug_hole, np.ones((13, 13), np.uint8))
    area = np.maximum(area, np.roll(area, 6, axis=0))  # contact shadow and reflection below the mug
    grey = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)[..., 1] < 60
    valid = (grey & (area == 0) & (hole == 0)).astype(np.float32)
    weight = cv2.GaussianBlur(valid, (0, 0), 14.0)
    low = cv2.GaussianBlur(first.astype(np.float32) * valid[..., None], (0, 0), 14.0) / np.maximum(weight, 1e-6)[..., None]
    v, u = np.nonzero(cv2.dilate(area, np.ones((7, 7), np.uint8)))
    if not len(u):
        return plate
    d = CAM.rays(np.stack([u + 0.5, v + 0.5], 1))
    P = CAM.pos + ((table_z - CAM.pos[2]) / d[:, 2])[:, None] * d
    fill = plate.astype(np.float32)
    fill[v, u] = low[v, u] + mat_pattern(plate, table_z, P)
    alpha = cv2.GaussianBlur(area.astype(np.float32), (0, 0), 2.5) * np.clip(weight / 0.05, 0, 1)
    return np.clip(plate + alpha[..., None] * (fill - plate), 0, 255).astype(np.uint8)


def flat_plate(plate, tree_parts_world, arm_parts_world):
    """The plate without the things that stand on the table, for use as a texture of the table plane."""
    s = Scene()
    for name, (V, F) in tree_parts_world:
        s.add('wood', V, F)
    for name, (V, F) in arm_parts_world:
        s.add(name, V, F)
    _, depth = s.render(CAM, 1)
    hole = cv2.dilate(np.isfinite(depth).astype(np.uint8), np.ones((11, 11), np.uint8))
    out = cv2.inpaint(plate, hole, 7, cv2.INPAINT_TELEA)
    rng = np.random.default_rng(2)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.2) * 14
    soft = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.5)
    return np.clip(out + (grain * soft)[..., None], 0, 255).astype(np.uint8)


def shadow_map(parts, table_z, cam, ss=1):
    """Soft shadow (0..1) of the parts on the table, seen by cam."""
    V, F = meshes.merge([vf for _, vf in parts])
    k = (V[:, 2] - table_z) / LIGHT[2]
    P = V - np.maximum(k, 0)[:, None] * LIGHT
    P[:, 2] = table_z
    Xc = cam.to_cam(P)
    uv = cam.project_cam(Xc) * ss
    ids, _ = raster(uv[F], Xc[F][:, :, 2], cam.w * ss, cam.h * ss)
    m = (ids >= 0).astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), 6.0 * ss)


def mat_pattern(plate, table_z, P, size=0.24, step=0.002):
    """The tread pattern of a clean patch of the mat, repeated (mirrored) to the table points P."""
    n = int(size / step)
    X, Y = np.meshgrid(-0.98 + np.arange(n) * step, -0.50 + np.arange(n) * step)
    uv = (CAM.project(np.stack([X, Y, np.full_like(X, table_z)], -1).reshape(-1, 3)) - 0.5).astype(np.float32)
    patch = cv2.remap(plate, uv[:, 0].reshape(n, n), uv[:, 1].reshape(n, n), cv2.INTER_LINEAR).astype(np.float32)
    patch = np.clip(patch - cv2.GaussianBlur(patch, (0, 0), 6.0), -11, 11)
    q = np.abs((P[:, :2] / size) % 2 - 1)  # triangle wave: mirrored tiles
    m = (q * (n - 1)).astype(np.float32)
    rows = 4096
    pad = -len(m) % rows
    m = np.concatenate([m, np.zeros((pad, 2), np.float32)]).reshape(rows, -1, 2)
    out = cv2.remap(patch, m[..., 0], m[..., 1], cv2.INTER_LINEAR)
    return out.reshape(-1, 3)[:len(P)]


def mat_gradient(plate, table_z):
    """Colour of the mat as a linear function of the position on the table: (coefficients, lowest, highest)."""
    region = np.zeros((H, W), np.uint8)
    cv2.fillPoly(region, [np.array([[15, 150], [355, 15], [520, 90], [330, 335], [15, 345]], np.int32)], 1)
    grey = cv2.cvtColor(plate, cv2.COLOR_BGR2HSV)[..., 1] < 60
    v, u = np.nonzero((region > 0) & grey)
    v, u = v[::7], u[::7]
    d = CAM.rays(np.stack([u + 0.5, v + 0.5], 1))
    P = (CAM.pos + ((table_z - CAM.pos[2]) / d[:, 2])[:, None] * d)[:, :2]
    A, c = np.c_[np.ones(len(P)), P], plate[v, u].astype(float)
    keep = np.ones(len(P), bool)
    for _ in range(3):
        coef = np.linalg.lstsq(A[keep], c[keep], rcond=None)[0]
        r = np.abs(A @ coef - c).sum(1)
        keep = r < 2 * np.median(r)
    return coef, P.min(0), P.max(0)


def table_texture(cam, plate, table_z, ss=SS):
    """The table (and what stands around it) seen from a new viewpoint."""
    w, h = cam.w * ss, cam.h * ss
    u, v = np.meshgrid((np.arange(w) + 0.5) / ss, (np.arange(h) + 0.5) / ss)
    d = cam.rays(np.stack([u.ravel(), v.ravel()], 1))
    s = (table_z - cam.pos[2]) / np.where(np.abs(d[:, 2]) < 1e-9, -1e-9, d[:, 2])
    P = cam.pos + s[:, None] * d
    uv = CAM.project(P).astype(np.float32) - 0.5
    src = cv2.remap(plate, uv[:, 0].reshape(h, w), uv[:, 1].reshape(h, w), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    # region of the first frame that shows the table surface (mat and base plate)
    poly = np.array([[0, 140], [368, -5], [640, 45], [640, 128], [352, 359], [0, 359]], float)
    region = np.zeros((H, W), np.uint8)
    cv2.fillPoly(region, [poly.astype(np.int32)], 255)
    region = cv2.erode(region, np.ones((5, 5), np.uint8))
    region[:, :10] = region[:, -10:] = region[-10:] = 0  # fade out before the border of the frame
    region = cv2.GaussianBlur(region, (0, 0), 5.0)
    a = cv2.remap(region, uv[:, 0].reshape(h, w), uv[:, 1].reshape(h, w), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT).astype(np.float32)[..., None] / 255.0
    # beyond what the first frame shows: the mat with the same lighting gradient, the edge rail, the room
    coef, lo, hi = mat_gradient(plate, table_z)
    Q = np.clip(P[:, :2], lo, hi)
    rng = np.random.default_rng(0)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.0 * ss)[..., None]
    floor = (np.c_[np.ones(len(Q)), Q] @ coef).reshape(h, w, 3).astype(np.float32) + 3 * grain
    floor = floor + mat_pattern(plate, table_z, P).reshape(h, w, 3)
    edge = (0.346 - 0.158 * (P[:, 0] + 1.223)).reshape(h, w)[..., None]  # far edge of the mat
    X, Y = P[:, 0].reshape(h, w)[..., None], P[:, 1].reshape(h, w)[..., None]
    room = np.array([186, 190, 192], np.float32)
    floor = np.where(Y > edge, np.where(Y < edge + 0.055, np.array([96, 82, 72], np.float32), room), floor)
    near = -0.638 - 0.063 * (X + 0.855)  # near edge of the mat, with the same kind of rail
    floor = np.where(Y < near, np.where(Y > near - 0.045, np.array([128, 92, 62], np.float32), room), floor)
    floor = np.where((X > -1.45) & (X < 0.3), floor, room)
    out = a * src + (1 - a) * floor
    sky = ((d[:, 2] >= -1e-3) | (s > 6)).reshape(h, w)[..., None]
    return np.where(sky, np.array([205, 208, 210], np.float32), out)


class Writer:
    def __init__(self, path, size=(W, H), fps=10):
        self.g = imageio_ffmpeg.write_frames(path, size, fps=fps, codec='libx264', pix_fmt_in='bgr24',
                                             pix_fmt_out='yuv420p', macro_block_size=1,
                                             output_params=['-crf', '18', '-preset', 'veryfast', '-threads', '1'])
        self.g.send(None)

    def add(self, bgr):
        self.g.send(np.ascontiguousarray(bgr, np.uint8).tobytes())

    def close(self):
        self.g.close()


def downsample(img):
    return cv2.resize(img, (img.shape[1] // SS, img.shape[0] // SS), interpolation=cv2.INTER_AREA)


def render_videos(dst, first, mask, robot, tree_pose, mug, tree, table_z, mug_T, opening, hand_T, peg_q):
    mot = physics.Motion(robot)
    delay = physics.PHYS['delay']
    Tt = pose_matrix(*tree_pose, z=table_z)
    mv, mf = meshes.mug_mesh(mug, n=48)

    mug_colour = np.median(first[mask > 0].reshape(-1, 3), axis=0) * 1.12
    parts0 = robot_world(mot, 0.0, hand_T[0], opening[0])
    plate, _ = clean_plate(first, mask, parts0, table_z)
    plate_f = plate.astype(np.float32)

    # from the other side of the peg that the real camera sees, about 70 degrees to the right of it
    target = np.array([-0.52, -0.27, 0.17])
    novel = look_at([-0.01, -1.16, 0.74], target, f=610.0)
    arm0 = [p for p in parts0 if p[0] in ('metal', 'grey', 'cap')]
    table_novel = table_texture(novel, flat_plate(plate, tree_world(tree, Tt, np.zeros((4, 2))), arm0), table_z)

    cam_out = Writer(os.path.join(dst, 'camera.mp4'))
    nov_out = Writer(os.path.join(dst, 'novel.mp4'))
    for i in range(len(mug_T)):
        t_robot = max(mot.t[i] - delay, 0.0)
        rob = robot_world(mot, t_robot, hand_T[i], opening[i])
        mug_w = (xform(mv, mug_T[i]), mf)
        tw = tree_world(tree, Tt, peg_q[i])

        # ---- recorded viewpoint
        dyn = Scene()
        for name, (V, F) in rob:
            dyn.add(name, V, F)
        dyn.add('mug', *mug_w, colour=mug_colour)
        col, depth = dyn.render(CAM)
        occ = Scene()
        for name, (V, F) in tw:
            occ.add('wood', V, F)
        _, tdepth = occ.render(CAM)
        # bent pegs are drawn, unbent ones are already in the plate
        bent = [k for k in range(4) if np.abs(peg_q[i][k]).max() > 0.035]
        if bent:
            pg = Scene()
            for name, (V, F) in tw:
                if name in [f'peg{k}' for k in bent]:
                    pg.add('peg', V, F)
            pcol, pdepth = pg.render(CAM)
            front = np.isfinite(pdepth) & (pdepth < depth)
        sh = shadow_map(rob + [('mug', mug_w)], table_z, CAM)
        bg = plate_f * (1 - 0.22 * sh[..., None])
        bg = cv2.resize(bg, (W * SS, H * SS), interpolation=cv2.INTER_LINEAR)
        visible = np.isfinite(depth) & (depth < tdepth + 0.001)
        frame = np.where(visible[..., None], col, bg)
        if bent:
            show = front & (np.isfinite(depth) | (pdepth <= tdepth + 0.001))
            frame = np.where(show[..., None], pcol, frame)
        cam_out.add(np.clip(downsample(frame), 0, 255))

        # ---- novel viewpoint
        s = Scene()
        for name, (V, F) in rob:
            s.add(name, V, F)
        s.add('mug', *mug_w, colour=mug_colour)
        for name, (V, F) in tw:
            s.add('peg' if name.startswith('peg') else 'wood', V, F)
        col, depth = s.render(novel)
        sh = shadow_map(rob + [('mug', mug_w)] + tw, table_z, novel)
        sh = cv2.resize(sh, (W * SS, H * SS), interpolation=cv2.INTER_LINEAR)
        bg = table_novel * (1 - 0.28 * sh[..., None])
        frame = np.where(np.isfinite(depth)[..., None], col, bg)
        nov_out.add(np.clip(downsample(frame), 0, 255))
    cam_out.close()
    nov_out.close()
