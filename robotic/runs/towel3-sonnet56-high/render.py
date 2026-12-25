"""camera.mp4 (the recorded viewpoint) and novel.mp4 (a side view) drawn from the simulated states."""
import os

import cv2
import imageio_ffmpeg
import numpy as np

import robot
import scene

LIGHT = np.array([0.22, -0.30, 0.93])
LIGHT /= np.linalg.norm(LIGHT)
SS = 2            # supersampling
PAD = 400         # border of the table texture, so the side view has table around the recorded frame


def background_plate(first, mask, rob, par):
    """the empty table: first.png wherever it shows the table, the stored plate where towel or robot hide it"""
    plate = cv2.imread(os.path.join(scene.HERE, 'table_plate.jpg')).astype(np.float32)
    first = first.astype(np.float32)
    cv = robot.Canvas()
    tr, _ = robot.robot_triangles(rob, par, 0)
    cv.draw(robot.camera_triangles(tr), np.zeros((len(tr), 3, 3)), 1)
    arms = cv2.dilate((cv.ids == 1).astype(np.uint8), np.ones((11, 11))) > 0
    # the arms' own loose cables are not in the robot model: dark regions of first.png that touch the arms
    # belong to them (the rail and the fixed cable at the near edge are left alone)
    dark = (first.max(2) < 85).astype(np.uint8)
    dark[440:] = 0
    n, lab = cv2.connectedComponents(cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3))), connectivity=8)
    touching = np.unique(lab[arms & (lab > 0)])
    loose = np.isin(lab, touching[touching > 0])
    hidden = arms | loose | (mask > 127)
    hidden = cv2.dilate(hidden.astype(np.uint8), np.ones((13, 13))) > 0
    valid = (~hidden).astype(np.float32)
    ratio = np.clip((first + 4) / (plate + 4), 0.6, 1.5)
    num = cv2.GaussianBlur(ratio * valid[..., None], (0, 0), 30)
    den = cv2.GaussianBlur(valid, (0, 0), 30)[..., None]
    gain = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 1.0)
    alpha = cv2.GaussianBlur(hidden.astype(np.float32), (0, 0), 4)[..., None]
    alpha = np.maximum(alpha, hidden[..., None].astype(np.float32))
    return np.clip(first * (1 - alpha) + plate * gain * alpha, 0, 255).astype(np.float32)


class View:
    def __init__(self, pos=None, target=None, f=None, width=640, height=480):
        self.W, self.H = width, height
        self.recorded = pos is None
        if self.recorded:
            self.pos = scene.CAM_POS
            return
        self.pos = np.array(pos, float)
        z = np.array(target, float) - self.pos
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        self.R = np.array([x, np.cross(z, x), z])
        self.f = f

    def uvz(self, tris):
        """world triangles (nt,3,3) -> supersampled pixel coordinates and depth"""
        if self.recorded:
            uv, z = scene.project(tris)
        else:
            Pc = (tris - self.pos) @ self.R.T
            z = Pc[..., 2]
            uv = self.f * Pc[..., :2] / np.maximum(z, 0.03)[..., None] + [self.W / 2, self.H / 2]
        return np.concatenate([uv * SS, z[..., None]], -1)


def shade(tris, base, view_pos, gloss=0.25):
    """flat Lambert shading with a little gloss; tris (nt,3,3), base colour (nt,3) BGR -> (nt,3,3)"""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    v = view_pos - tris.mean(1)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    n *= np.where((n * v).sum(1) < 0, -1.0, 1.0)[:, None]
    lam = np.clip(n @ LIGHT, 0, 1)
    h = LIGHT + v
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    spec = np.clip((n * h).sum(1), 0, 1) ** 24
    col = base * (0.62 + 0.55 * lam[:, None]) + 255 * gloss * spec[:, None] * 0.35 + 9 * lam[:, None]
    return np.repeat(np.clip(col, 0, 255)[:, None], 3, 1)


class TowelLook:
    def __init__(self, first, mask, traj0):
        nv, nu, _ = traj0.shape
        self.nv, self.nu = nv, nu
        self.F = scene.grid_triangles(nv, nu)
        uv, _ = scene.project(traj0.reshape(-1, 3))
        # pull the outermost texture samples inwards so that no table colour bleeds in
        U = uv.reshape(nv, nu, 2).copy()
        inner = U.copy()
        inner[0] += 0.25 * (U[1] - U[0])
        inner[-1] += 0.25 * (U[-2] - U[-1])
        inner[:, 0] += 0.25 * (U[:, 1] - U[:, 0])
        inner[:, -1] += 0.25 * (U[:, -2] - U[:, -1])
        self.uv = inner.reshape(-1, 2)
        m = (mask > 127)
        self.tex = first.astype(np.float32).copy()
        med = np.median(self.tex[m], 0)
        inside = cv2.erode(m.astype(np.uint8), np.ones((3, 3))) > 0
        self.tex[~inside] = med
        self.colour = med
        I = np.arange(nv * nu).reshape(nv, nu)
        rim = np.r_[I[0, :], I[1:, -1], I[-1, -2::-1], I[-2:0:-1, 0]]
        self.rim = np.stack([rim, np.roll(rim, -1)], 1)

    def draw(self, canvas, view, P):
        """P (nv*nu,3) particle positions"""
        F = self.F
        T = P[F]
        fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        vn = np.zeros_like(P)
        for c in range(3):
            np.add.at(vn, F[:, c], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        tv = view.pos - P
        front = (vn * tv).sum(1)
        flipped = front < 0
        n = np.where(flipped[:, None], -vn, vn)
        # the face up at the start is the grid's "down" winding; the other face is the underside
        under = (vn[:, 2] > 0) != (self._up > 0)
        k = 0.56 + 0.44 * np.clip(n @ LIGHT, 0, 1) / LIGHT[2]
        k = np.clip(k, 0.5, 1.1) * np.where(under ^ flipped, 0.95, 1.0)
        col = np.repeat((255.0 * k)[:, None], 3, 1)
        canvas.draw(view.uvz(T), col[F], robot.TOWEL_ID, uv=self.uv[F], tex=self.tex)
        # the cloth has thickness: a narrow band along the rim
        a, b = P[self.rim[:, 0]], P[self.rim[:, 1]]
        d = np.array([0, 0, 0.0035])
        band = np.concatenate([np.stack([a, b, b - d], 1), np.stack([a, b - d, a - d], 1)])
        bc = np.tile(self.colour * 0.62, (len(band), 3, 1))
        canvas.draw(view.uvz(band), bc, robot.TOWEL_ID)

    def set_orientation(self, P0):
        T = P0[self.F]
        fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        self._up = np.sign(fn[:, 2].sum())


def table_mesh(view, plate, zt):
    """textured table for the side view: each vertex takes the colour the recorded camera saw there"""
    big = cv2.copyMakeBorder(plate[:462], PAD, PAD + 18, PAD, PAD, cv2.BORDER_REPLICATE)
    # beyond the recorded frame: the table's typical colour with a little of the nearby shading (no smeared glare)
    typical = np.median(plate[:462].reshape(-1, 3), 0)
    soft = typical + 0.3 * (cv2.GaussianBlur(big, (0, 0), 40) - typical)
    a = np.zeros(big.shape[:2], np.float32)
    a[PAD + 30:PAD + 432, PAD + 30:PAD + 610] = 1
    a = cv2.GaussianBlur(a, (0, 0), 16)[..., None]
    big = (big * a + soft * (1 - a)).astype(np.float32)
    # the lamp's reflection moves with the viewpoint, so it must not stay painted on the table: soften highlights
    lum = big.mean(2, keepdims=True)
    big *= (np.minimum(lum, 165 + 0.35 * (lum - 165)) / np.maximum(lum, 1)).astype(np.float32)
    x = np.linspace(-0.07, 1.15, 62)
    y = np.linspace(-1.12, 0.55, 80)
    X, Y = np.meshgrid(x, y)
    P = np.stack([X, Y, np.full_like(X, zt - 0.001)], -1).reshape(-1, 3)
    F = scene.grid_triangles(len(y), len(x))
    uv, _ = scene.project(P)
    uv = np.clip(uv, -PAD, [640 + PAD - 2, 480 + PAD - 2]) + PAD
    cv = robot.Canvas(view.W * SS, view.H * SS, background=room(view))
    col = np.full((len(F), 3, 3), 255.0)
    cv.draw(view.uvz(P[F]), col, 3, uv=uv[F], tex=big)
    # the black rail at the near edge of the table
    q = np.array([[-0.125, -1.12, zt], [-0.07, -1.12, zt], [-0.07, 0.55, zt], [-0.125, 0.55, zt]])
    cv.draw(view.uvz(q[[[0, 1, 2], [0, 2, 3]]]), np.tile((28.0, 28.0, 28.0), (2, 3, 1)), 3)
    return cv


def room(view):
    g = np.linspace(0, 1, view.H * SS, dtype=np.float32)[:, None, None]
    return np.ascontiguousarray(np.repeat((1 - g) * np.array([78, 72, 68], np.float32)
                                          + g * np.array([46, 42, 40], np.float32), view.W * SS, 1))


def shadow_mask(view, tris, zt, soft):
    """triangles dropped along the light onto the table, as seen by the view"""
    d = (tris[..., 2:3] - zt) / LIGHT[2]
    flat = tris - np.maximum(d, 0) * LIGHT
    flat[..., 2] = zt
    cv = robot.Canvas(view.W * SS, view.H * SS)
    cv.draw(view.uvz(flat), np.zeros((len(tris), 3, 3)), 1)
    m = (cv.ids == 1).astype(np.float32)
    m = cv2.resize(m, (view.W, view.H), interpolation=cv2.INTER_AREA)
    m = cv2.GaussianBlur(m, (0, 0), soft)
    return cv2.resize(m, (view.W * SS, view.H * SS))


class Writer:
    def __init__(self, path, w, h, fps=10):
        self.gen = imageio_ffmpeg.write_frames(path, (w, h), fps=fps, codec='libx264', pix_fmt_in='bgr24',
                                               macro_block_size=8, output_params=['-crf', '19', '-preset', 'fast',
                                                                                  '-threads', '1'],
                                               quality=None)
        self.gen.send(None)

    def add(self, img):
        self.gen.send(np.ascontiguousarray(img))

    def close(self):
        self.gen.close()


def render_videos(out_dir, first, mask, rob, par, traj):
    zt = par['z_table']
    plate = background_plate(first, mask, rob, par)
    P = traj.reshape(len(traj), -1, 3)
    look = TowelLook(first, mask, traj[0])
    look.set_orientation(P[0])
    centre = P[0].mean(0)
    cam = View()
    side = View(pos=centre + [0.56, 0.40, 0.52], target=centre + [-0.06, -0.02, 0.0], f=600.0)
    base_cam = cv2.resize(plate, (640 * SS, 480 * SS), interpolation=cv2.INTER_CUBIC)
    side_bg = table_mesh(side, plate, zt)
    views = [(cam, base_cam, None, Writer(os.path.join(out_dir, 'camera.mp4'), 640, 480)),
             (side, side_bg.img, side_bg.z, Writer(os.path.join(out_dir, 'novel.mp4'), 640, 480))]
    for k in range(len(P)):
        tris, cols = robot.robot_triangles(rob, par, k)
        T = P[k][look.F]
        for view, bg, bgz, writer in views:
            img = bg.copy()
            sh = shadow_mask(view, tris, zt, 7.0)
            raised = T[..., 2].max(1) > zt + 0.015
            dark = 0.34 * sh
            if raised.any():
                dark = np.maximum(dark, 0.30 * shadow_mask(view, T[raised], zt, 4.0))
            else:
                dark = np.maximum(dark, 0.0)
            # soft contact shadow just around the towel
            tm = robot.Canvas(view.W * SS, view.H * SS)
            tm.draw(view.uvz(T + [0.003 * -LIGHT[0], 0.003 * -LIGHT[1], 0]), np.zeros((len(look.F), 3, 3)), 1)
            edge = cv2.GaussianBlur((tm.ids == 1).astype(np.float32), (0, 0), 3.0)
            dark = np.maximum(dark, 0.28 * edge)
            img *= (1 - dark)[..., None]
            cv = robot.Canvas(view.W * SS, view.H * SS, background=img)
            if bgz is not None:
                cv.z[:] = 1e9
            look.draw(cv, view, P[k])
            cv.draw(view.uvz(tris), shade(tris, cols, view.pos), robot.ROBOT_ID)
            out = cv2.resize(cv.img, (view.W, view.H), interpolation=cv2.INTER_AREA)
            writer.add(np.clip(out, 0, 255).astype(np.uint8))
    for v in views:
        v[3].close()
