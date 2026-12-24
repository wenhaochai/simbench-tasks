"""Rendering of the simulated scene, from the recorded camera and from a different one. Surfaces that the recorded camera
sees in the first frame take their colour from that frame; everything else (inside of the oven, robot) has flat colours."""
import subprocess
import cv2
import imageio_ffmpeg
import numpy as np
import robot
import physics
import scene

H, W = scene.H, scene.W
LIGHT = np.array([-0.35, -0.55, 0.76])
CREAM = (182, 198, 204)
PEACH = (140, 165, 205)
GOLD = (60, 135, 185)


def writer(path):
    w = imageio_ffmpeg.write_frames(path, (W, H), fps=10, codec='libx264', pix_fmt_in='bgr24', macro_block_size=1,
                                    output_params=['-threads', '1'], ffmpeg_log_level='error')
    w.send(None)
    return w


def sample(tex, pts):
    """Colour of world points as the recorded camera saw them; also says which fell inside the image."""
    uv, z = robot.project(pts)
    ok = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] <= W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= H - 1)
    u = np.clip(uv[:, 0].round(), 0, W - 1).astype(int)
    v = np.clip(uv[:, 1].round(), 0, H - 1).astype(int)
    return tex[v, u], ok


class Oven:
    def __init__(self):
        g = robot.P['door']
        y0, _yaw, xl, xr, zb, zt = g[:6]
        th = g[7]
        self.table = zb - 0.006
        self.back = y0 + 0.31
        self.right = xr + 0.092
        self.left = xl - 0.006
        self.top = zt + 0.006
        inner = y0 + th + 0.002
        cx0, cx1, cz0, cz1 = xl + 0.035, xr - 0.028, zb + 0.028, zt - 0.028
        self.cavity = (cx0, cx1, cz0, cz1, inner, inner + 0.23)
        self.boxes = [  # name, lo, hi
            ('panel', (xr + 0.002, y0 + 0.001, self.table), (self.right, self.back, self.top)),
            ('left', (self.left, inner, self.table), (cx0, self.back, self.top)),
            ('rightwall', (cx1, inner, cz0), (xr + 0.002, self.back, cz1)),
            ('top', (cx0, inner, cz1), (xr + 0.002, self.back, self.top)),
            ('bottom', (cx0, inner, self.table), (xr + 0.002, self.back, cz0)),
            ('rear', (cx0, inner + 0.23, cz0), (cx1, self.back, cz1)),
        ]


class Renderer:
    def __init__(self, cam, first, rob):
        self.cam, self.oven = cam, Oven()
        # textures: the first frame with the robot (and, for table and wall, the oven too) painted out
        sil = robot.silhouette(rob, 0).astype(np.uint8)
        dark = (cv2.cvtColor(first, cv2.COLOR_BGR2GRAY) < 75).astype(np.uint8)
        dark[:270] = 0                                      # black gripper parts that the capsules miss
        near = cv2.dilate(sil, np.ones((41, 41), np.uint8))
        sil = cv2.dilate(sil | (dark & near), np.ones((21, 21), np.uint8))
        self.tex = cv2.inpaint(first, sil, 5, cv2.INPAINT_TELEA)
        o = self.oven
        corners = np.array([[x, y, z] for x in (o.left, o.right) for y in (robot.P['door'][0], o.back) for z in (o.table, o.top)])
        uv, _ = robot.project(corners)
        m = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(uv.round().astype(np.int32)), 1)
        m = cv2.dilate(m, np.ones((9, 9), np.uint8)) | sil
        small = cv2.inpaint(cv2.resize(first, (160, 120)), cv2.resize(m, (160, 120), interpolation=cv2.INTER_NEAREST), 4,
                            cv2.INPAINT_TELEA)
        big = cv2.resize(small, (W, H))
        self.bg = np.where(m[..., None] > 0, big, first)
        self.static_img, self.static_z = self._static()

    def _paint(self, img, z, sl, t, colour):
        sub = z[sl]
        hit = t < sub
        if hit.any():
            img[sl][hit] = colour(hit)
            sub[hit] = t[hit]

    def _static(self):
        cam, o = self.cam, self.oven
        img = np.zeros((H, W, 3), np.uint8)
        img[:] = (150, 148, 146)
        z = np.full((H, W), np.inf)
        rays = cam.rays
        full = (slice(0, H), slice(0, W))
        for axis, value, fallback in ((2, o.table, (172, 170, 168)), (1, o.back + 0.05, (160, 156, 154))):
            d = rays[..., axis]
            with np.errstate(divide='ignore', invalid='ignore'):
                t = (value - cam.pos[axis]) / d
            t = np.where((t > 0.05) & (t < 8), t, np.inf)

            def colour(hit, t=t, fb=fallback):
                c, ok = sample(self.bg, cam.pos + rays[hit] * t[hit][:, None])
                return np.where(ok[:, None], c, fb)
            self._paint(img, z, full, t, colour)
        for name, lo, hi in o.boxes:
            t, face = scene.ray_box(cam.pos, rays, np.array(lo), np.array(hi))

            def colour(hit, t=t, face=face, name=name, lo=lo, hi=hi):
                p = cam.pos + rays[hit] * t[hit][:, None]
                fc = face[hit]
                normal = np.eye(3)[fc // 2] * np.where(fc % 2, 1.0, -1.0)[:, None]
                shade = 0.72 + 0.28 * np.clip(normal @ LIGHT, 0, 1)
                out = (np.array(CREAM) * shade[:, None]).astype(np.uint8)
                # faces that the recorded camera saw take the colour of the first frame
                cx0, cx1, cz0, cz1, inner, _rear = o.cavity
                inside = (p[:, 0] > cx0 - 1e-4) & (p[:, 0] < cx1 + 1e-4) & (p[:, 2] > cz0 - 1e-4) & (p[:, 2] < cz1 + 1e-4) \
                    & (p[:, 1] > inner + 1e-4)
                seen = (np.sum(normal * p, 1) < 0) & ~inside
                if name == 'panel':
                    seen &= fc != 0
                else:
                    seen &= fc != 2                     # the front behind the door is hidden in the first frame
                c, ok = sample(self.tex, p)
                out = np.where((seen & ok)[:, None], c, out)
                glow = np.array(PEACH) * (0.75 + 0.25 * np.abs(normal[:, 2]))[:, None]
                return np.where(inside[:, None], glow.astype(np.uint8), out)
            self._paint(img, z, full, t, colour)
        # turntable
        cx0, cx1, cz0, _cz1, inner, rear = o.cavity
        centre = np.array([(cx0 + cx1) / 2, (inner + rear) / 2])
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (cz0 + 0.008 - cam.pos[2]) / rays[..., 2]
        p = cam.pos[:2] + rays[..., :2] * np.where(np.isfinite(t), t, 0)[..., None]
        rad = np.linalg.norm(p - centre, axis=-1)
        t = np.where((t > 0.05) & (rad < 0.1), t, np.inf)
        self._paint(img, z, full, t, lambda hit: np.where((np.abs(rad[hit] - 0.075) < 0.008)[:, None], (90, 115, 160), (130, 160, 200)))
        return img, z

    def frame(self, rob, i, th, button):
        cam = self.cam
        img, z = self.static_img.copy(), self.static_z.copy()
        # button (moves into the panel)
        y = physics.DYN['button_front']
        front = robot.P['door'][0] - 0.004 + button
        lo = np.array([physics.BUTTON_X - 0.024, front, physics.BUTTON_Z - 0.012])
        hi = np.array([physics.BUTTON_X + 0.024, max(y, front) + 0.012, physics.BUTTON_Z + 0.012])
        t, _ = scene.ray_box(cam.pos, cam.rays, lo, hi)

        def button_colour(hit):
            c, ok = sample(self.tex, cam.pos + cam.rays[hit] * t[hit][:, None])
            return np.where(ok[:, None], c, CREAM)
        self._paint(img, z, (slice(0, H), slice(0, W)), t, button_colour)
        k = scene.cast_door(cam, th)
        if k:
            sl, td, face, local = k
            door = physics.Door()

            def door_colour(hit):
                p, fc = local[hit], face[hit]
                out = np.tile(np.array(CREAM, float), (len(p), 1))
                u, v = p[:, 0] / door.hi[0], p[:, 2] / door.hi[2]
                window = (u > 0.17) & (u < 0.82) & (v > 0.24) & (v < 0.74)
                front = fc == 2
                out[(fc == 3) & window] = (70, 70, 75)
                out[fc == 3] *= 0.93
                out[(fc < 2) | (fc > 3)] *= 0.85
                if th < 0.02:                       # closed: the thin side faces look as in the first frame
                    side = fc != 2
                    w = door.pivot() + (p[side] - door.hinge) @ door.base.T
                    c, ok = sample(self.tex, w)
                    out[side] = np.where(ok[:, None], c, out[side])
                if front.any():                     # outer face: texture of the closed door
                    q = p[front].copy()
                    q[:, 2] += door.roll * (q[:, 0] - door.hi[0] / 2)
                    q[:, 1] -= 0.0005
                    w = door.pivot() + (q - door.hinge) @ door.base.T
                    c, ok = sample(self.tex, w)
                    out[front] = np.where(ok[:, None], c, out[front])
                return out.astype(np.uint8)
            self._paint(img, z, sl, td, door_colour)
            # the two latch hooks on the inner side of the door
            M = door.base @ door.rot(th)
            for height in (0.3, 0.68):
                a = np.array([door.hi[0] - 0.012, door.hi[1], door.hi[2] * height])
                for p0, p1 in ((a, a + [0, 0.022, 0]), (a + [0, 0.022, 0], a + [0, 0.022, -0.012])):
                    ends = [door.pivot() + M @ (e - door.hinge) for e in (p0, p1)]
                    hk = scene.cast_capsule(cam, ends[0], ends[1], 0.0035)
                    if hk:
                        self._paint(img, z, hk[0], hk[1], lambda hit: np.full((hit.sum(), 3), 30, np.uint8))
        for side in robot.SIDES:
            parts = robot.capsules(rob, i, side)
            motor = next(p for p in parts if p[0] == 'wmotor')
            cap = motor[1] if motor[1][2] > motor[2][2] else motor[2]
            parts.append(('cap', cap, cap + np.array([0, 0, 0.012]), 0.028, GOLD))
            for _n, p0, p1, r, col in parts:
                k = scene.cast_capsule(cam, p0, p1, r)
                if k:
                    sl, t2, n = k

                    def colour(hit, n=n, col=col):
                        s = 0.55 + 0.6 * np.clip(n[hit] @ LIGHT, 0, 1)
                        return np.clip(np.array(col) * s[:, None] + 8, 0, 255).astype(np.uint8)
                    self._paint(img, z, sl, t2, colour)
        return img


def novel_camera():
    target = np.array([-0.02, 0.60, -0.40])
    az, el, dist = np.radians(-42), np.radians(48), 0.98
    pos = target + dist * np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    fwd = (target - pos) / np.linalg.norm(target - pos)
    right = np.cross(fwd, [0, 0, 1])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    return scene.Camera(pos, np.stack([right, down, fwd]), 560)


def render_videos(out, first, rob, angles, button):
    for name, cam in (('camera', scene.Camera()), ('novel', novel_camera())):
        r = Renderer(cam, first, rob)
        w = writer(f'{out}/{name}.mp4')
        for i in range(len(angles)):
            w.send(np.ascontiguousarray(r.frame(rob, i, angles[i], button[i])))
        w.close()
