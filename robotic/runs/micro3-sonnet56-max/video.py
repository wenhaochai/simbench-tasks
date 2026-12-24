"""camera.mp4 (the recorded viewpoint) and novel.mp4 (a viewpoint about 45 degrees to the side).

Still surfaces take their colour from the first frame by projecting it back onto the
3D geometry; everything that is hidden in the first frame (oven cavity, inside of the
door, sides of the case) is painted with plain colours.
"""
import os

import numpy as np
import cv2
import imageio_ffmpeg

import scene
from scene import door_layers, SHAPE
from render import Mesh, Camera, Buffer, hull, box, cylinder, circle
from robot import Arm

LIGHT = np.array([-0.25, -0.45, 0.86])
LIGHT /= np.linalg.norm(LIGHT)
WHITEISH = (168, 180, 190)
CAVITY = (80, 102, 142)


def sampler(img, cam, fallback=None, blocked=None):
    """texture function: colour of the first frame where a 3D point appears in it"""
    img = img.astype(np.float32)

    def f(P):
        uv, z = cam.project(P)
        u = np.clip(uv[:, 0], 0, cam.w - 1.001)
        v = np.clip(uv[:, 1], 0, cam.h - 1.001)
        x0, y0 = u.astype(int), v.astype(int)
        ax, ay = (u - x0)[:, None], (v - y0)[:, None]
        col = ((img[y0, x0] * (1 - ax) + img[y0, x0 + 1] * ax) * (1 - ay)
               + (img[y0 + 1, x0] * (1 - ax) + img[y0 + 1, x0 + 1] * ax) * ay)
        if fallback is not None:
            bad = (z <= 0) | (uv[:, 0] < 0) | (uv[:, 0] > cam.w - 1) | (uv[:, 1] < 0) | (uv[:, 1] > cam.h - 1)
            if blocked is not None:
                bad |= blocked[np.round(v).astype(int), np.round(u).astype(int)]
            col[bad] = fallback
        return col

    return f


def quad(corners, color, n=1):
    """rectangle given by 4 corners (in order), cut into n x n cells"""
    a, b, c, d = [np.asarray(p, float) for p in corners]
    tris = []
    for i in range(n):
        for j in range(n):
            def p(s, t):
                return (a * (1 - s) + b * s) * (1 - t) + (d * (1 - s) + c * s) * t
            p00, p10 = p(i / n, j / n), p((i + 1) / n, j / n)
            p11, p01 = p((i + 1) / n, (j + 1) / n), p(i / n, (j + 1) / n)
            tris += [(p00, p10, p11), (p00, p11, p01)]
    return Mesh(np.array(tris), color)


class Oven:
    """visual model of the microwave, in microwave coordinates (u, n, z)"""

    def __init__(self, mw):
        self.mw = mw
        W, Hd, T, a, b = SHAPE[0], mw.Hd, mw.T, mw.a, mw.b
        self.front = b - T                    # front plane of the case (behind the door)
        self.u0, self.u1, self.u2 = -a, W - a, W - a + 0.084       # door left / right, case right
        self.top, self.bot = 0.004, -Hd
        self.table = -Hd - 0.012
        self.depth = 0.34

    def w(self, pts):
        return self.mw.to_world(np.asarray(pts, float))

    def rect_front(self, u0, u1, z0, z1, n, color, k=1):
        return quad(self.w([(u0, n, z0), (u1, n, z0), (u1, n, z1), (u0, n, z1)]), color, k)

    def case(self):
        """outside of the case: control panel, top, sides (textured from the first frame)"""
        u0, u1, u2, z0, z1 = self.u0, self.u1, self.u2, self.bot, self.top
        nf, nb = self.mw.b, self.front - self.depth
        panel = self.rect_front(u1 + 0.002, u2, z0, z1, nf - 0.002, WHITEISH, 4)
        lip = self.rect_front(u0, u1 + 0.002, -0.002, z1, self.front, WHITEISH, 2)
        top = quad(self.w([(u0, nf - 0.002, z1), (u2, nf - 0.002, z1), (u2, nb, z1), (u0, nb, z1)]), (140, 148, 146), 6)
        sides = []
        for u, col in ((u0, (125, 135, 142)), (u2, (135, 143, 150))):
            sides.append(quad(self.w([(u, nf - 0.002, z0), (u, nb, z0), (u, nb, z1), (u, nf - 0.002, z1)]), col, 2))
        sides.append(self.rect_front(u0, u2, z0, z1, nb, (110, 118, 124), 2))
        feet = [box((-0.012, -0.012, self.table - self.bot), (0.012, 0.012, 0.0), (40, 40, 40)).moved(
            np.eye(3), self.w([(u, n, z0)])[0]) for u in (u0 + 0.03, u2 - 0.03) for n in (-0.04, nb + 0.04)]
        return Mesh.join([panel, lip, top]), Mesh.join(sides + feet)

    def cavity(self):
        """inside of the oven with its turntable, seen through the door opening"""
        u0, u1, z0, z1 = self.u0 + 0.022, self.u1 - 0.020, self.bot + 0.028, -0.024
        nf, nb = self.front, self.front - 0.27
        parts = []
        f = (175, 188, 200)
        # frame of the door opening
        for a, b_, c, d in ((self.u0, u0, self.bot, -0.002), (u1, self.u1 + 0.002, self.bot, -0.002),
                            (u0, u1, self.bot, z0), (u0, u1, z1, -0.002)):
            parts.append(self.rect_front(a, b_, c, d, nf, f))
        floor = quad(self.w([(u0, nf, z0), (u1, nf, z0), (u1, nb, z0), (u0, nb, z0)]), (84, 107, 148), 2)
        ceil = quad(self.w([(u0, nf, z1), (u1, nf, z1), (u1, nb, z1), (u0, nb, z1)]), (84, 96, 124), 2)
        left = quad(self.w([(u0, nf, z0), (u0, nb, z0), (u0, nb, z1), (u0, nf, z1)]), (96, 118, 160), 2)
        right = quad(self.w([(u1, nf, z0), (u1, nb, z0), (u1, nb, z1), (u1, nf, z1)]), (120, 140, 180), 2)
        back = self.rect_front(u0, u1, z0, z1, nb, CAVITY, 2)
        parts += [floor, ceil, left, right, back]
        cu, cn = 0.5 * (u0 + u1), nf - 0.135
        ax = self.w([(cu, cn, 1)])[0] - self.w([(cu, cn, 0)])[0]
        for r, h, col in ((0.125, 0.004, (96, 120, 162)), (0.108, 0.006, (68, 90, 130)),
                          (0.098, 0.008, (90, 114, 156)), (0.016, 0.018, (130, 158, 196))):
            parts.append(cylinder(self.w([(cu, cn, z0)])[0], self.w([(cu, cn, z0)])[0] + ax * h, r, col, n=28))
        hooks = [self.rect_front(self.u1 - 0.012, self.u1 - 0.005, z - 0.014, z + 0.014, nf + 0.001, (25, 25, 25))
                 for z in (-0.07, -0.16)]
        return Mesh.join(parts + hooks)

    def door(self, th):
        """(outer face, rest of the door, hooks) at door angle th"""
        back, mid, front = door_layers(SHAPE)
        solid = hull(self.mw.to_world(np.concatenate([back, mid, front]), th), WHITEISH)
        outer_face = hull(self.mw.to_world(np.concatenate([front, front + [0, -0.0015, 0]]), th), WHITEISH)
        W, Hd, T, a, b = SHAPE[0], self.mw.Hd, self.mw.T, self.mw.a, self.mw.b
        nin = b - T - 0.0008

        def inner(u0, u1, z0, z1, n, col):
            return quad(self.mw.to_world(np.array([(u0, n, z0), (u1, n, z0), (u1, n, z1), (u0, n, z1)]), th), col)

        details = [inner(-a + 0.035, W - a - 0.055, -Hd + 0.045, -0.045, nin, (150, 160, 168)),
                   inner(-a + 0.050, W - a - 0.070, -Hd + 0.060, -0.060, nin - 0.0004, (96, 104, 108))]
        for z in (-0.07, -0.16):        # the two latch hooks at the free edge
            u = W - a - 0.016
            for n0, n1, z0, z1 in ((b - T - 0.028, b - T, z - 0.006, z + 0.006),
                                   (b - T - 0.030, b - T - 0.020, z - 0.020, z + 0.006)):
                pts = [(x, y, q) for x in (u - 0.004, u + 0.004) for y in (n0, n1) for q in (z0, z1)]
                details.append(hull(self.mw.to_world(np.array(pts), th), (22, 22, 22)))
        return outer_face, solid, Mesh.join(details)


def draw_door(buf, oven, th, tex):
    outer, solid, details = oven.door(th)
    mw = oven.mw
    U, N, K = mw.axes(th)
    U0, N0, K0 = mw.axes(0.0)
    hinge = mw.pose[:3]

    def face_texture(P):
        q = P - hinge                                   # same door point with the door closed
        closed = hinge + np.outer(q @ U, U0) + np.outer(q @ N, N0) + np.outer(q @ K, K0)
        return tex(closed)

    cam = buf.cam
    normal_side = (cam.c - (hinge + N * (mw.b + 0.001))) @ N
    buf.draw(solid, shade=LIGHT)
    if normal_side > 0:          # the outer face is turned to this camera: paint the picture on it
        front = Buffer(cam)
        front.draw(outer)
        lifted = Buffer(cam)
        lifted.img = np.zeros_like(buf.img)
        lifted.draw(outer, texture=face_texture)
        win = (front.z < np.inf) & (front.z <= buf.z + 0.002)
        buf.img[win] = lifted.img[win]
    buf.draw(details, shade=LIGHT)


def hands_mask(cam, arms, frame, grow):
    b = Buffer(cam)
    for a in arms:
        R, t = a.poses(frame)
        b.draw(a.mesh(a.opening(frame)).moved(R[0], t[0]))
    return cv2.dilate((b.z < np.inf).astype(np.uint8), np.ones((grow, grow), np.uint8)) > 0


def novel_camera(oven):
    """looking at the oven from the right front and from above"""
    target = oven.w([(0.17, -0.06, -0.14)])[0]
    az, el, dist = np.radians(44), np.radians(33), 1.02
    eye = target + dist * np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return Camera(640, 320, 240, 0.0, np.stack([x, y, z], 1), eye)


def writer(path):
    w = imageio_ffmpeg.write_frames(path, (640, 480), fps=10, codec='libx264', macro_block_size=1,
                                    pix_fmt_in='bgr24', pix_fmt_out='yuv420p', quality=7)
    w.send(None)
    return w


def render_videos(out, first, robot, mw, theta):
    rec = Camera(scene.F, scene.CX, scene.CY, scene.K1, scene.R_WC)
    arms = [Arm(robot, s) for s in 'LR']
    oven = Oven(mw)

    # first frame with the robot painted out
    hole = hands_mask(rec, arms, 0, 19)
    grey = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    near = hands_mask(rec, arms, 0, 51)
    low = np.zeros_like(hole)
    low[285:] = True
    hole |= cv2.dilate((near & low & (grey < 105)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    clean = cv2.inpaint(first, hole.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA)
    tex = sampler(clean, rec)

    # recorded view: still background, then per frame cavity, door and hands
    cavity = oven.cavity()
    closed = Buffer(rec)
    closed.draw(oven.door(0.0)[1])
    cav_base = Buffer(rec, clean)
    cav_base.draw(cavity)
    opening_area = cv2.dilate((closed.z < np.inf).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    u0, u1, z0, z1 = oven.u0, oven.u1, oven.bot, oven.top - 0.006
    rim = Buffer(rec)
    rim.draw(oven.rect_front(u0, u1, z0, z1, oven.front, WHITEISH, 4))
    inside = opening_area & (rim.z < np.inf)
    bg_open = clean.astype(float)
    bg_open[opening_area] = np.array(WHITEISH, float) * 0.9
    bg_open[inside] = cav_base.img[inside]

    # novel view: table, wall and case do not move
    nov = novel_camera(oven)
    case_front, case_rest = oven.case()
    silhouette = Buffer(rec)
    silhouette.draw(Mesh.join([case_front, case_rest, oven.door(0.0)[1]]))
    blocked = cv2.dilate((silhouette.z < np.inf).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    pix = clean[300:470, 200:440].reshape(-1, 3)
    table_col = np.percentile(pix, 65, axis=0)
    wall_col = np.median(clean[5:90, 5:110].reshape(-1, 3), 0)
    static = Buffer(nov, np.full((480, 640, 3), 70.0))
    zt = mw.pose[2] + oven.table
    hx, hy = mw.pose[0], mw.pose[1]
    x0, x1, yw = hx - 0.75, hx + 1.05, hy + 0.47
    y0 = -0.12
    static.draw(quad([(x0, y0, zt), (x1, y0, zt), (x1, yw, zt), (x0, yw, zt)], table_col, 8),
                texture=sampler(clean, rec, table_col, blocked))
    static.draw(quad([(x0, yw, zt), (x1, yw, zt), (x1, yw, zt + 0.75), (x0, yw, zt + 0.75)], wall_col, 4),
                texture=sampler(clean, rec, wall_col, blocked))
    static.draw(case_rest, shade=LIGHT)
    static.draw(case_front, texture=sampler(clean, rec, np.array(WHITEISH, float)))
    static.draw(cavity)

    wc = writer(os.path.join(out, 'camera.mp4'))
    wn = writer(os.path.join(out, 'novel.mp4'))
    for i in range(len(theta)):
        th = float(theta[i])
        meshes = []
        for a in arms:
            R, t = a.poses(i)
            meshes.append(a.mesh(a.opening(i)).moved(R[0], t[0]))
        hands = Mesh.join(meshes)

        is_open = th > np.radians(0.6)
        cam_buf = Buffer(rec, bg_open if is_open else clean)
        if is_open:
            draw_door(cam_buf, oven, th, tex)
        else:                       # closed door: it is exactly what the first frame shows
            cam_buf.z = closed.z.copy()
        cam_buf.draw(hands, shade=LIGHT)
        wc.send(np.ascontiguousarray(cam_buf.frame()))

        buf = static.copy()
        draw_door(buf, oven, th, tex)
        buf.draw(hands, shade=LIGHT)
        wn.send(np.ascontiguousarray(buf.frame()))
    wc.close()
    wn.close()
