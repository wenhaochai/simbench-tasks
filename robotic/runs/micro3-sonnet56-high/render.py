"""camera.mp4 and novel.mp4, drawn with the NumPy rasteriser (no OpenGL).

Everything that moves is drawn from the simulation (door angle) and from robot.npz (robot).
Pixels of the first frame are used as the still background and as the paint of the faces of the
oven that it shows; the oven's inside, the back of the door and the unseen sides are modelled.
"""
import os
import time

import cv2
import imageio_ffmpeg
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from physics import PHYS
from raster import Camera, box, cylinder, hull_mesh, look_at, rasterize, shade
from robot import RobotModel, frame_of

W, H = 640, 480
FPS = 10

# ---------------------------------------------------------------- oven inside (oven frame, metres)
FRONT_Y = 0.022                        # the oven face behind the closed door
PANEL_X = 0.350                        # right of this the control panel is flush with the door
OPEN = (0.031, 0.308, 0.038, 0.207)    # opening in that face: x0, x1, z0, z1
CAV = (0.022, 0.314, 0.275, 0.036, 0.214)   # cavity: x0, x1, y back, z floor, z ceiling
TABLE_C = (0.170, 0.145)               # turntable centre (x, y)
TABLE_R = 0.093

# colours are BGR, as measured in the videos
C_BACK, C_BACK_LOW = (66, 75, 105), (68, 88, 123)
C_LEFT, C_RIGHT = (97, 116, 156), (62, 72, 106)
C_FLOOR, C_CEIL = (82, 100, 136), (74, 81, 104)
C_FRAME = (119, 117, 117)
C_HOOK = (24, 20, 22)


# ---------------------------------------------------------------- meshes with per-vertex data
# A vertex carries 9 numbers: B G R | point on the closed oven (x y z) | weight of the first-frame
# paint | brightness of that paint | 1 if the face has the door's window.
class Mesh:
    def __init__(self):
        self.P, self.A = [], []

    def add(self, tris, color, tex=None, w=0.0, gain=1.0, win=0.0):
        tris = np.asarray(tris, float)
        a = np.zeros((len(tris), 3, 9))
        a[..., :3] = np.asarray(color, float)
        a[..., 3:6] = tris if tex is None else tex
        a[..., 6] = w
        a[..., 7] = gain
        a[..., 8] = win
        self.P.append(tris); self.A.append(a)

    def quad(self, p0, p1, p2, p3, color, **kw):
        p = np.array([p0, p1, p2, p3], float)
        c = np.asarray(color, float)
        tris = p[[[0, 1, 2], [0, 2, 3]]]
        if c.ndim == 2:          # one colour per corner
            c = c[[[0, 1, 2], [0, 2, 3]]]
        self.add(tris, c, **kw)

    def arrays(self):
        if not self.P:
            return np.zeros((0, 3, 3)), np.zeros((0, 3, 9))
        return np.concatenate(self.P), np.concatenate(self.A)


def disc(cx, cy, z, r0, r1, n=48):
    """Flat ring between radii r0 and r1 in a horizontal plane."""
    a = np.linspace(0, 2 * np.pi, n + 1)
    c, s = np.cos(a), np.sin(a)
    tris = []
    for i in range(n):
        p = [(cx + r * c[j], cy + r * s[j], z) for r, j in ((r0, i), (r1, i), (r1, i + 1), (r0, i + 1))]
        tris += [[p[0], p[1], p[2]], [p[0], p[2], p[3]]]
    return np.array(tris)


def oven_inside(m):
    """The face behind the door, the cavity, the turntable, the lamp and the latch slots."""
    x0, x1, z0, z1 = OPEN
    y = FRONT_Y
    top = 0.2415
    for a, b, c, d in ((0.0, PANEL_X, 0.0, z0), (0.0, PANEL_X, z1, top), (0.0, x0, z0, z1), (x1, PANEL_X, z0, z1)):
        m.quad((a, y, c), (b, y, c), (b, y, d), (a, y, d), C_FRAME)
    # rounded corners of the opening
    r = 0.012
    for cx, cz, sx, sz in ((x0, z0, 1, 1), (x1, z0, -1, 1), (x1, z1, -1, -1), (x0, z1, 1, -1)):
        ang = np.linspace(0, np.pi / 2, 6)
        arc = [(cx + sx * r * (1 - np.cos(a)), y - 1e-4, cz + sz * r * (1 - np.sin(a))) for a in ang]
        for i in range(5):
            m.add([[(cx, y - 1e-4, cz), arc[i], arc[i + 1]]], C_FRAME)
    # step to the control panel
    m.quad((PANEL_X, 0, 0), (PANEL_X, y, 0), (PANEL_X, y, top), (PANEL_X, 0, top), (108, 110, 112))

    a, b, yb, c, d = CAV
    yf = y + 0.004
    m.quad((a, yb, c), (b, yb, c), (b, yb, d), (a, yb, d), [C_BACK_LOW, C_BACK_LOW, C_BACK, C_BACK])
    m.quad((a, yf, c), (a, yb, c), (a, yb, d), (a, yf, d), [C_LEFT, C_BACK_LOW, C_BACK, C_LEFT])
    m.quad((b, yf, c), (b, yb, c), (b, yb, d), (b, yf, d), [C_RIGHT, C_BACK_LOW, C_BACK, C_RIGHT])
    m.quad((a, yf, c), (b, yf, c), (b, yb, c), (a, yb, c), [C_FLOOR, C_FLOOR, C_BACK_LOW, C_BACK_LOW])
    m.quad((a, yf, d), (b, yf, d), (b, yb, d), (a, yb, d), C_CEIL)
    # edges between the face and the cavity
    for p, q, col in (((x0, z0), (x1, z0), (84, 93, 108)), ((x0, z1), (x1, z1), (88, 92, 100)),
                      ((x0, z0), (x0, z1), (100, 110, 130)), ((x1, z0), (x1, z1), (92, 100, 120))):
        sx = a if p[0] == x0 and q[0] == x0 else (b if p[0] == x1 and q[0] == x1 else None)
        if sx is None:
            zz = c if p[1] == z0 else d
            m.quad((p[0], y, p[1]), (q[0], y, q[1]), (b, yf, zz), (a, yf, zz), col)
        else:
            m.quad((p[0], y, p[1]), (q[0], y, q[1]), (sx, yf, d), (sx, yf, c), col)
    # turntable: glass plate, its rim and the hub
    cx, cy = TABLE_C
    zt = c + 0.008
    m.add(disc(cx, cy, zt, 0.0, TABLE_R - 0.009), (84, 104, 141))
    m.add(disc(cx, cy, zt + 0.001, TABLE_R - 0.009, TABLE_R - 0.003), (52, 67, 101))
    m.add(disc(cx, cy, zt + 0.001, TABLE_R - 0.003, TABLE_R + 0.002), (105, 128, 170))
    m.add(disc(cx, cy, zt + 0.001, 0.014, 0.020), (68, 86, 122))
    m.add(cylinder((cx, cy, zt), (cx, cy, zt + 0.010), 0.011, 0.006), (135, 158, 196))
    m.add(cylinder((cx, cy - TABLE_R - 0.004, c), (cx, cy - TABLE_R - 0.004, zt + 0.004), 0.007), (120, 140, 180))
    # the lamp, seen just inside the right edge of the opening
    ya = y + 0.004
    for xa, xb, col in ((x1 - 0.011, x1 - 0.007, (150, 180, 215)), (x1 - 0.007, x1 - 0.002, (205, 236, 246))):
        m.quad((xa, ya, 0.138), (xb, ya, 0.132), (xb, ya, 0.200), (xa, ya, 0.194), col)
    # latch slots
    for z in (0.162, 0.086):
        m.quad((0.334, y - 3e-4, z - 0.012), (0.343, y - 3e-4, z - 0.012), (0.343, y - 3e-4, z + 0.012),
               (0.334, y - 3e-4, z + 0.012), (14, 10, 15))


class DoorModel:
    """Triangles of the door in its closed position, split into front, back and rim."""

    def __init__(self, scene, first):
        self.scene = scene
        tris = np.concatenate([hull_mesh(P) for P in scene.door_prisms(0.0)])
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        front, back = n[:, 1] < -0.8, n[:, 1] > 0.8
        rim = ~(front | back)
        # faces between two slices are inside the door: drop them
        xc = tris[..., 0]
        lo, hi = scene.outline[:, 0].min(), scene.outline[:, 0].max()
        inner = (np.abs(n[:, 0]) > 0.99) & (xc.mean(1) > lo + 0.02) & (xc.mean(1) < hi - 0.02)
        self.tris = tris
        self.front, self.back, self.rim = tris[front], tris[back], tris[rim & ~inner]
        self.n_rim = n[rim & ~inner]
        w = scene.window
        self.win = (w[:, 0].min(), w[:, 0].max(), w[:, 1].min(), w[:, 1].max()) if w is not None \
            else (0.053, 0.284, 0.058, 0.178)

    def mesh(self, pose, theta):
        sc = self.scene

        def move(T):
            return sc.door_local(T.reshape(-1, 3), theta).reshape(-1, 3, 3)

        m = Mesh()
        s = np.sin(min(max(theta, 0.0), np.pi / 2))
        m.add(move(self.front), C_FRAME, tex=self.front, w=1.0, gain=1.0 - 0.16 * s, win=1.0)
        # inner face: cream liner with the screened window and the seal around it
        m.add(move(self.back), (112, 122, 130))
        x0, x1, z0, z1 = self.win
        back_y = self.scene.door

        def on_back(x, z, lift):
            return (x, np.interp(x, back_y['knots'], back_y['back']) + lift, z)

        for grow, lift, col in ((0.016, 0.0006, (98, 108, 116)), (0.002, 0.0012, (86, 90, 88)),
                                (-0.006, 0.0018, (62, 64, 60))):
            xs = np.linspace(x0 - grow, x1 + grow, 6)
            T = []
            for a, b in zip(xs[:-1], xs[1:]):
                p = [on_back(a, z0 - grow, lift), on_back(b, z0 - grow, lift),
                     on_back(b, z1 + grow, lift), on_back(a, z1 + grow, lift)]
                T += [[p[0], p[1], p[2]], [p[0], p[2], p[3]]]
            m.add(move(np.array(T)), col)
        # rim: the free end faces the oven light, the others the room
        light = 1.0 - 0.25 * np.abs(self.n_rim[:, 0])
        col = np.array((116, 128, 138))[None] * light[:, None]
        m.add(move(self.rim), np.repeat(col[:, None], 3, 1))
        # the two latch hooks near the free end
        for z in (0.138, 0.063):
            yb = np.interp(0.335, back_y['knots'], back_y['back'])
            hook = np.concatenate([box((0.331, yb - 0.002, z - 0.005), (0.339, yb + 0.030, z + 0.005)),
                                   box((0.331, yb + 0.022, z - 0.005), (0.339, yb + 0.032, z + 0.014))])
            m.add(move(hook), C_HOOK)
        return m


class Painter:
    """Rasterises meshes with super-sampling and paints them with colours and first-frame pixels."""

    def __init__(self, cam, ss, scene, pose, first):
        self.ss = ss
        self.cam = Camera(cam.R, cam.t, cam.f * ss, cam.cx * ss + 0.5 * (ss - 1), cam.cy * ss + 0.5 * (ss - 1),
                          cam.k1, W * ss, H * ss)
        self.scene, self.pose = scene, pose
        self.first = first
        self.R, self.t = scene.mw_transform(pose)
        self.win = None

    def world(self, local):
        return local @ self.R.T + self.t

    def paint(self, layers, glare=0.0):
        """layers: list of (world triangles, attributes).  Returns (depth, pixel colours, pixel index)."""
        T = np.concatenate([a for a, _ in layers])
        A = np.concatenate([b for _, b in layers])
        depth, tid, buf = rasterize(self.cam, T, A)
        idx = np.nonzero(tid.ravel() >= 0)[0]
        buf = buf.reshape(-1, 9)[idx].astype(np.float32)
        col = buf[:, :3].copy()
        w = buf[:, 6]
        sel = np.nonzero(w > 0.5)[0]
        if len(sel):
            local = buf[sel, 3:6].astype(float)
            uv = self.scene.cam.project(self.world(local)).astype(np.float32)
            tex = sample(self.first, uv) * buf[sel, 7:8]
            if glare > 0 and self.win is not None:
                x0, x1, z0, z1 = self.win
                g = (buf[sel, 8] > 0.5) & (local[:, 0] > x0) & (local[:, 0] < x1) & (local[:, 2] > z0) & \
                    (local[:, 2] < z1)
                shine = np.array((116, 120, 116), np.float32)
                tex[g] = tex[g] * (1 - glare) + shine * glare
            col[sel] = tex
        return depth.ravel(), np.clip(col, 0, 255).astype(np.uint8), idx


def sample(img, uv):
    """Bilinear samples of img at (n, 2) pixel positions."""
    u = np.clip(uv[:, 0], 0, img.shape[1] - 1.001)
    v = np.clip(uv[:, 1], 0, img.shape[0] - 1.001)
    x, y = u.astype(np.int32), v.astype(np.int32)
    a, b = (u - x)[:, None], (v - y)[:, None]
    f = img.astype(np.float32)
    return (f[y, x] * (1 - a) * (1 - b) + f[y, x + 1] * a * (1 - b) +
            f[y + 1, x] * (1 - a) * b + f[y + 1, x + 1] * a * b)


def smooth_fill(img, hole):
    """Fill the hole with the smoothest surface that meets its surroundings (Laplace's equation)."""
    res = img.copy()
    n = int(hole.sum())
    if n == 0 or n == hole.size:
        return res
    h, w = hole.shape
    index = np.full((h, w), -1)
    index[hole] = np.arange(n)
    ys, xs = np.nonzero(hole)
    degree = np.zeros(n)
    rhs = np.zeros((n, 3))
    rows, cols = [], []
    around = cv2.GaussianBlur(img, (0, 0), 1.5).astype(float)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        y, x = ys + dy, xs + dx
        ok = (y >= 0) & (y < h) & (x >= 0) & (x < w)
        degree += ok
        j = np.where(ok, index[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)], -1)
        inner = ok & (j >= 0)
        rows.append(np.nonzero(inner)[0]); cols.append(j[inner])
        outer = ok & (j < 0)
        rhs[outer] += around[y[outer], x[outer]]
    r, c = np.concatenate(rows), np.concatenate(cols)
    A = sparse.csc_matrix((np.r_[degree, -np.ones(len(r))], (np.r_[np.arange(n), r], np.r_[np.arange(n), c])), (n, n))
    fill = spsolve(A, rhs)
    # a little grain so that the patch does not look flat
    fill += np.random.default_rng(0).normal(0, 1.1, (n, 1))
    res[hole] = np.clip(fill, 0, 255).astype(np.uint8)
    return res


def robot_pixels(first, rest):
    """Pixels of the first frame to repaint: where the robot model is at frame 0, a margin around
    it, and anything dark next to it (the real parts are not exactly where the model has them)."""
    def grow(m, d):
        return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))) > 0

    hole = grow(rest, 25)
    gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY).astype(float)
    ring = grow(rest, 71) & ~hole
    if ring.any():
        dark = grow(rest, 51) & (gray < 0.62 * np.median(gray[ring]))
        hole |= grow(dark, 11)
    return hole


def robot_layer(cam, robot, frame):
    T, C = robot.triangles(frame)
    col = shade(cam, T, C)
    a = np.zeros((len(T), 3, 9))
    a[..., :3] = col[:, None]
    return T, a


# ---------------------------------------------------------------- recorded camera
class CameraView:
    def __init__(self, scene, robot, pose, first, door_model, motion, ss=2):
        self.scene, self.robot, self.door = scene, robot, door_model
        self.p = Painter(scene.cam, ss, scene, pose, first)
        self.p.win = door_model.win
        ss = self.p.ss
        R, t = scene.mw_transform(pose)

        # background: the first frame without the robot at its starting pose
        rest = rasterize(scene.cam, robot.triangles(frame_of(motion, 0))[0])[1] >= 0
        hole = robot_pixels(first, rest)
        closed = scene.door_silhouette(pose, 0.0)
        hole &= ~cv2.dilate(closed.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        self.plate = smooth_fill(first, hole)
        self.plate2 = np.repeat(np.repeat(self.plate, ss, 0), ss, 1)

        # what the closed door hides
        m = Mesh(); oven_inside(m)
        P, A = m.arrays()
        depth, col, idx = self.p.paint([(P @ R.T + t, A)])
        big = cv2.resize(closed.astype(np.uint8), (W * ss, H * ss), interpolation=cv2.INTER_NEAREST).ravel() > 0
        use = big[idx]
        self.inner_idx, self.inner_col = idx[use], col[use]
        self.inner_depth = np.full(W * H * ss * ss, np.inf)
        self.inner_depth[self.inner_idx] = depth[self.inner_idx]
        self.plate2.reshape(-1, 3)[self.inner_idx] = self.inner_col

        # where the oven light falls on the table when the door is open
        glow = np.zeros((H, W), np.float32)
        quad = np.array([[0.03, 0.0, 0.001], [0.31, 0.0, 0.001], [0.33, -0.20, 0.001], [0.06, -0.24, 0.001]])
        cv2.fillConvexPoly(glow, scene.cam.project(scene.world(pose, quad)).astype(np.int32), 1.0)
        glow = cv2.GaussianBlur(glow, (0, 0), 14)
        glow[closed] = 0
        self.glow = cv2.resize(glow, (W * ss, H * ss))
        # pixels that show table: everything the oven does not cover
        corners = np.array([[x, y, z] for x in (0, scene.c['W']) for y in (0, scene.c['D']) for z in (0, 0.243)])
        case = cv2.convexHull(scene.cam.project(scene.world(pose, corners)).astype(np.int32))
        self.table = np.ones((H // 2, W // 2), np.float32)
        cv2.fillConvexPoly(self.table, case // 2, 0.0)
        self.glow_y, self.glow_x = np.nonzero(self.glow > 0.02)

    def shadow(self, frame):
        """How much the robot shades each table pixel: its shape dropped onto the table and blurred."""
        T = self.robot.triangles(frame)[0].copy()
        T += (self.scene.table_z - T[..., 2:3]) * np.array((-0.12, 0.10, 1.0))     # key light from above
        ahead = (self.scene.cam.to_cam(T)[..., 2] > 0.2).all(1)
        uv = np.clip(self.scene.cam.project(T[ahead]) / 2, -2000, 2000).astype(np.int32)
        m = np.zeros((H // 2, W // 2), np.uint8)
        for tri in uv:
            cv2.fillConvexPoly(m, tri, 255)
        return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 7) * self.table

    def frame(self, theta, frame):
        ss = self.p.ss
        out = self.plate2.copy()
        shade_now = self.shadow(frame)
        if shade_now.max() > 0:
            k = cv2.resize(1 - 0.20 * shade_now, (W * ss, H * ss))
            out = cv2.multiply(out, cv2.merge([k, k, k]), dtype=cv2.CV_8U)
            out.reshape(-1, 3)[self.inner_idx] = self.inner_col
        lit = float(np.clip(theta / 0.5, 0, 1))
        if lit > 0:
            y, x = self.glow_y, self.glow_x
            k = (self.glow[y, x] * lit)[:, None]
            tint = 1 - k * np.array((0.27, 0.22, 0.03), np.float32)
            out[y, x] = (out[y, x] * tint).astype(np.uint8)
        R, t = self.p.R, self.p.t
        P, A = self.door.mesh(self.p.pose, theta).arrays()
        layers = [(P @ R.T + t, A), robot_layer(self.p.cam, self.robot, frame)]
        glare = 0.85 * float(np.clip((theta - 0.05) / 0.9, 0, 1))
        depth, col, idx = self.p.paint(layers, glare)
        front = depth[idx] < self.inner_depth[idx] + 1e-4
        out.reshape(-1, 3)[idx[front]] = col[front]
        return cv2.resize(out, (W, H), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- novel view
def grid(origin, du, dv, nu, nv, color_fn):
    """A tessellated rectangle with a colour per vertex."""
    o, du, dv = np.asarray(origin, float), np.asarray(du, float), np.asarray(dv, float)
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    P = o + u[..., None] * du + v[..., None] * dv
    C = color_fn(P)
    tris, cols = [], []
    for a, b, c in (((0, 0), (0, 1), (1, 1)), ((0, 0), (1, 1), (1, 0))):
        tris.append(np.stack([P[i:i + nv, j:j + nu] for i, j in (a, b, c)], 2).reshape(-1, 3, 3))
        cols.append(np.stack([C[i:i + nv, j:j + nu] for i, j in (a, b, c)], 2).reshape(-1, 3, 3))
    return np.concatenate(tris), np.concatenate(cols)


class NovelView:
    """Seen from the robot's right and above: a viewpoint about 60 degrees away from the recorded one."""

    def __init__(self, scene, robot, pose, first, door_model, ss=2):
        self.scene, self.robot, self.door = scene, robot, door_model
        R, t = scene.mw_transform(pose)
        centre = scene.world(pose, [[0.17, 0.02, 0.09]])[0]
        eye = centre + np.array([-0.56, -0.66, 0.50])
        Rc, tc = look_at(eye, centre + np.array([-0.07, 0.0, -0.035]))
        cam = Camera(Rc, tc, 610.0, 320.0, 240.0, 0.0)
        self.p = Painter(cam, ss, scene, pose, first)
        self.p.win = door_model.win
        ss = self.p.ss
        zt = scene.table_z

        # colours of the table and the curtain, taken from the first frame
        table_col = np.median(first[300:380, 200:440].reshape(-1, 3), axis=0)
        wall_col = np.median(first[20:110, 10:110].reshape(-1, 3), axis=0)
        inv = np.linalg.inv(R)

        def table_colour(P):
            local = (P - t) @ inv.T
            dx = np.maximum(np.maximum(-local[..., 0], local[..., 0] - 0.43), 0)
            dy = np.maximum(np.maximum(-local[..., 1], local[..., 1] - 0.287), 0)
            shadow = 1 - 0.33 * np.exp(-np.hypot(dx, dy) / 0.035)
            fall = 1.03 - 0.10 * np.clip(np.hypot(P[..., 0] - 0.55, P[..., 1]) / 1.2, 0, 1)
            return table_col * (shadow * fall)[..., None]

        def curtain_colour(P):
            y, z = P[..., 1], P[..., 2]
            fold = 0.07 * np.sin(y * 41 + 1.3 * np.sin(y * 13)) + 0.04 * np.sin(y * 97 + z * 7)
            return np.clip(wall_col * (1.0 + fold - 0.08 * np.clip((zt + 0.2 - z) / 0.4, 0, 1))[..., None], 0, 255)

        def plain(T, C):
            a = np.zeros((len(T), 3, 9))
            a[..., :3] = C
            return T, a

        static = [
            plain(*grid((-0.15, -0.95, zt - 0.004), (1.40, 0, 0), (0, 1.85, 0), 90, 110, table_colour)),
            plain(*grid((1.25, -1.3, zt - 0.004), (0, 2.6, 0), (0, 0, 1.2), 200, 12, curtain_colour)),
        ]

        # the oven's case: top and control panel painted from the first frame, the unseen sides flat
        m = Mesh()
        S = scene
        Wd, D, Ht = S.c['W'], S.c['D'], 0.243
        side = np.median(first[40:70, 250:380].reshape(-1, 3), axis=0)
        m.quad((0, FRONT_Y, Ht), (PANEL_X, FRONT_Y, Ht), (PANEL_X, D, Ht), (0, D, Ht), side, w=1.0)
        m.quad((PANEL_X, 0, Ht), (Wd, 0, Ht), (Wd, D, Ht), (PANEL_X, D, Ht), side, w=1.0)
        m.quad((PANEL_X, 0, 0), (Wd, 0, 0), (Wd, 0, Ht), (PANEL_X, 0, Ht), side, w=1.0)
        m.quad((Wd, 0, 0), (Wd, D, 0), (Wd, D, Ht), (Wd, 0, Ht), side * 0.86)
        m.quad((0, FRONT_Y, 0), (0, D, 0), (0, D, Ht), (0, FRONT_Y, Ht), side * 0.82)
        m.quad((0, D, 0), (Wd, D, 0), (Wd, D, Ht), (0, D, Ht), side * 0.7)
        for k in range(7):           # vents on the right side
            y = 0.12 + 0.017 * k
            m.quad((Wd + 3e-4, y, 0.05), (Wd + 3e-4, y + 0.006, 0.05), (Wd + 3e-4, y + 0.006, 0.12),
                   (Wd + 3e-4, y, 0.12), side * 0.35)
        oven_inside(m)
        P, A = m.arrays()
        static.append((P @ R.T + t, A))

        # a plain torso under the two shoulders (the recorded camera never sees it)
        torso = np.concatenate([box((-0.19, -0.115, -0.62), (-0.065, -0.008, 0.02)),
                                cylinder((-0.07, 0.0, 0.0), (0.0, 0.0, 0.0), 0.05),
                                cylinder((-0.07, -0.123, 0.009), (0.0, -0.123, 0.009), 0.05)])
        static.append(plain(torso, shade(self.p.cam, torso, np.tile((120, 122, 126), (len(torso), 1)))[:, None]))

        depth, col, idx = self.p.paint(static)
        base = np.zeros((H * ss * W * ss, 3), np.uint8)
        base[:] = np.clip(wall_col, 0, 255)
        base[idx] = col
        self.base = base
        self.depth = np.where(np.isfinite(depth), depth, 1e9)

    def frame(self, theta, frame):
        ss = self.p.ss
        out = self.base.copy()
        R, t = self.p.R, self.p.t
        P, A = self.door.mesh(self.p.pose, theta).arrays()
        layers = [(P @ R.T + t, A), robot_layer(self.p.cam, self.robot, frame)]
        glare = 0.35 * float(np.clip(theta / 0.9, 0, 1))
        depth, col, idx = self.p.paint(layers, glare)
        front = depth[idx] < self.depth[idx] + 1e-4
        out[idx[front]] = col[front]
        return cv2.resize(out.reshape(H * ss, W * ss, 3), (W, H), interpolation=cv2.INTER_AREA)


def writer(path):
    w = imageio_ffmpeg.write_frames(path, (W, H), fps=FPS, pix_fmt_in='bgr24', codec='libx264', quality=None,
                                    output_params=['-crf', '18', '-preset', 'veryfast', '-threads', '1'],
                                    ffmpeg_log_level='error')
    w.send(None)
    return w


def render_videos(scene, robot, pose, theta, motion, first, out, budget=450.0):
    """Writes OUT/camera.mp4 and OUT/novel.mp4.  If drawing is too slow for the time allowed, the
    remaining frames are drawn without super-sampling."""
    t0 = time.time()
    # The side view draws the finger pads as long as the physics takes them to be, so that no gap shows
    # where they push; the recorded camera gets them at their calibrated length.
    side_robot = RobotModel(scene.arms, dict(robot.shape, finger_top=PHYS['finger_top']), detail=True)
    robot = RobotModel(scene.arms, robot.shape, detail=True)
    door_model = DoorModel(scene, first)
    n = len(theta)
    for name, make in (('camera', lambda ss: CameraView(scene, robot, pose, first, door_model, motion, ss)),
                       ('novel', lambda ss: NovelView(scene, side_robot, pose, first, door_model, ss))):
        ss = 2 if time.time() - t0 < 0.55 * budget else 1
        view = make(ss)
        vid = writer(os.path.join(out, name + '.mp4'))
        last_key, img = None, None
        share = budget - (time.time() - t0)
        if name == 'camera':
            share *= 0.5
        start = time.time()
        drawn, spent = 0, 0.0
        for i in range(n):
            fr = frame_of(motion, i)
            key = np.r_[theta[i], np.concatenate([np.r_[fr[s]['q'], fr[s]['grip'] / 1000.0] for s in ('left', 'right')])]
            if last_key is None or np.abs(key - last_key).max() > 3e-4:
                t1 = time.time()
                img = view.frame(float(theta[i]), fr)
                spent += time.time() - t1
                drawn += 1
                last_key = key
            vid.send(np.ascontiguousarray(img))
            # will the rest still fit, if every remaining frame has to be drawn?
            if ss > 1 and drawn >= 8 and time.time() - start + spent / drawn * (n - i - 1) > share:
                ss = 1
                view = make(ss)
                last_key = None
        vid.close()
