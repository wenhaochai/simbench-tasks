"""Pea masks as the recorded camera sees them, and the two videos."""
import ctypes
import os

import cv2
import numpy as np

import scene
from physics import load_lib

fp = np.ctypeslib.ndpointer(np.float32, flags='C')
ip = np.ctypeslib.ndpointer(np.int32, flags='C')
u8 = np.ctypeslib.ndpointer(np.uint8, flags='C')
vp = ctypes.c_void_p

STATIC, PEAS, ROBOT, WALL, TRAY_IN, TRAY_OUT = 1, 2, 3, 4, 5, 6
SCOOP_WALL = 1.06  # the drawn shell is slightly larger than the collision surface: its walls have thickness


class Raster:
    def __init__(self):
        L = load_lib('libraster.so', 'raster.cpp')
        L.raster_tris.argtypes = [fp, ctypes.c_int, fp, ip, ctypes.c_int, ctypes.c_int, fp, ip, vp, vp]
        L.raster_spheres.argtypes = [fp, ctypes.c_int, fp, ctypes.c_float, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_int, fp, ip, vp, vp]
        L.shade.argtypes = [fp, ctypes.c_int, ctypes.c_int, fp, ip, ip, fp, fp, fp, fp, fp, ctypes.c_int,
                            ctypes.c_int, fp, fp, fp, u8, fp, u8, u8, u8, u8]
        self.L = L

    def buffers(self, W=640, H=480):
        return dict(depth=np.full((H, W), 1e9, np.float32), id=np.zeros((H, W), np.int32),
                    prim=np.zeros((H, W), np.int32), n=np.zeros((H, W, 3), np.float32))

    def tris(self, cam, V, ids, B):
        if len(V) == 0:
            return
        H, W = B['depth'].shape
        V = np.ascontiguousarray(V, np.float32).reshape(-1, 9)
        ids = np.ascontiguousarray(np.broadcast_to(ids, len(V)), np.int32)
        self.L.raster_tris(cam, len(V), V, ids, W, H, B['depth'], B['id'], B['prim'].ctypes.data_as(vp),
                           B['n'].ctypes.data_as(vp))

    def spheres(self, cam, C, radius, B, ident=PEAS):
        H, W = B['depth'].shape
        C = np.ascontiguousarray(C, np.float32)
        self.L.raster_spheres(cam, len(C), C, radius, ident, W, H, B['depth'], B['id'],
                              B['prim'].ctypes.data_as(vp), B['n'].ctypes.data_as(vp))


def quad_tris(q):
    return [np.array([q[0], q[1], q[2]]), np.array([q[0], q[2], q[3]])]


def container_tris(top, bot, floor=True):
    out = quad_tris(bot) if floor else []
    for i in range(4):
        j = (i + 1) % 4
        out += quad_tris([bot[i], bot[j], top[j], top[i]])
    return out


def cylinder(a, b, r, n=10):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    ln = np.linalg.norm(d)
    if ln < 1e-6:
        return []
    d /= ln
    u = np.cross(d, [0, 0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0, 0])
    u /= np.linalg.norm(u)
    w = np.cross(d, u)
    ang = np.linspace(0, 2 * np.pi, n + 1)
    ring = r * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w)
    out = []
    for i in range(n):
        out += quad_tris([a + ring[i], a + ring[i + 1], b + ring[i + 1], b + ring[i]])
        out.append(np.array([a, a + ring[i + 1], a + ring[i]]))
        out.append(np.array([b, b + ring[i], b + ring[i + 1]]))
    return out


def cuboid(c, half, R=np.eye(3)):
    s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * half
    v = s @ R.T + c
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    out = []
    for f in faces:
        out += quad_tris([v[i] for i in f])
    return out


WHITE, BLACK, GREY, METAL = (188, 188, 184), (34, 34, 36), (66, 68, 70), (150, 150, 155)


def _arm_parts():
    """Meshes of the rigid parts, built once: {link: (triangles, colours BGR)} at the zero pose."""
    parts = [  # link, a, b, radius, colour
        (0, (0, 0, scene.TABLE_Z), (0, 0, 0.055), 0.045, BLACK),
        (1, (0, 0, 0.055), (0.02, 0, 0.104), 0.032, GREY),
        (2, (0.02, 0.03, 0.104), (-0.244, 0.03, 0.104), 0.022, BLACK),
        (2, (0.02, -0.02, 0.104), (0.02, 0.04, 0.104), 0.03, GREY),
        (3, (-0.244, -0.02, 0.104), (-0.244, 0.04, 0.104), 0.03, BLACK),
        (3, (-0.244, 0, 0.104), (-0.19, 0, 0.162), 0.027, BLACK),
        (3, (-0.19, 0, 0.162), (0.001, 0, 0.164), 0.027, BLACK),
        (4, (0.0, -0.03, 0.164), (0.0, 0.03, 0.164), 0.028, WHITE),
        (4, (0.0, 0, 0.164), (0.075, 0, 0.19), 0.02, WHITE),
        (5, (0.075, 0, 0.19), (0.075, 0, 0.14), 0.027, WHITE),
        (6, (0.09, 0, 0.164), (0.15, 0, 0.164), 0.031, BLACK),
    ]
    out = {}

    def add(tris, link, col):
        V, C = out.setdefault(link, ([], []))
        V.extend(tris)
        C.extend([col] * len(tris))

    for link, a, b, r, col in parts:
        add(cylinder(a, b, r), link, col)
    add(cuboid((0.153, 0, 0.164), (0.012, 0.04, 0.02)), 6, BLACK)
    # printed bracket and the screws that hold the scoop
    add(cylinder((0.182, 0.003, 0.160), (0.214, 0.0036, 0.132), 0.011, 8), 6, WHITE)
    add(cuboid((0.214, 0.0036, 0.133), (0.008, 0.015, 0.008)), 6, WHITE)
    for s in (-1, 1):
        add(cylinder((0.214, 0.0036 + s * 0.006, 0.141), (0.214, 0.0036 + s * 0.006, 0.144), 0.0035, 6), 6, METAL)
    return {k: (np.array(V), C) for k, (V, C) in out.items()}


_ARM = None
_FINGER = None


def robot_mesh(q, grip):
    """Simplified arm and gripper placed by the joint angles; returns (tris, colours BGR)."""
    global _ARM, _FINGER
    if _ARM is None:
        _ARM = _arm_parts()
        _FINGER = np.array(cuboid((0.19, 0.0, 0.162), (0.028, 0.005, 0.011)))
    T = [(np.eye(3), np.zeros(3))] + scene.chain(q)
    V, C = [], []
    for link, (tris, col) in _ARM.items():
        R, t = T[link]
        V.append(tris @ R.T + t)
        C.extend(col)
    R, t = T[6]
    half = 0.006 + 0.11 * float(np.clip(grip, 0, 0.35))
    for s in (-1, 1):
        V.append((_FINGER + [0, s * half, 0]) @ R.T + t)
        C.extend([GREY] * len(_FINGER))
    return list(np.concatenate(V)), C


def scoop_mesh(q, grow=1.0):
    """grow > 1 enlarges the shell about its centre, standing for the wall thickness."""
    R, t = scene.fk(q)
    c = (scene.SCOOP_B + scene.SCOOP_F + scene.SCOOP_L + scene.SCOOP_R + scene.SCOOP_M) / 5
    V = [(c + grow * (np.array(f) - c)) @ R.T + t for f in scene.SCOOP_FACES]
    return V, [(58, 58, 54)] * len(V)


def occluders():
    V = []
    for top, bot in (scene.box_inner(), scene.tray_inner()):
        V += container_tris(top, bot)
    return V


class Masker:
    """Visible peas inside the given region, seen by the recorded camera."""

    def __init__(self, region, radius):
        self.ras = Raster()
        self.region = region
        self.radius = radius
        ys, xs = np.nonzero(region)
        if len(xs) == 0:
            ys, xs = np.array([0, 479]), np.array([0, 639])
        x0, x1 = max(xs.min() - 2, 0), min(xs.max() + 3, 640)
        y0, y1 = max(ys.min() - 2, 0), min(ys.max() + 3, 480)
        self.box = (x0, x1, y0, y1)
        self.W, self.H = x1 - x0, y1 - y0
        self.cam = scene.cam_array(cx=scene.CX - x0, cy=scene.CY - y0)
        self.base = self.ras.buffers(self.W, self.H)
        self.ras.tris(self.cam, occluders(), WALL, self.base)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def __call__(self, pos, q, grip, scale=1.0, close=1):
        B = {k: v.copy() for k, v in self.base.items()}
        V = scoop_mesh(q, SCOOP_WALL)[0] + robot_mesh(q, grip)[0]
        self.ras.tris(self.cam, V, ROBOT, B)
        pos = pos[pos[:, 2] > scene.TABLE_Z + 0.01]
        self.ras.spheres(self.cam, pos, self.radius * scale, B)
        m = (B['id'] == PEAS).astype(np.uint8)
        if close:
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.kernel, iterations=close)
        out = np.zeros(self.region.shape, bool)
        x0, x1, y0, y1 = self.box
        out[y0:y1, x0:x1] = m > 0
        return out & self.region


# ------------------------------------------------------------------------------------
# videos

def static_meshes():
    """Scenery as (triangles, colours BGR, ids). STATIC is textured from the first frame,
    WALL (box inside, hidden under peas at the start) keeps its flat colour."""
    V, C, I = [], [], []

    def add(tris, col, ident=STATIC):
        V.extend(tris)
        C.extend([col] * len(tris))
        I.extend([ident] * len(tris))

    z = scene.TABLE_Z
    table = [scene.backproject_z(uv, z)[0] for uv in ((8, 39), (556, 41), (583, 405), (-32, 405))]
    add(quad_tris(table), (118, 150, 184))
    floor = [[-0.45, -0.75, z - 0.06], [-0.45, 0.95, z - 0.06], [1.05, 0.95, z - 0.06], [1.05, -0.75, z - 0.06]]
    add(quad_tris(floor), (32, 30, 30))
    front = [table[3], table[2], table[2] - [0, 0, 0.018], table[3] - [0, 0, 0.018]]
    add(quad_tris(front), (60, 85, 115))
    # white box
    top, bot = scene.box_inner()
    b = scene.BOX
    otop = scene.rect(b['cx'], b['cy'], b['yaw'], b['lx'], b['ly'], b['rim'])
    obot = scene.rect(b['cx'], b['cy'], b['yaw'], b['lx'] - 2 * b['taper'], b['ly'] - 2 * b['taper'], z)
    add(container_tris(top, bot), (150, 158, 168), WALL)
    add(container_tris(otop, obot, floor=False), (140, 150, 163))
    for i in range(4):
        j = (i + 1) % 4
        add(quad_tris([top[i], top[j], otop[j], otop[i]]), (200, 204, 212))
    # red tray on its scale
    t = scene.TRAY
    top, bot = scene.tray_inner()
    otop = scene.rect(t['cx'], t['cy'], t['yaw'], t['lx'], t['ly'], t['rim'])
    obot = scene.rect(t['cx'], t['cy'], t['yaw'], t['lx'] - 0.012, t['ly'] - 0.01, t['floor'] - 0.004)
    add(container_tris(top, bot), (26, 26, 170), TRAY_IN)
    add(container_tris(otop, obot, floor=False), (18, 18, 130), TRAY_OUT)
    for i in range(4):
        j = (i + 1) % 4
        add(quad_tris([top[i], top[j], otop[j], otop[i]]), (30, 30, 190), TRAY_OUT)
    add(cuboid((t['cx'], t['cy'], (z + t['floor']) / 2 - 0.002), (0.07, 0.045, (t['floor'] - z) / 2 - 0.003)), (55, 55, 58))
    # cardboard box with electronics, black discs, aluminium rail, arm base plate
    lid = z + 0.075
    top = [scene.backproject_z(uv, lid)[0] for uv in ((478, 98), (558, 94), (610, 198), (514, 203))]
    bot = [p - [0, 0, lid - z] for p in top]
    add(quad_tris(top), (62, 92, 118))
    add(container_tris(np.array(top), np.array(bot), floor=False), (40, 62, 82))
    for uv, rad, h in (((578, 325), 0.092, 0.022), ((495, 52), 0.055, 0.03)):
        c = scene.backproject_z(uv, z + h)[0]
        add(cylinder(c - [0, 0, h], c, rad, 36), (30, 32, 34))
    rail = [scene.backproject_z(uv, z + 0.035)[0] for uv in ((-40, 16), (440, 16), (440, 35), (-40, 35))]
    add(quad_tris(rail), (165, 165, 165))
    add(container_tris(np.array(rail), np.array([p - [0, 0, 0.035] for p in rail]), floor=False), (110, 110, 112))
    add(cuboid((-0.01, 0.0, (z - 0.002) / 2), (0.06, 0.07, -z / 2)), (45, 45, 48))
    return V, C, I


def contained(P):
    """Which points lie inside the box or the tray (by their outline, below the rim)."""
    inside = np.zeros(len(P), bool)
    for c in (scene.BOX, scene.TRAY):
        inside |= ((np.abs(P[:, 0] - c['cx']) < c['lx'] / 2) & (np.abs(P[:, 1] - c['cy']) < c['ly'] / 2)
                   & (P[:, 2] < c['rim']))
    return inside


def project_np(cam, P):
    R, t = cam[:9].reshape(3, 3), cam[9:12]
    Q = P @ R.T + t
    return cam[12] * Q[:, :2] / Q[:, 2:] + cam[13:15], Q[:, 2]


class Video:
    def __init__(self, first_bgr, mask_peas, q0, grip0, radius, n_peas, seed=0):
        self.ras = Raster()
        self.radius = radius
        self.first = first_bgr
        self.cam = scene.cam_array()
        V, C, I = static_meshes()
        self.sV, self.sC, self.sI = np.array(V, np.float32), np.array(C, np.float32), np.array(I, np.int32)
        # plate: first frame without the arm; texok marks pixels that may be re-used
        B = self.ras.buffers()
        mv = scoop_mesh(q0)[0] + robot_mesh(q0, grip0)[0]
        self.ras.tris(self.cam, mv, ROBOT, B)
        moving = cv2.dilate((B['id'] == ROBOT).astype(np.uint8), np.ones((5, 5), np.uint8))
        S = self.ras.buffers()
        self.ras.tris(self.cam, self.sV, self.sI, S)
        inside = (S['id'] == WALL)
        near_scoop = cv2.dilate(moving, np.ones((9, 9), np.uint8))
        hsv = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2HSV)
        dark = (hsv[..., 2] < 75) & (near_scoop > 0)
        remove = ((moving > 0) & (hsv[..., 2] < 200) | dark).astype(np.uint8)
        clean = cv2.inpaint(first_bgr, remove, 4, cv2.INPAINT_TELEA)
        # the rails along the back run across the image: refill their hidden parts along the rows
        for y in range(52):
            bad, good = np.flatnonzero(remove[y]), np.flatnonzero(remove[y] == 0)
            if len(bad) and len(good) > 8:
                for c in range(3):
                    clean[y, bad, c] = np.interp(bad, good, first_bgr[y, good, c])
        self.plate = np.ascontiguousarray(clean)
        self.texok = np.where(inside | (mask_peas > 0), 0, 1).astype(np.uint8)
        # red texels belong to the tray: never paint them onto the table
        red = (((hsv[..., 0] < 8) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 170)).astype(np.uint8)
        self.texok[(cv2.dilate(red, np.ones((3, 3), np.uint8)) > 0) & (self.texok > 0)] = 2
        # the recorded camera sees every pixel where it was recorded, so only other views need that
        self.texok_cam = np.where(self.texok == 2, 1, self.texok).astype(np.uint8)
        self.texdepth = S['depth'].copy()
        table = (S['id'] == STATIC) & (S['prim'] < 2)
        stands = (((S['id'] != 0) & ~table) | (self.texok == 2)).astype(np.uint8)
        stands = cv2.dilate(stands, np.ones((5, 5), np.uint8))
        self.tabletex = np.ascontiguousarray(cv2.inpaint(clean, stands, 3, cv2.INPAINT_TELEA))
        # table colour where the camera could not see it
        patch = first_bgr[285:380, 140:470].reshape(-1, 3)
        self.sC = self.sC.copy()
        self.sC[:2] = np.median(patch, 0) * 0.93  # shading brightens it by about 5 %
        # tray colour from its own pixels, for views that cannot use the recorded ones
        if red.sum() > 500:
            tone = np.percentile(first_bgr[red > 0].reshape(-1, 3), 70, 0)
            self.sC[self.sI == TRAY_IN] = tone
            self.sC[self.sI == TRAY_OUT] = tone * 0.85
        # pea colours taken from the peas seen in the first frame
        px = first_bgr[mask_peas > 0].astype(np.float32)
        rng = np.random.default_rng(seed)
        if len(px) < 100:
            px = np.array([[70, 135, 185], [80, 150, 200], [60, 115, 165]], np.float32)
        lum = px @ [0.11, 0.59, 0.3]
        px = px[(lum > np.percentile(lum, 35)) & (lum < np.percentile(lum, 96))]
        med = np.median(px, 0)
        # looks only: a simulated particle is drawn as a few grains of real pea size inside it
        k = int(np.clip(round(3 * (radius / 0.0043) ** 3), 3, 7))
        col = np.clip(0.55 * px[rng.integers(len(px), size=k * n_peas)] + 0.45 * med, 0, 255)
        self.peacol = np.ascontiguousarray(col * np.array([1.08, 1.22, 1.17], np.float32), np.float32)
        off = rng.normal(size=(k - 1, n_peas, 3))
        off /= np.linalg.norm(off, axis=2, keepdims=True)
        off[..., 2] *= 0.6
        self.lumps = np.concatenate([np.zeros((1, n_peas, 3)), off * 0.62 * radius])
        self.grain = min(radius, 0.0039)
        # lamp as a second camera for shadows
        target = np.array([0.33, 0.09, 0.0])
        self.lcam = scene.look_at(scene.LIGHT, target, 1024 * np.linalg.norm(scene.LIGHT - target) / 0.9, 512, 512)
        self.bg = np.array([30, 28, 28], np.uint8)

    def frame(self, cam, pos, q, grip):
        sv, sc = scoop_mesh(q)
        rv, rc = robot_mesh(q, grip)
        mv = np.array(sv + rv, np.float32)
        V = np.concatenate([self.sV, mv])
        C = np.ascontiguousarray(np.concatenate([self.sC, np.array(sc + rc, np.float32)]), np.float32)
        I = np.concatenate([self.sI, np.full(len(mv), ROBOT, np.int32)])
        P = np.ascontiguousarray((self.lumps + pos[None]).reshape(-1, 3), np.float32)
        r = self.grain
        L = self.ras.buffers(1024, 1024)
        self.ras.tris(self.lcam, mv, ROBOT, L)
        self.ras.spheres(self.lcam, P[~contained(P)], r, L)  # spilled and flying peas shade the table
        outer_depth = L['depth'].copy()
        self.ras.spheres(self.lcam, P, r, L)
        B = self.ras.buffers()
        self.ras.tris(cam, V, I, B)
        self.ras.spheres(cam, P, r, B)
        out = np.zeros((480, 640, 3), np.uint8)
        light = np.ascontiguousarray(scene.LIGHT, np.float32)
        self.ras.L.shade(cam, 640, 480, B['depth'], B['id'], B['prim'], B['n'], C, self.peacol, light, self.lcam,
                         1024, 1024, L['depth'], outer_depth, self.cam, self.plate, self.texdepth,
                         self.texok_cam if cam is self.cam else self.texok, self.tabletex, self.bg, out)
        return out


NOVEL_EYE, NOVEL_TARGET = (0.66, 0.66, 0.48), (0.29, 0.085, 0.01)


def write_videos(out_dir, first_bgr, mask_peas, t, J, grip, pos, radius, fps=10):
    import imageio_ffmpeg
    V = Video(first_bgr, mask_peas, J[0], grip[0], radius, pos.shape[1])
    cams = {'camera.mp4': V.cam,
            'novel.mp4': scene.look_at(NOVEL_EYE, NOVEL_TARGET, 690.0, 320.0, 240.0)}
    for name, cam in cams.items():
        w = imageio_ffmpeg.write_frames(os.path.join(out_dir, name), (640, 480), fps=fps, codec='libx264',
                                        quality=7, macro_block_size=8, pix_fmt_in='bgr24',
                                        output_params=['-threads', '1'])
        w.send(None)
        for i in range(len(t)):
            w.send(np.ascontiguousarray(V.frame(cam, pos[i], J[i], grip[i])))
        w.close()
