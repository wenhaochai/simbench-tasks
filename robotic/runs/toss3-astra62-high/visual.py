"""Small articulated triangle model and its software depth renderer."""
import ctypes
import json
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial import ConvexHull
from scene import FLOOR
ROOT = Path(__file__).resolve().parent
SECTIONS = json.loads((ROOT / 'housings.json').read_text())
RGB = {'red': [9, 12, 131], 'blue': [96, 34, 6], 'black': [28, 27, 27], 'screw': [55, 56, 59], 'aluminum': [113, 117, 118], 'cable': [24, 20, 32], 'rubber': [30, 31, 36], 'base': [111, 42, 11]}

def normalized(p):
    return p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-09)

def atlas_layout():
    x = y = height = 0
    out = []
    for section in SECTIONS:
        outline = np.array(section['outline'])
        lo = np.floor(outline.min(0)) - 2
        hi = np.ceil(outline.max(0)) + 2
        w, h = np.ceil((hi - lo) * 1.8 + 1).astype(int)
        if x + w > 512:
            x = 0
            y += height + 1
            height = 0
        out.append((lo, x, y, w, h))
        x += w + 1
        height = max(height, h)
    return (out, (y + height + 1, 512))

def triangulate(poly):
    # Ear clipping also handles the concave cutouts in the servo brackets.
    p = np.array(poly)
    ids = list(range(len(p)))
    out = []

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    if cross(p, np.roll(p, -1, axis=0)).sum() < 0:
        ids = ids[::-1]
    while len(ids) > 3:
        for j in range(len(ids)):
            a, b, c = (ids[j - 1], ids[j], ids[(j + 1) % len(ids)])
            A, B, C = p[[a, b, c]]
            if cross(B - A, C - B) <= 1e-08:
                continue
            rem = [i for i in ids if i not in (a, b, c)]
            Q = p[rem]
            inside = (cross(B - A, Q - A) >= 0) & (cross(C - B, Q - B) >= 0) & (cross(A - C, Q - C) >= 0)
            if inside.any():
                continue
            out.append([a, b, c])
            ids.pop(j)
            break
        else:
            break
    if len(ids) == 3:
        out.append(ids)
    return np.array(out, dtype=int)

class Mesh:

    def __init__(self):
        self.p = []
        self.faces = []
        self.colors = []
        self.uv = []
        self.n = 0

    def add(self, p, faces, color, tex=None, convex=False):
        p = np.asarray(p, float)
        faces = np.asarray(faces, int).copy()
        cl = RGB[color] if isinstance(color, str) else color
        if convex:
            pts = p[faces]
            normal = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
            flip = ((pts.mean(1) - p.mean(0)) * normal).sum(1) < 0
            faces[flip] = faces[flip, ::-1]
        self.faces.append(faces + self.n)
        self.p.append(p)
        self.colors.extend([cl] * len(faces))
        self.n += len(p)
        self.uv.append(np.full((len(faces), 3, 2), -1.0) if tex is None else tex[faces])

    def hull(self, p, color):
        p = np.array(p)
        self.add(p, ConvexHull(p).simplices, color, convex=True)

    def box(self, center, size, color, bevel=1):
        size = np.array(size) / 2
        center = np.array(center)
        edge = np.minimum(bevel, size * 0.33)
        pts = []
        for a in range(3):
            d = size - edge
            d[a] = size[a]
            for s in np.array(np.meshgrid(*[[-1, 1]] * 3)).T.reshape(-1, 3):
                pts.append(center + d * s)
        self.hull(pts, color)

    def tube(self, path, r, color, sides=10):
        p = np.array(path)
        d = normalized(np.gradient(p, axis=0))
        ref = np.array([0.0, 0.0, 1.0]) if abs(d[0, 2]) < 0.89 else np.array([0.0, 1.0, 0.0])
        v = normalized(np.cross(d, ref))
        w = np.cross(d, v)
        a = 2 * np.pi * np.arange(sides) / sides
        pt = (p[:, None] + r * (np.cos(a)[None, :, None] * v[:, None] + np.sin(a)[None, :, None] * w[:, None])).reshape(-1, 3)
        f = []
        for j in range(len(p) - 1):
            for k in range(sides):
                t = j * sides + k
                u = j * sides + (k + 1) % sides
                f.extend([[t, u, u + sides], [t, u + sides, t + sides]])
        for k in range(1, sides - 1):
            f.extend([[0, k + 1, k], [(len(p) - 1) * sides, (len(p) - 1) * sides + k, (len(p) - 1) * sides + k + 1]])
        self.add(pt, f, color)

    def sheet(self, poly, near, far, color, tex=None):
        p = np.asarray(poly)
        n = len(p)
        face = triangulate(p)
        # The contour is measured on the outside face. A narrow bevel softens the printed edges.
        center = p.mean(0)
        inside = p - 0.55 * normalized(p - center)
        thick = min(0.65, (near - far) * 0.25)
        rings = [np.c_[coords, np.full(n, z)] for coords, z in [(inside, far), (p, far + thick), (p, near - thick), (inside, near)]]
        self.add(rings[3], face, color, tex=tex)
        self.add(rings[0], face[:, ::-1], color)
        faces = []
        ccw = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)) > 0
        for j in range(3):
            for k in range(n):
                a = j * n + k
                b = j * n + (k + 1) % n
                faces.extend([[a, b, b + n], [a, b + n, a + n]])
        faces = np.array(faces)
        self.add(np.vstack(rings), faces if ccw else faces[:, ::-1], color)

    def finish(self):
        self.p = np.vstack(self.p)
        self.faces = np.vstack(self.faces).astype(np.int32)
        self.uv = np.concatenate(self.uv).astype('f')
        self.colors = np.array(self.colors)
        p = self.p[self.faces]
        self.normal = normalized(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
        self.textured = self.uv[:, 0, 0] >= 0

def curve(control, n=17):
    a, b, c, d = np.array(control)
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t * t * c + t ** 3 * d

def mechanism(atlas):
    mesh = [Mesh() for _ in range(6)]
    layout, _ = atlas_layout()
    for section, (lo, x, y, w, h) in zip(SECTIONS, layout):
        poly = np.array(section['outline'])
        tex = (poly - lo) * 1.8 + [x, y] if atlas is not None else None
        mesh[section['link']].sheet(poly, section['near'], section['far'], section['material'], tex)
    # Upper arm channel and two pivoting servo housings, also visible from behind.
    arm = mesh[0]
    arm.sheet([[-15, -17], [0, -25], [106, -44], [128, -40], [130, -17], [13, 19], [-12, 16]], 14, -14, 'blue')
    arm.sheet([[-11, -13], [-1, -18], [109, -39], [121, -33], [117, -21], [6, 13], [-12, 11]], 15, -15, 'red')
    arm.box([5, 0, 0], [40, 41, 35], 'black', 4)
    for m, pos in [(arm, [0, 0]), (mesh[1], [0, 0])]:
        px, py = pos
        m.tube([[px, py, -18], [px, py, 19]], 17, 'red', 24)
        m.tube([[px, py, 19], [px, py, 20]], 4, 'black', 16)
        for a in np.arange(4) * np.pi / 2 + 0.6:
            x = px + 10 * np.cos(a)
            y = py + 10 * np.sin(a)
            m.tube([[x, y, 19], [x, y, 20]], 1.8, 'screw', 8)
    base = mesh[5]
    base.box([0, -45, FLOOR + 4.5], [88, 99, 9], 'blue', 3.8)
    base.box([0, -45, 11], [78, 85, 7], 'red', 2.4)
    base.box([0, -45, 27], [44, 51, 38], 'black', 3)
    for side in (-1, 1):
        base.box([side * 25, -45, 25], [6, 63, 34], 'red', 2.7)
        base.box([side * 30, -45, 16], [6, 72, 13], 'blue', 1.7)
        for y in (-78, -14):
            base.tube([[side * 32, y, 13], [side * 32, y, 15]], 4.2, 'rubber', 14)
            base.tube([[side * 32, y, 15], [side * 32, y, 15.7]], 2.0, 'screw', 10)
        for y in (-65, -26):
            base.tube([[side * 27, y, 32], [side * 29, y, 32]], 2.0, 'screw', 10)
    base.tube([[0, -45, 42], [0, -45, 50]], 22, 'blue', 32)
    base.tube([[0, -45, 50], [0, -45, 52]], 16, 'black', 32)
    base.tube(curve([[-26, -61, 34], [-39, -62, 31], [-43, -42, 17], [-40, -13, 11]]), 1.9, 'cable', 8)
    for m in mesh:
        m.finish()
    return mesh

def yaw_carriage():
    # Two printed cheek plates carry the horizontal shoulder axle above the yaw servo.
    m = Mesh()
    m.tube([[0, 0, 52], [0, 0, 59]], 23.0, 'red', 32)
    m.tube([[0, 0, 58], [0, 0, 62]], 18.0, 'blue', 28)
    m.box([0, -10, 70], [45, 48, 21], 'blue', 3)
    m.box([0, -21, 94], [37, 39, 40], 'black', 3)
    profile = [[14, 58], [17, 67], [11, 78], [-10, 101], [-15, 118], [-18, 127], [-25, 133], [-36, 133], [-45, 125], [-46, 110], [-36, 90], [-22, 64], [-12, 57]]
    for side in (-1, 1):
        cheek = Mesh()
        cap = side * 21
        cheek.sheet(profile, cap + 2.6, cap - 2.6, 'red')
        cheek.finish()
        m.add(cheek.p[:, [2, 0, 1]], cheek.faces, 'red')
        m.tube([[side * 23, -30.6, 119], [side * 26, -30.6, 119]], 13.0, 'blue', 24)
        m.tube([[side * 26, -30.6, 119], [side * 28, -30.6, 119]], 9.0, 'red', 24)
        m.tube([[side * 28, -30.6, 119], [side * 29, -30.6, 119]], 2.7, 'screw', 12)
        for y, z in ((4, 67), (-17, 76), (-28, 110), (-38, 120)):
            m.tube([[side * 23, y, z], [side * 24.4, y, z]], 1.7, 'screw', 10)
    for y in (-14, 12):
        m.tube([[0, y, 60], [0, y, 62]], 3.0, 'screw', 12)
    m.finish()
    return m
_lib = ctypes.CDLL(str(ROOT / 'raster.so'))
libdraw = _lib.draw
libdraw.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2 + [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_void_p]
libdraw.restype = None
FULL_IMAGE = np.array([0, 0, 639, 479], dtype=np.int32)

def raster(camera, vertices, faces, uv, colors, ids, atlas, background=None, region=None, support_depth=None):
    xyz = camera.view(vertices)
    z = xyz[:, 2:]
    projected = np.ascontiguousarray(np.c_[xyz[:, :2] / np.maximum(1e-05, z) * camera.f + camera.principal, 1 / np.maximum(z, 0.001)], dtype=np.float32)
    projected[z[:, 0] < 1, 2] = -1
    depth = support_depth.copy() if support_depth is not None else np.zeros((480, 640), dtype=np.float32)
    labels = np.zeros((480, 640), dtype=np.uint8)
    pixels = background.copy() if background is not None else np.empty((1, 1, 3), dtype=np.uint8)
    bounds = FULL_IMAGE
    if region is not None:
        low = np.floor(region.min(axis=0)) - 1
        high = np.ceil(region.max(axis=0)) + 1
        maximum = np.array([639, 479])
        if np.any(low > maximum) or np.any(high < 0):
            return (labels, pixels)
        bounds = np.r_[np.maximum(low, 0), np.minimum(high, maximum)].astype(np.int32)
    libdraw(640, 480, len(faces), projected.ctypes.data, faces.ctypes.data, uv.ctypes.data, colors.ctypes.data, ids.ctypes.data, atlas.ctypes.data if atlas is not None else None, atlas.shape[1] if atlas is not None else 0, atlas.shape[0] if atlas is not None else 0, depth.ctypes.data, labels.ctypes.data, pixels.ctypes.data, int(background is not None), bounds.ctypes.data)
    return (labels, pixels)
WRIST_CABLE = np.array([[-147.918, 18.95, 2.284], [-161.513, 36.292, -12.984], [-122.539, 71.328, 13.084], [-109.614, 41.439, 34.65], [-101.453, 21.843, 34.484], [-91.147, 17.805, 15.094], [-79.016, 21.729, 11.953]])
CABLE_BLEND = np.array([0.0, 0.05, 0.22, 0.5, 0.73, 0.94, 1.0])[:, None]
STRANDS = ((0.86, 0.0, [22, 20, 34]), (0.79, 2.09, [23, 24, 72]), (0.7, 4.19, [71, 66, 78]))

def cable_frame(path):
    tangent = normalized(np.gradient(path, axis=0))
    first = normalized(np.cross(tangent, [1.0, 0.0, 0.0]))
    return (first, np.cross(tangent, first))

def wrist_cable(poses):
    wrist, mount = poses[2]
    tip, gripper = poses[3]
    start = wrist + (WRIST_CABLE + [162.961, -5.732, -3.584]) @ mount.T
    end = tip + WRIST_CABLE @ gripper.T
    controls = start * (1 - CABLE_BLEND) + end * CABLE_BLEND
    path = np.vstack([curve(controls[:4], 17), curve(controls[3:], 17)[1:]])
    v, w = cable_frame(path)
    twist = np.linspace(0, 1.2, len(path))[:, None]
    ring = 2 * np.pi * np.arange(6) / 6
    points = []
    for radius, phase, _ in STRANDS:
        center = path + 0.7 * (np.cos(twist + phase) * v + np.sin(twist + phase) * w)
        surface = center[:, None] + radius * (np.cos(ring)[None, :, None] * v[:, None] + np.sin(ring)[None, :, None] * w[:, None])
        points.append(surface.reshape(-1, 3))
    return np.vstack(points)

def elbow_lead(poses):
    elbow, orientation = poses[1]
    socket = elbow + orientation @ np.array([22.75, -7.97, 12.0])
    base = np.array([-18.0, -62.0, 60.0])
    vertical = np.array([0.0, 0.0, 1.0])
    lateral = -orientation[:, 2]
    forward = np.cross(lateral, vertical)
    sag = max(24.0, 77.98 - 0.036 * (np.linalg.norm(socket - base) - 200.0))
    guide = socket + orientation @ np.array([-0.2, -11.0, 1.77])
    bend = socket + 12.15 * forward - 15.0 * lateral - sag * vertical
    tangent = -0.34 * sag * vertical - 7.72 * forward
    entry = base + 0.24 * (socket - base) + [-5.0, 0.0, -25.0]
    path = np.vstack((curve([socket, guide, bend - tangent, bend], 17), curve([bend, bend + tangent, entry, base], 15)[1:]))
    v, w = cable_frame(path)
    angles = np.arange(6) * 2 * np.pi / 6
    tube = 0.86 * (np.cos(angles)[None, :, None] * v[:, None] + np.sin(angles)[None, :, None] * w[:, None])
    return np.vstack([(path[:, None] + offset * v[:, None] + tube).reshape(-1, 3) for offset in (-0.61, 0.61)])

class World:

    def __init__(self, redsize, black, paint=True, floor=FLOOR):
        self.floor = floor
        self.planes = {}
        texpath = ROOT / 'materials.png'
        self.atlas = cv2.imread(str(texpath)) if paint and texpath.exists() else None
        self.mesh = mechanism(self.atlas)
        self.black = black is not None
        self.paint = paint
        for size, color in [(redsize, [6, 9, 162])] + ([(black[3], [25, 26, 26])] if self.black else []):
            m = Mesh()
            m.box([0, 0, 0], [size] * 3, color, 0.7)
            m.finish()
            self.mesh.append(m)
        self.mesh.append(yaw_carriage())
        wrist = Mesh()
        axis = np.column_stack([np.arange(33), np.zeros(33), np.zeros(33)])
        for radius, _, color in STRANDS:
            wrist.tube(axis, radius, color, 6)
        wrist.finish()
        self.mesh.append(wrist)
        lead = Mesh()
        guide = np.column_stack([np.arange(31), np.zeros(31), np.zeros(31)])
        for tone in ([24, 20, 40], [32, 27, 78]):
            lead.tube(guide, 0.86, tone, 6)
        lead.finish()
        self.mesh.append(lead)
        off = np.cumsum([0] + [len(m.p) for m in self.mesh])
        self.faces = np.ascontiguousarray(np.vstack([m.faces + int(o) for m, o in zip(self.mesh, off)]), np.int32)
        self.uv = np.concatenate([m.uv for m in self.mesh])
        self.ids = np.concatenate([np.full(len(m.faces), i + 1, np.int32) for i, m in enumerate(self.mesh)])
        self.light = normalized(np.array([-0.4, -0.56, 1]))
        self.flat_colors = np.ascontiguousarray(np.vstack([mesh.colors for mesh in self.mesh]), dtype=np.float32)
        self.fill = normalized(np.array([-0.8, 0.85, 0.36]))

    def floor_depth(self, camera):
        if camera not in self.planes:
            y, x = np.indices((480, 640))
            # Rays in camera coordinates have unit forward component. Their
            # intersection with z=floor thus gives depth in the rasterizer's units.
            ray_z = (x - camera.principal[0]) * camera.axes[0, 2] / camera.f + (y - camera.principal[1]) * camera.axes[1, 2] / camera.f + camera.axes[2, 2]
            self.planes[camera] = np.maximum(0.0, ray_z / (self.floor - camera.center[2])).astype(np.float32)
        return self.planes[camera]

    def geometry(self, poses):
        vertices = []
        cols = []
        groups = []
        lateral = -poses[0][1][:, 2]
        forward = np.cross([0.0, 0.0, 1.0], lateral)
        turret = (np.array([0.0, -45.2, 0.0]), np.column_stack((lateral, forward, [0.0, 0.0, 1.0])))
        for k, (m, (p, B)) in enumerate(zip(self.mesh, [*poses, turret])):
            v = m.p @ B.T + p
            vertices.append(v)
            groups.append(v)
            if k == len(poses):
                groups[5] = np.vstack((groups[5], groups.pop()))
            if not self.paint:
                continue
            norm = m.normal @ B.T
            key = np.maximum(0, norm @ self.light)
            fill = np.maximum(0, norm @ self.fill)
            shine = 0.62 + 0.32 * key + 0.14 * fill
            color = m.colors * shine[:, None]
            color[m.textured] = (0.95 + 0.08 * key[m.textured])[:, None]
            cols.append(color)
        vertices.append(wrist_cable(poses))
        vertices.append(elbow_lead(poses))
        if self.paint:
            cols.extend([self.mesh[-2].colors, self.mesh[-1].colors * 0.85])
        return (np.vstack(vertices), np.ascontiguousarray(np.vstack(cols), dtype='f') if self.paint else self.flat_colors, groups)
