from arm import Arm
import ctypes as ct
from pathlib import Path
import cv2
import numpy as np
from scene import CAM_POS, CAM_ROT, FOCAL, CENTER, TOOL, TABLE, project, unproject
W, H = (640, 480)
LIGHT = np.array([-0.28, 0.21, 1])
LIGHT = LIGHT / np.linalg.norm(LIGHT)
lib = ct.CDLL(str(Path(__file__).resolve().with_name('raster.so')))
fptr = np.ctypeslib.ndpointer(dtype='f', flags='C_CONTIGUOUS')
bptr = np.ctypeslib.ndpointer(dtype='B', flags='C_CONTIGUOUS')
iptr = np.ctypeslib.ndpointer(dtype='i', flags='C_CONTIGUOUS')
I = ct.c_int
lib.triangles.argtypes = [I, I, fptr, bptr, bptr, I, fptr, fptr, bptr, iptr, bptr, bptr]
lib.spheres.argtypes = [I, I, fptr, bptr, bptr, I, fptr, fptr, bptr, bptr, fptr, ct.c_float, I]
lib.shade.argtypes = [I, bptr, fptr, fptr, fptr, fptr, fptr, bptr]
lib.shadowtris.argtypes = [fptr, fptr, I]
lib.shadowspheres.argtypes = [fptr, fptr, fptr, I]
for fn in ['triangles', 'spheres', 'shade', 'shadowtris', 'shadowspheres']:
    getattr(lib, fn).restype = None

def fl(x):
    return np.ascontiguousarray(x, dtype=np.float32)

def unit(x):
    return x / max(np.linalg.norm(x), 1e-10)

class Mesh:

    def __init__(self):
        self.tr = []
        self.rgb = []
        self.tex = []

    def face(self, poly, color, texture=0, shade=False):
        poly = np.asarray(poly)
        color = np.array(color)
        n = unit(np.cross(poly[1] - poly[0], poly[2] - poly[0]))
        if shade and (not getattr(self, 'local_lighting', False)):
            color = color * (0.57 + 0.45 * max(-0.1, n @ LIGHT) + 0.09 * abs(n[1]))
        for j in range(1, len(poly) - 1):
            self.tr.append([poly[0], poly[j], poly[j + 1]])
            self.rgb.append(color)
            self.tex.append(texture)

    def sides(self, bottom, top, color, texture=0, shade=False):
        for i in range(len(top)):
            j = (i + 1) % len(top)
            self.face([bottom[i], bottom[j], top[j], top[i]], color, texture, shade)

    def prism(self, bottom, top, color, texture=0, shade=True):
        self.sides(bottom, top, color, texture, shade)
        self.face(top, color, texture, shade)

    def cube(self, center, rot, size, color):
        base = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1]]) * np.asarray(size) / 2
        top = base.copy()
        top[:, 2] *= -1
        lo = center + base @ rot.T
        hi = center + top @ rot.T
        self.prism(lo, hi, color)
        self.face(lo[::-1], color, shade=True)

    def tube(self, a, b, r, color, r2=None, n=14):
        a = np.asarray(a)
        b = np.asarray(b)
        u = unit(b - a)
        s = unit(np.cross(u, [0, 0, 1] if abs(u[2]) < 0.85 else [0, 1, 0]))
        v = np.cross(u, s)
        angle = np.arange(n) * 2 * np.pi / n
        circ = np.cos(angle[:, None]) * s + np.sin(angle[:, None]) * v
        lo = a + circ * r
        hi = b + circ * (r if r2 is None else r2)
        self.prism(lo, hi, color)
        self.face(lo[::-1], color, shade=True)

    def data(self):
        return (fl(self.tr).reshape(-1, 3, 3), np.uint8(np.clip(self.rgb, 0, 255)), np.int32(self.tex))
METAL = np.array([[31.14, 38.8, 34.0], [-23.54, -15.73, -10.96], [0.11, -0.39, 0.14], [19.46, 20.29, 17.88], [4.61, 1.07, 2.19], [-15.83, -6.61, -3.47], [-0.64, -1.39, -1.27], [11.1, 10.69, 7.24], [-12.17, -10.61, -9.45], [-11.2, -16.37, -16.58], [-5.92, -1.26, -1.1], [10.41, 6.17, 2.56], [-9.91, -17.47, -18.3], [8.94, 10.95, 9.04]])

class ScoopMesh:

    def __init__(self):
        corners = TOOL[[0, 1, 3, 2]]
        rim = []
        back = []
        # Fillets on the two wings and at the lip of the scoop.
        for j, corner in enumerate(corners):
            radius = [0.003, 0.0035, 0.0068, 0.0035][j]
            a = corner + unit(corners[j - 1] - corner) * radius
            b = corner + unit(corners[(j + 1) % 4] - corner) * radius
            for t in np.linspace(0, 1, 5):
                rim.append(a * (1 - t) ** 2 + 2 * t * (1 - t) * corner + b * t * t)
                back.append(j == 0 or (j == 1 and t < 0.5) or (j == 3 and t > 0.5))
        v = np.array(rim)
        self.faces = np.stack([v, np.roll(v, -1, axis=0), np.tile(TOOL[4], (len(v), 1))], axis=1)
        self.back = np.array(back)
        lip = Mesh()
        for a, b in zip(v, np.roll(v, -1, axis=0)):
            lip.tube(a, b, 0.0011, (41, 46, 43), n=6)
        self.lip, self.lipcolor, _ = lip.data()

    def frame(self, hand, rot, view):
        faces = self.faces @ rot.T + hand
        crossed = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        normal = crossed / np.linalg.norm(crossed, axis=1)[:, None]
        v = view - faces.mean(1)
        v /= np.linalg.norm(v, axis=1)[:, None]
        ndot = (normal * v).sum(1)
        inside = ndot > 0
        normal[~inside] *= -1
        x, y, z = normal.T
        reflection = 2 * abs(ndot[:, None]) * normal - v
        material = np.column_stack([np.ones(len(x)), x, y, z, x * y, x * z, y * z, x * x, y * y, reflection, inside, self.back])
        color = np.uint8(np.clip(material @ METAL, 4, 112))
        return (fl(np.concatenate([faces, self.lip @ rot.T + hand])), np.vstack([color, self.lipcolor]), np.r_[np.full(len(faces), 3, np.int32), np.full(len(self.lip), 4, np.int32)])

def clean_background(s):
    im = s.first.copy()
    uv = project(s.scoop[0])
    mask = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.int32(uv)), 255)
    hp = project(s.hand[0])
    cv2.line(mask, tuple(np.int32(hp)), tuple(np.int32(project(s.hand[0] - 0.12 * s.rot[0, :, 0]))), 255, 64)
    mask = cv2.dilate(mask, np.ones((15, 15), np.uint8))
    # Preserve the horizontal rail pattern in the narrow strip behind the initial wrist.
    clean = cv2.inpaint(im, mask, 6, cv2.INPAINT_TELEA)
    for y in range(44):
        x = np.flatnonzero(mask[y])
        if len(x):
            left = x[0] - 1
            right = x[-1] + 1
            ref = im[y, min(right + 2, 638):min(right + 28, 640)]
            c1 = np.median(ref, axis=0) if len(ref) else im[y, -1]
            c0 = np.median(im[y, max(0, left - 12):left + 1], axis=0) if left >= 0 else c1
            w = ((x - left) / max(1, right - left))[:, None]
            clean[y, x] = c0 * (1 - w) + c1 * w
    y, x = np.mgrid[:H, :W]

    def mirror(a, length):
        b = a % (2 * length)
        return np.minimum(b, 2 * length - 1 - b)
    wood = im[285 + mirror(y - 285, 114), 156 + mirror(x - 156, 320)]
    return (clean, np.ascontiguousarray(wood))

def container_mesh(m, v, source, novel):
    bottom = v.loop(v.floor)
    top = v.loop(v.ztop)
    outer = v.loop(v.ztop, 0.0018)
    exbottom = v.loop(v.floor - 0.003, 0.002)
    primary = np.array([115, 128, 151]) if source else np.array([30, 32, 176])
    m.face(bottom, primary * 0.85, 0 if source or novel else -1)
    for i in range(len(top)):
        j = (i + 1) % len(top)
        quad = [bottom[i], top[i], top[j], bottom[j]]
        n = unit(np.cross(top[i] - bottom[i], top[j] - bottom[i]))
        inside = primary * (0.7 + 0.34 * max(0.0, n @ LIGHT) + 0.12 * n[1])
        m.face(quad, inside, 0 if source or novel else -1)
        # Exterior photos are sampled only on faces visible to the reference camera.
        outward = -n
        vis = outward @ (CAM_POS - top[i]) > 0.04
        ext = [exbottom[i], exbottom[j], outer[j], outer[i]]
        m.face(ext, primary * (0.65 + 0.4 * max(0.0, outward @ LIGHT)), 1 if novel and vis else 0 if novel else -1)
        m.face([top[i], outer[i], outer[j], top[j]], (193, 195, 198) if source else (33, 38, 177), 0 if source or novel else -1)
    if source:
        # Oblong carrying recess molded into the rear wall.
        level = v.ztop - 0.019
        fraction = (v.ztop - level) / (v.ztop - v.floor)
        mid = v.center - v.axis * (v.half[0] - v.inset * fraction - 0.0012)
        slot = []
        for sign, angles in [(1, np.linspace(-np.pi / 2, np.pi / 2, 10)), (-1, np.linspace(np.pi / 2, 3 * np.pi / 2, 10))]:
            for ang in angles:
                slot.append(np.r_[mid + v.side * (sign * 0.021 + 0.008 * np.cos(ang)), level + 0.008 * np.sin(ang)])
        m.face(slot, (123, 144, 162))
    if not source and novel:
        for sign in [-1, 1]:
            center = v.center + sign * (v.half[0] + 0.007) * v.axis
            rot = np.eye(3)
            rot[:2, :2] = np.stack([v.axis, v.side], axis=1)
            m.cube(np.r_[center + 0.008 * sign * v.axis, v.ztop - 0.004], rot, [0.003, 0.029, 0.004], (35, 39, 163))
            for t in [-1, 1]:
                m.cube(np.r_[center + t * 0.013 * v.side, v.ztop - 0.004], rot, [0.016, 0.003, 0.004], (35, 39, 163))
        ctr = np.r_[v.center, v.floor - 0.009]
        m.cube(ctr, np.eye(3), [v.half[0] * 1.6, v.half[1] * 1.67, 0.014], (52, 51, 50))

def extra_objects(m, novel):
    # Accessory box, weights, and aluminum workbench extrusion.
    for uv, z0, base, clr in [([[470, 99], [559, 92], [611, 200], [515, 204]], 0.015, TABLE, (102, 125, 144))]:
        top = unproject(np.asarray(uv), z0)
        bot = top.copy()
        bot[:, 2] = base
        m.face(top, clr, 1 if novel else -1)
        m.sides(bot, top, clr, 1 if novel else -1)
    for pt, rad, z in [([574, 328], 0.087, -0.028), ([487, 54], 0.077, -0.014)]:
        ctr = unproject(pt, z)
        ang = np.linspace(0, 2 * np.pi, 54, endpoint=False)
        ring = ctr + np.c_[rad * np.cos(ang), rad * np.sin(ang), np.zeros(len(ang))]
        bottom = ring.copy()
        bottom[:, 2] = TABLE
        m.prism(bottom, ring, (29, 31, 31), 1 if novel else -1)
    if novel:
        # Signal leads crossing the tabletop to the electronics box.
        points = np.array([[368, 185], [381, 186], [401, 178], [413, 175], [423, 168], [442, 160], [459, 153]])
        line = unproject(points, TABLE + 0.002)
        for offset in [0, 0.006]:
            q = line.copy()
            q[:, 0] += offset * np.sin(np.linspace(0, np.pi, len(q)))
            for a, b in zip(q, q[1:]):
                m.tube(a, b, 0.0008, (45, 48, 52), n=5)
        for pix in [15, 438]:
            pt = unproject([320, pix], TABLE + 0.007)
            center = np.array([pt[0], 0.15, TABLE])
            m.cube(center, np.eye(3), [0.034, 1.17, 0.019], (157, 158, 157))
            m.cube(center + [0.004, 0, 0.011], np.eye(3), [0.005, 1.17, 0.004], (61, 64, 67))

class Camera:

    def __init__(self, novel):
        if novel:
            self.pos = np.array([0.78, 0.58, 0.53])
            target = np.array([0.252, 0.096, 0.05])
            forward = unit(target - self.pos)
            right = unit(np.cross(forward, [0, 0, 1]))
            self.rot = np.array([right, np.cross(forward, right), forward])
            self.f = 570.0
            self.center = np.array([320.0, 239.0])
        else:
            self.pos = CAM_POS
            self.rot = CAM_ROT
            self.f = FOCAL
            self.center = CENTER
        y, x = np.mgrid[:H, :W]
        self.rays = fl(np.dstack([(x - self.center[0]) / self.f, (y - self.center[1]) / self.f, np.ones_like(x)]) @ self.rot)
        self.light = fl(self.rot @ LIGHT)

    def screen(self, p):
        q = (p - self.pos) @ self.rot.T
        return fl(np.concatenate([q[..., :2] / np.maximum(q[..., 2:], 1e-06) * self.f + self.center, q[..., 2:]], axis=-1))

class Renderer:

    def __init__(self, s, novel=False, detailed=True):
        self.s = s
        self.scoop_model = ScoopMesh()
        self.arm = Arm(Mesh, s, novel)
        self.novel = novel
        self.detailed = detailed
        self.cam = cam = Camera(novel)
        self.clean, self.wood = clean_background(s)
        self.img = self.clean.copy() if not novel else np.full((H, W, 3), [36, 38, 39], np.uint8)
        if novel:
            rng = np.random.default_rng(42)
            noise = cv2.resize(rng.normal(0, 2.0, (20, 27)).astype('f'), (W, H), interpolation=cv2.INTER_CUBIC)
            gradient = np.linspace(12, 0, H)[:, None]
            self.img = np.uint8(np.clip(np.array([32, 35, 34]) + (noise + gradient)[:, :, None], 0, 255))
        self.z = np.full((H, W), 10000.0, np.float32)
        self.ids = np.zeros((H, W), np.uint8)
        if not novel:
            # Ray-plane depth of the original photographed tabletop and rail.
            self.z[:] = np.where(cam.rays[:, :, 2] < -0.001, (TABLE - cam.pos[2]) / cam.rays[:, :, 2], 10000.0)
        else:
            board = Mesh()
            rect = np.array([[-0.3, -0.36, TABLE], [0.67, -0.36, TABLE], [0.67, 0.8, TABLE], [-0.3, 0.8, TABLE]])
            lo = rect.copy()
            lo[:, 2] -= 0.016
            board.sides(lo, rect, (99, 122, 147))
            for x0 in [-0.26, 0.635]:
                for y0 in [-0.32, 0.756]:
                    board.cube([x0, y0, TABLE - 0.235], np.eye(3), [0.031, 0.031, 0.44], (92, 94, 94))
            for y0 in [-0.322, 0.76]:
                board.cube([0.185, y0, TABLE - 0.04], np.eye(3), [0.93, 0.031, 0.035], (118, 119, 118))
            # Subdivide to cover the near camera plane in the source photograph.
            for x0 in np.arange(-0.3, 0.669, 0.097):
                for y0 in np.arange(-0.36, 0.799, 0.116):
                    board.face([[x0, y0, TABLE], [x0 + 0.097, y0, TABLE], [x0 + 0.097, y0 + 0.116, TABLE], [x0, y0 + 0.116, TABLE]], (125, 150, 173), 2)
            self.drawmesh(board.data())
        static = Mesh()
        container_mesh(static, s.box, True, novel)
        container_mesh(static, s.tray, False, novel)
        extra_objects(static, novel)
        data = static.data()
        self.drawmesh(data)
        if not novel:
            opening = np.zeros((H, W), np.uint8)
            cv2.fillConvexPoly(opening, np.int32(project(s.box.loop(s.box.ztop, 0.002))), 1)
            self.img[opening == 0] = self.clean[opening == 0]
        self.shadow = np.full((640, 800), -10, np.float32)
        if novel:
            lib.shadowtris(self.shadow, data[0], len(data[0]))
            onboard = self.cam.pos[2] + self.cam.rays[:, :, 2] * self.z < TABLE + 0.001
            blank = np.full_like(self.shadow, -10)
            ids = np.uint8(~onboard) * 2
            lib.shade(W * H, self.img, self.z, self.cam.rays, fl(self.cam.pos), self.shadow, blank, ids)
            self.shadow.fill(-10.0)
        self.static = (self.img.copy(), self.z.copy())
        rng = np.random.default_rng(8102)
        n = len(s.rad)
        h = rng.normal(0, 1, n).clip(-2.3, 2.2)
        self.colors = np.uint8(np.clip(np.array([84, 123, 176]) + h[:, None] * [12, 13, 12] + rng.normal(0, 3, (n, 3)), 0, 255))
        # Photograph a material swatch from exposed grains in the supplied frame.
        im = s.first
        gray = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (3, 3), 0.6).astype(float)
        dog = gray - cv2.GaussianBlur(gray, (9, 9), 2.2)
        b, g, r = im.transpose(2, 0, 1).astype(float)
        peaks = (cv2.dilate(dog, np.ones((5, 5), np.uint8)) - 0.01 <= dog) & (dog > 5) & s.mask & (r - g > 14) & (g - b > 10) & (r > 144)
        yy, xx = np.where(peaks)
        tiles = []
        for k in range(128):
            if len(yy):
                j = rng.integers(len(yy))
                x = np.clip(xx[j], 4, W - 5)
                y = np.clip(yy[j], 4, H - 5)
                patch = im[y - 4:y + 5, x - 4:x + 5].astype(float)
                mean = patch[1:8, 1:8].mean(axis=(0, 1))
                target = np.array([81.0, 120.0, 168.0]) + rng.normal(0, 8)
                patch += 0.78 * (target - mean)
            else:
                patch = np.ones((9, 9, 3)) * np.array([74, 113, 161]) + rng.normal(0, 8, (9, 9, 1))
            tiles.append(patch)
        self.atlas = np.uint8(np.clip(tiles, 0, 255))

    def drawmesh(self, data):
        world, color, tex = data
        uvz = self.cam.screen(world)
        q = (world - CAM_POS) @ CAM_ROT.T
        src = fl(np.concatenate([q[..., :2] * FOCAL + q[..., 2:] * CENTER, q[..., 2:]], axis=-1))
        lib.triangles(W, H, self.z, self.img, self.ids, len(world), uvz, src, color, tex, self.clean, self.wood)

    def frame(self, i, xyz):
        self.img[:] = self.static[0]
        self.z[:] = self.static[1]
        self.ids.fill(0)
        tool, toolcolor, tooltex = self.scoop_model.frame(self.s.hand[i], self.s.rot[i], self.cam.pos)
        arm, armcolor = self.arm.frame(i, LIGHT)
        data = (np.concatenate([tool, arm]), np.vstack([toolcolor, armcolor]), np.r_[tooltex, np.full(len(arm), 4, np.int32)])
        self.drawmesh(data)
        n = len(xyz)
        if n:
            lib.spheres(W, H, self.z, self.img, self.ids, n, self.cam.screen(xyz), self.s.rad, self.colors, self.atlas, self.cam.light, self.cam.f, int(self.detailed))
        if self.detailed:
            sh = self.shadow.copy()
            lib.shadowtris(sh, data[0], len(data[0]))
            grain_shadow = np.full_like(sh, -10)
            lib.shadowspheres(grain_shadow, fl(xyz), self.s.rad, n)
            lib.shade(W * H, self.img, self.z, self.cam.rays, fl(self.cam.pos), sh, grain_shadow, self.ids)
            self.img = cv2.GaussianBlur(self.img, (3, 3), 0.66)
        return (self.img, (self.ids == 1).astype(np.uint8))
