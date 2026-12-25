"""Small CPU ray caster. Dimensions are in robot units. All colors here are RGB."""
import itertools
import cv2
import numpy as np
from scene import CAM, Camera, RADIUS, HEIGHT, vertices
from observe import shadow


def oblique():
    yaw, dip = np.deg2rad([37, 16])
    target = np.array([3.90, -1.6, 1.06])
    axis = np.array([-np.sin(yaw)*np.cos(dip), np.cos(yaw)*np.cos(dip), -np.sin(dip)])
    return Camera(target - 8.5*axis, yaw, dip, 0, 420)


SIGNS = np.array(list(itertools.product([-1., 1.], repeat=3)))
E = np.eye(3)
X, Y, Z = E


def norm(a):
    return np.sqrt((a*a).sum(-1, keepdims=True))


def unit(a):
    return a/np.maximum(norm(a), 1e-10)


def bound(a):
    return np.clip(a, 0, 1)


def bump(x):
    return np.exp(-x*x)


def radial_frame(v):
    z = unit(v)
    x = unit(np.cross(Y if abs(z[1]) < .95 else Z, z))
    return np.stack([x, np.cross(z, x), z], axis=1)


class Studio:
    def __init__(self, cam, img, ss=3):
        self.cam = cam
        self.original = cam is CAM
        self.ss = ss
        self.size = n = 224*ss
        self.eye = cam.eye
        v, u = np.indices((n, n), dtype=np.float32)
        self.rays = (np.stack([((u + .5)/ss - .5 - cam.pp[0])/cam.f,
                             ((v + .5)/ss - .5 - cam.pp[1])/cam.f, np.ones_like(u)], -1) @ cam.R).astype(np.float32)
        self.bg = self.room(img)

    def screen(self, p):
        return (self.cam.project(p) + .5)*self.ss - .5

    def room(self, img):
        # The backdrop is a textured plane. Sample an unobstructed portion of
        # the input curtain for its folds, mirroring to extend outside the photo.
        n = self.size
        rd = self.rays
        far = (.72 - self.eye[1])/np.maximum(rd[:, :, 1], .0001)
        wall = self.eye + rd*far[..., None]
        uv = CAM.project(wall).astype('float32')
        u, v = uv.transpose(2, 0, 1)
        patch = img[:100, 74:, ::-1].astype('float32')
        colour = cv2.remap(patch, u - 74, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        colour *= 1. - .38*bump((wall[:, :, :1] - .98)/1.39)
        # Matte charcoal laminate with a slight warm cast and a falloff near the wall
        floor = self.eye + rd*(-self.eye[2]/np.minimum(rd[:, :, 2:], -1.e-6))
        x, y, _ = floor.transpose(2, 0, 1)
        self.on_table = on_table = (y < .72)
        lum = 29. + 9*bound((.85 - y)/2.7) + 1.3*np.cos(3*x + 1.1*y) + 3*bump((x - 2.)/1.5)
        lum += 2*bump((y + 3.8)/.65) + 17*bump((x - 2.08)/.47)*bound((1. - y)/4.)
        rng = np.random.default_rng(486)
        lum += cv2.resize(rng.normal(0, 1, (32, 32)).astype('float32'), (n, n), interpolation=cv2.INTER_CUBIC)
        lum += rng.normal(0, .9, (n, n))
        table = (lum[..., None] + [0, 1, -8]).astype('float32')
        # Tape and square target card measured on the tabletop
        def decal(poly, base):
            uv = self.screen(np.c_[poly, np.zeros(len(poly))])
            cv2.fillPoly(table, [np.rint(uv).astype(np.int32)], base)
        decal([[2.16, -.024], [2.28, -.19], [2.81, .21], [2.65, .385]], (28, 166, 221))
        decal([[2.104, -2.95], [2.30, -2.80], [2.80, -3.245], [2.69, -3.37], [2.46, -3.357]], (50, 185, 242))
        decal([[5.59, -3.31], [6.04, -2.98], [6.18, -3.12], [6.08, -3.19], [6.19, -3.17], [6.22, -3.24], [5.79, -3.55]], (58, 189, 247))
        decal([[4.94, -1.17], [5.72, -1.19], [5.75, -2.11], [4.97, -2.13]], (187, 255, 255))
        decal([[4.81, -1.09], [5.727, -1.073], [5.735, -1.32], [4.83, -1.345]], (35, 189, 250))
        decal([[4.82, -1.13], [5.09, -1.14], [5.12, -2.075], [4.815, -2.064]], (25, 185, 248))
        decal([[4.91, -1.97], [5.5, -1.96], [5.5, -1.88], [5.84, -1.94], [5.8, -2.18], [4.94, -2.20]], (40, 192, 249))
        table *= 1. + rng.normal(0, .023, (n, n, 1))
        return np.where(on_table[..., None], table, colour)

    def lighting(self, p, R, h, A, w, tcp):
        # Soft area shadows on the plane and diffuse mirror images on the laminate.
        n = self.size
        sh = np.ones((224, 224), np.float32)
        add = np.zeros((224, 224, 3), np.float32)
        def disk(poly, r):
            buf = np.zeros((224, 224), np.float32)
            uv = self.cam.project(poly).astype('float32')
            cv2.fillConvexPoly(buf, np.rint(cv2.convexHull(uv)*16).astype('int32'), 1, shift=4)
            return cv2.GaussianBlur(buf, (0, 0), max(.5, r), borderType=cv2.BORDER_CONSTANT)
        def cast(shape, strength, blur, offset=.14):
            q = shape + shape[:, 2:]*[offset, .225, -1.]
            sh[:] *= 1. - strength*disk(q, blur)
        def reflect(shape, color, blur):
            add[:] += disk(shape*[1, 1, -1], blur)[..., None]*color
        casing = tcp + ((SIGNS*[.50, .36, .49] + [0, 0, 1.12]) @ A.T)
        cast(casing, .72, 5 + 3*tcp[2])
        cast(tcp + (SIGNS*[.43, .34, .36] + [0, 0, .7]) @ A.T, .40, 5 + 5*tcp[2], 0.)
        reflect(casing, [33, 34, 38], 10 + 4*tcp[2])
        reflect(tcp + (SIGNS*[.47, .38, .65] + [0, 0, 2.48]) @ A.T, [23, 23, 25], 16)
        for k, a in zip([-1, 1], w):
            pad = h + (SIGNS*[.075, .214, .20] + [k*(a + .05), 0, .2]) @ A.T
            cast(pad, .43, 2. + 4*h[2], .08)
        block = p + vertices() @ R.T
        z = max(0., block[:, 2].min())
        cast(block, .67, 1.8 + 7*z)
        cast(block, .57*np.exp(-z*10), .83 + z*5, .02)
        reflect(block, np.array([60, 7, 7])*np.exp(-z*1.65), 3.7 + 7*z)
        shade = cv2.resize(sh, (n, n), interpolation=cv2.INTER_LINEAR)
        gloss = cv2.resize(add, (n, n), interpolation=cv2.INTER_LINEAR)*shade[..., None]**.23
        # Depth falloff of the arm's shadow on the curtain
        wall_cast = casing.copy()
        dz = .72 - wall_cast[:, 1]
        wall_cast[:, 2] -= dz*.31
        wall_cast[:, 0] += dz*.29
        wall_cast[:, 1] = .72
        wall_sh = 1. - .52*disk(wall_cast, 13 + 4*abs(tcp[1]))
        wall = self.bg*cv2.resize(wall_sh, (n, n))[..., None]
        return np.where(self.on_table[..., None], self.bg*shade[..., None]**.9 + gloss, wall)

    def material(self, mat, normal, ray, pt):
        # Simple studio shading with a bright front panel and overhead strip lights.
        view = -unit(ray)
        facing = bound((normal*view).sum(1))
        front = bound(normal @ unit(np.array([.18, -1., .5])))
        top = bound(normal @ unit(np.array([-.40, -.16, .97])))
        rim = (1. - facing)**2
        if mat == 'red':
            light = 1. - self.shadow
            q = pt - self.p
            hue = bound((4.15 - pt[:, 0])*1.35)
            # A narrow band of overhead light reaches under the tool.
            wash = bound(.48 - 3.45*q[:, 1])
            upper = bound(normal[:, 2])
            s = light + (1. - light)*wash
            side = bound(.65*front + .35*facing)
            red = 207 + 64*side - 10*self.shadow + upper*(48 - 183*(1 - s))
            green = 34 + 34*side - 8*self.shadow + upper*(68 + 24*hue - 115*(1 - s))
            blue = 22 + 21*side - 6*self.shadow + upper*(27 + 14*hue - 49*(1 - s))
            # Slight ambient occlusion near contacts, and light on the bevels.
            loc = (pt - self.p) @ self.R
            illum = 1. - .085*np.exp(-np.maximum(pt[:, 2], 0)*21)
            illum -= .068*self.shadow*bound((abs(loc[:, 0]) - .11)/.09)
            edges = bump((abs(loc[:, 2]) - .202)/.009)
            tint = np.c_[red, green, blue]*illum[:, None]
            tint += ((10*edges + 6*rim)*side)[:, None]
            return tint
        if mat == 'porcelain':
            val = 162 + 54*front + 42*top + 23*facing + 22*rim
            if self.original:
                val += 57
            return np.minimum(val[:, None] + [-1, 1, 0], [252, 254, 249])
        if mat == 'shell':
            val = 153 + 62*front + 44*top + 32*facing + 18*rim
            if self.original:
                val += 66
            return np.minimum(val[:, None] + [1, 2, -2], [252, 254, 247])
        if mat in ('metal', 'bolt', 'edge'):
            ref = 2*normal*facing[:, None] - view
            phase = np.arctan2(ref[:, 0], -ref[:, 1])
            l = 147 + 41*front + 34*top + 20*facing
            strip = bump((phase - .04)/.45)*54 + bump((phase - 2.6)/.5)*31 + bump((phase + 1.94)/.29)*31
            l += strip + 23*np.sin(3.*phase + .6) - 19*bump((phase + .8)/.3)
            rgb = l[:, None] + [-4, 0, 4] + (bump((phase - .42)/.59))[:, None]*[-20, 3, 17]
            if mat == 'bolt':
                rgb *= .82
            if mat == 'edge':
                rgb *= .82
            return rgb
        if mat == 'rubber':
            return (11 + 12*front + 10*top + 7*rim)[:, None] + [0, 2, 3]
        if mat == 'dark':
            return (16 + 14*front + 23*top + 14*rim)[:, None] + [-1, 1, 4]
        if mat == 'seam':
            return (38 + 47*front + 32*top + 10*rim)[:, None] + [1, 2, 4]
        return mat

    def patch(self, extent):
        uv = self.screen(extent)
        u, v = np.maximum(0, uv.min(0).astype(int))
        a, b = np.minimum(self.size, uv.max(0).astype(int) + 2)
        if u >= a or v >= b:
            return None
        return np.s_[v:b, u:a]

    def paint(self, rect, d, mask, n, mat):
        depth = self.depth[rect]
        mask &= (d < depth) & (d > 0)
        if not mask.any():
            return
        depth[mask] = d[mask]
        r = self.rays[rect][mask]
        hit = self.eye + r*d[mask, None]
        self.image[rect][mask] = self.material(mat, n[mask], r, hit)

    def convex(self, p, R, half, planes, mat):
        rect = self.patch(p + (SIGNS*half) @ R.T)
        if rect is None:
            return
        normals = planes[:, :3] @ R.T
        b = planes[:, 3] - normals @ (self.eye - p)
        rays = self.rays[rect]
        near = np.zeros(rays.shape[:2])
        far = np.full_like(near, np.inf)
        face = np.zeros(near.shape, np.int32)
        for i, axis in enumerate(normals):
            dot = rays @ axis
            z = b[i]/(dot + 1e-13)
            inc = (dot < 0) & (z > near)
            face[inc] = i
            np.copyto(near, z, where=inc)
            np.minimum(far, z, out=far, where=dot >= 0)
        self.paint(rect, near, near <= far, normals[face], mat)

    def box(self, p, R, half, mat):
        self.convex(p, R, half, np.c_[np.vstack((E, -E)), np.tile(half, 2)], mat)

    def sphere(self, p, r, mat):
        rect = self.patch(p + SIGNS*r)
        if rect is None:
            return
        ro = self.eye - p
        rd = self.rays[rect]
        a = (rd*rd).sum(2)
        b = rd @ ro
        disc = b*b - a*(ro @ ro - r*r)
        z = (-b - np.sqrt(np.maximum(disc, 0)))/a
        self.paint(rect, z, disc >= 0, (ro + rd*z[..., None])/r, mat)

    def cylinder(self, p, q, r, mat, round_ends=False):
        if round_ends:
            self.sphere(p, r, mat)
            self.sphere(q, r, mat)
        R = radial_frame(q - p)
        h = float(norm(q - p)[0])*.5
        mid = (p + q)*.5
        rect = self.patch(mid + (SIGNS*[r, r, h]) @ R.T)
        if rect is None:
            return
        rd = self.rays[rect] @ R
        ro = (self.eye - mid) @ R
        a = rd[:, :, 0]**2 + rd[:, :, 1]**2 + 1e-12
        b = rd[:, :, 0]*ro[0] + rd[:, :, 1]*ro[1]
        disc = b*b - a*(ro[0]**2 + ro[1]**2 - r*r)
        delta = np.sqrt(np.maximum(0, disc))
        side = (-b - delta)/a
        end = (-ro[2] - np.sign(rd[:, :, 2])*h)/(rd[:, :, 2] + 1.e-12)
        far = (-ro[2] + np.sign(rd[:, :, 2])*h)/(rd[:, :, 2] + 1.e-12)
        d = np.maximum(side, end)
        n = (ro + rd*side[..., None])/r
        n[:, :, 2] = 0
        sel = end > side
        n[sel] = np.sign(ro[2])*Z
        self.paint(rect, d, (disc >= 0) & (d <= far) & (d <= (-b + delta)/a), n @ R.T, mat)

    def arm(self, tcp, A):
        def up(z):
            return tcp + A[:, 2]*z
        def flange(z0, z1, r, mat):
            self.cylinder(up(z0), up(z1), r, mat)
        # Stacked faceplates and spindle
        flange(1.61, 1.674, .359, 'rubber')
        flange(1.674, 1.69, .34, 'edge')
        flange(1.69, 2.32, .35, 'metal')
        flange(2.0, 2.024, .354, 'porcelain')
        flange(2.024, 2.03, .353, 'edge')
        flange(2.305, 2.341, .368, 'metal')
        flange(2.259, 2.912, .40, 'porcelain')
        flange(2.907, 2.972, .385, 'porcelain')
        flange(2.972, 3.011, .336, 'porcelain')
        axis = -A[:, 0]
        for d0, d1, r, mat in [(.32, .405, .068, 'edge'), (.405, .47, .055, 'metal'), (.47, .518, .09, 'metal'), (.52, .59, .06, 'dark')]:
            self.cylinder(up(1.963) + d0*axis, up(1.963) + d1*axis, r, mat)
        self.cylinder(up(1.963) + axis*.56, up(1.50) + axis*.55, .041, 'dark', True)
        self.cylinder(up(1.49) + axis*.55, up(1.43) + axis*.4, .041, 'dark', True)
        line = A @ unit(np.array([.20, -1., 0.]))
        self.cylinder(up(2.096) + line*.342, up(2.096) + line*.368, .041, 'seam')
        self.sphere(up(2.096) + line*.36, .038, 'metal')
        # Distal link. The arm joint angles above the wrist are not in the log.
        # Bend toward the base and let the link sweep with the wrist's azimuth.
        axis = unit(np.array([-tcp[0], -.33*tcp[1], 0.]))
        origin = up(2.72)
        turn = origin + .947*axis - .085*Z
        bend = origin + .543*axis + .025*Z
        connector = unit(turn - bend)
        self.cylinder(origin + .206*axis, bend, .317, 'porcelain')
        self.sphere(bend, .338, 'porcelain')
        self.cylinder(bend, bend + .07*connector, .353, 'porcelain')
        self.cylinder(bend + .068*connector, bend + .084*connector, .368, 'bolt')
        self.cylinder(bend + .084*connector, turn, .379, 'porcelain')
        self.sphere(turn, .403, 'porcelain')
        elbow = turn + .375*axis + .485*Z
        self.cylinder(turn, elbow, .349, 'porcelain', True)
        direction = unit((.19 + .045*(norm(tcp[:2])[0] - 3.7) + .43*tcp[2])*axis + Z)
        self.cylinder(elbow, elbow + direction*3.3, .334, 'porcelain')

    def housing(self, tcp, A):
        # Convex tapered shell, cut from a series of cross sections.
        profile = np.array([[.0, .36], [.012, .432], [.035, .473], [.095, .502], [.23, .522],
                          [.48, .534], [.70, .520], [.83, .499], [.923, .471], [.98, .437]])
        planes = [[0, 0, -1, 0], [0, 0, 1, .98], [0, 1, 0, .205], [0, -1, 0, .205]]
        for s in [-1, 1]:
            for (z, x), (z1, x1) in zip(profile, profile[1:]):
                n = unit(np.array([s*(z1 - z), 0., x - x1]))
                planes.append([*n, n[0]*s*x + n[2]*z])
            for t in [-1, 1]:
                for angle in [.46, 1.04]:
                    a, b = np.cos(angle), np.sin(angle)
                    planes.append([a*s, b*t, 0., .442*a + .105*b + .1])
                planes.append([0., t*.8, -.6, .138])
                planes.append([0., t*.8, .6, .734])
        self.convex(tcp + .679*A[:, 2], A, [.54, .22, .99], np.array(planes), 'shell')
        for side in [-1, 1]:
            for x, z in [(.386, .858), (.402, 1.175), (.354, 1.396)]:
                at = tcp + A @ np.array([side*x, -.205, z])
                self.cylinder(at + .02*A[:, 1], at - .006*A[:, 1], .029, 'bolt')
                self.cylinder(at, at - .008*A[:, 1], .017, 'seam')
        self.box(tcp + .708*A[:, 2], A, [.348, .141, .02], 'rubber')

    def jaws(self, tcp, h, A, w):
        for s, a in zip([-1, 1], w):
            def local(x, y, z):
                return h + A @ np.array([s*(a + x), y, z])
            def pivot(x, y, z):
                return tcp + A @ np.array([s*x, y, z])
            # Black parallel linkage with bright hinge pins.
            for i in [-1, 1]:
                first = local(.106, i*.127, .461)
                second = local(.242, i*.127, .612)
                self.cylinder(first, second, .074, 'dark', True)
                self.cylinder(second, pivot(.37, i*.13, .84), .065, 'dark', True)
                self.cylinder(first, pivot(.224, i*.127, .819), .062, 'rubber', True)
            for x, z in [(.106, .461), (.237, .594)]:
                self.cylinder(local(x, -.195, z), local(x, .195, z), .05, 'rubber')
                for i in [-1, 1]:
                    self.cylinder(local(x, i*.191, z), local(x, i*.201, z), .033, 'bolt')
                    self.cylinder(local(x, i*.2, z), local(x, i*.203, z), .014, 'edge')
            self.box(local(.083, 0, .398), A, [.070, .116, .077], 'dark')
            self.box(local(.049, 0, .181), A, [.047, .216, .181], 'rubber')
            self.box(local(.024, 0, .204), A, [.018, .22, .164], 'edge')
            self.box(local(.011, 0, .178), A, [.012, .212, .172], 'rubber')
            self.box(local(.076, 0, .213), A, [.023, .14, .134], 'dark')
            for z in [.11, .26]:
                self.cylinder(local(.098, 0, z), local(.104, 0, z), .028, 'bolt')
                self.cylinder(local(.101, 0, z), local(.106, 0, z), .017, 'rubber')

    def occlusion(self):
        # Screen-space ambient term. Confine to adjacent surfaces of the arm.
        depth = self.depth
        y, x = np.nonzero(depth < 20.)
        if not x.size:
            return
        z = depth[y, x]
        cut = self.size - 1
        occluded = np.zeros_like(z)
        for radius in (1.4, 3.5, 7.5):
            a = np.arange(8)*np.pi/4 + radius
            total = np.zeros_like(z)
            for u, v in zip(np.cos(a), np.sin(a)):
                du, dv = np.rint([u*radius*self.ss, v*radius*self.ss]).astype(int)
                d = z - depth[np.clip(y + dv, 0, cut), np.clip(x + du, 0, cut)]
                total += bound((d - .013*radius)/(.025*radius))*bound(1. - d/.62)
            occluded += np.maximum(0., total - 1.65)
        self.image[y, x] *= 1. - occluded[:, None]*(.022 if self.original else .036)

    def render(self, frame, tcp):
        p, R, h, A, w = frame
        self.image = self.lighting(p, R, h, A, w, tcp)
        self.depth = np.full(self.rays.shape[:2], 1e6)
        self.p, self.R = p, R
        self.shadow = shadow(p, h)
        self.arm(tcp, A)
        self.housing(tcp, A)
        self.jaws(tcp, h, A, w)
        angles = np.arange(6)*np.pi/3
        planes = np.c_[np.cos(angles), np.sin(angles), angles*0, angles*0 + np.sqrt(.75)*RADIUS]
        self.convex(p, R, [RADIUS, RADIUS, HEIGHT/2], np.vstack([planes, [0, 0, 1, HEIGHT/2], [0, 0, -1, HEIGHT/2]]), 'red')
        self.occlusion()
        # Optical softness, highlight bloom and sensor response
        shape = (224, 224) if self.original else (448, 448)
        result = cv2.resize(self.image, shape, interpolation=cv2.INTER_AREA)
        sigma = .60 if self.original else .51
        soft = cv2.GaussianBlur(result, (5, 5), sigma)
        glare = cv2.GaussianBlur(np.maximum(result - 201, 0), (13, 13), 2.2)
        soft += glare*(.115 if self.original else .065)
        if self.original:
            # Slightly softer chroma channels in the low resolution camera
            luma = soft @ np.array([.299, .587, .114], dtype=np.float32)
            chroma = soft - luma[..., None]
            soft -= .5*(chroma - cv2.GaussianBlur(chroma, (5, 5), 1.06))
        return np.uint8(np.clip(soft, 0, 255))
