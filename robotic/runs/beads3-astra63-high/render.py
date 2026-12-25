import ctypes
from pathlib import Path
import numpy as np
import cv2
from scene import camera, Camera
from geometry import Mesh, geometry, deck, unit

raster = ctypes.CDLL(str(Path(__file__).with_name('raster.so')))
P = ctypes.c_void_p
I = ctypes.c_int
raster.draw.argtypes = [P, I, I, P, P, I, P, P, P, I, P, I, P]
raster.draw.restype = None
raster.ambient.argtypes = [I, I, I, P, P]
raster.ambient.restype = None


def novel_camera():
    eye = np.array([936., 282., 880.])
    target = np.array([248., 0., 79.])
    fwd = unit(target - eye)
    right = unit(np.cross(fwd, [0, 0, 1]))
    R = np.stack((right, np.cross(fwd, right), fwd))
    return Camera(eye, R, [727., 727.], [319.5, 255.5], (640, 512))


def bristles(arm):
    m = Mesh()
    rng = np.random.default_rng(524 + arm.side)
    # Bundles across the width. Local z=0 is the undeflected tip.
    n = 58
    for i in range(n):
        x = (i - (n - 1)*.5)*98/n
        scatter = rng.uniform(-1.7, 1.7)
        tint = rng.uniform(.96, 1.12)
        col = np.array([306, 301, 293] if not arm.side else [297, 282, 232])*tint
        m.box([x, rng.uniform(-.55, .55), -22.5 + scatter/2], [1.95, 13.4 + rng.uniform(-.8, .8), 45 + scatter], [*col, 20])
    return m


class Models:
    def __init__(self, arms, opt):
        self.arms = arms
        self.opt = opt
        parts = [(deck(), np.eye(3), np.zeros(3))]
        for a in arms:
            parts += geometry(a)
        parts.extend((bristles(a), np.eye(3), np.zeros(3)) for a in arms)
        self.edges = [a.edge(opt, 1).reshape(-1, 2, 3) for a in arms]
        self.count = np.array([m.n for m, _, _ in parts], dtype='i')
        self.transforms = np.zeros((len(arms[0].tip), len(parts), 12), 'f')
        self.v = np.empty((self.count.sum(), 10), 'f')
        tri = []
        j = 0
        self.ends = []
        for i, (m, R, x) in enumerate(parts):
            self.transforms[:, i, :9] = np.asarray(R).reshape(-1, 9)
            self.transforms[:, i, 9:] = x
            self.v[j:j + m.n] = np.vstack(m.v)
            tri.append(np.vstack(m.f) + j)
            if i >= len(parts) - 2:
                q = self.v[j:j + m.n]
                self.ends.append((q, q[:, :6].copy()))
            j += m.n
        self.faces = np.array(np.vstack(tri), dtype='i')

    def update(self, j):
        for a, edges, (v, local) in zip(self.arms, self.edges, self.ends):
            # Let the strands flare and shorten at contact with the table.
            R = a.brush[j]
            p = local[:, :3]
            w = (p[:, :1]/98 + .5)
            u = np.clip(p[:, 2:3]/45 + 1, 0, 1)
            edge = edges[j, 0] + (edges[j, 1] - edges[j, 0])*w
            s = np.clip((20 - edge[:, 2:])/20, 0, 1)*u
            free = a.tip[j] + p @ R.T
            bound = edge + p[:, 1:2]*R[:, 1]*1.48 + p[:, 2:3]*R[:, 2]
            xyz = free + (bound - free)*s
            xyz[:, 2] = np.maximum(.6, xyz[:, 2])
            v[:, :3] = xyz
            v[:, 3:6] = local[:, 3:] @ R.T
        self.tf = self.transforms[j]


def plane(cam, scale):
    W, H = np.multiply(cam.size, scale)
    y, x = np.mgrid[:H, :W].astype('f')
    uv = (np.stack([x, y], -1) + .5)/scale - .5
    xyz = cam.unproject(uv)
    x, y, _ = xyz.transpose(2, 0, 1)
    # Turquoise vinyl, large diffuse light sources and a dark center seam
    noise = np.random.default_rng(1).normal(0, .8, x.shape)
    glow = np.exp(-((x - 65)/161)**2)*np.exp(-((np.abs(y) - 275)/133)**2)
    edge = np.clip((x - 500)/220, 0, 1)**3
    strand = np.exp(-((y + 14)/9)**2)
    s = np.minimum(1.15, (np.abs(y)/358)**1.16)
    blue = 151 + 50*s + 36*glow + 41*edge + np.tanh(y/37)*7 + 12*np.exp(-((x - 445)/131)**2)
    green = 125 + 54*s + 28*glow + 41*edge + 14*np.exp(-((x - 448)/146)**2)
    red = 18 + 55*s + 52*glow + 68*edge + 20*np.exp(-((x - 414)/180)**2)
    col = np.stack([red, green, blue], -1) + (noise - 7*strand)[..., None]
    inside = (x >= -135)&(x < 712)&(abs(y) < 554)
    grid = np.minimum(1, ((x - 290)**2 + (y*.7)**2)/1150000)
    floor = np.array([245., 249., 251.] if cam is camera else [178., 191., 199.]) - (grid[..., None]*[53, 48, 45] if cam is not camera else 0)
    col = np.where(inside[..., None], col, floor)
    depth = np.where(inside, 1/((xyz - cam.eye) @ cam.R[2]), 0.)
    return np.ascontiguousarray(col, dtype='f'), np.ascontiguousarray(depth, dtype='f')

class View:
    def __init__(self, cam, scale):
        self.cam = cam
        self.scale = scale
        self.w, self.h = (int(x*scale) for x in cam.size)
        self.v = np.r_[cam.R.ravel(), cam.eye, cam.f*scale, (cam.c + .5)*scale - .5].astype('f')
        self.base, self.depth = plane(cam, scale)

    def table_light(self, first):
        # Refine the smooth table illumination from exposed blue areas in the input.
        # The arm, grains, frame and markers are excluded from the measurement.
        rgb = first.astype('f')
        r, g, b = cv2.split(rgb)
        blue = ((b - r > 69)&(g - r > 54)&(g > 103)&(b > 125)&(b > g + 6)&(g < 212)).astype('uint8')
        blue[:6] = 0
        blue[190:] = 0
        good = cv2.erode(blue, np.ones((6, 6), 'uint8')).astype('f')
        residual = (rgb - cv2.resize(self.base, self.cam.size, interpolation=cv2.INTER_AREA)).clip(-33, 33)
        gain = cv2.GaussianBlur(good, (0, 0), 5)
        bias = cv2.GaussianBlur(residual*good[..., None], (0, 0), 5)
        self.base += cv2.resize(bias/(.10 + gain[..., None]), (self.w, self.h))

    def shadow(self, m, j, beads):
        # Multiple approximate penumbrae projected onto the work surface
        w, h = self.w//2, self.h//2
        u = self.scale/2
        def project(p):
            return np.rint((self.cam.project(p) + .5)*u - .5).astype('i')
        q = np.zeros((h, w), 'f')
        t = np.zeros_like(q)
        xy = beads[:, :3].copy()
        xy[:, 2] = 0
        b = project(xy)
        ix, iy = b.T
        ok = (ix >= 0)&(ix < w)&(iy >= 0)&(iy < h)
        q[iy[ok], ix[ok]] = 1
        size = 2 if self.cam is camera else 3
        field = cv2.dilate(q, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size*2 + 1, size*2 + 1)))
        bead_shadow = cv2.GaussianBlur(field, (0, 0), size*.65)
        dark = .30*bead_shadow
        for a, e in zip(m.arms, m.edges):
            p = e[j].copy()
            p[:, 1] -= .13*np.maximum(p[:, 2], 0)
            p[:, 2] = 0
            q = project(p)
            z = max(0, e[j, :, 2].mean())
            cv2.line(t, q[0], q[1], .32*np.exp(-z/38) + .05, 12)
        dark += cv2.GaussianBlur(t, (0, 0), 3.6)
        t.fill(0)
        for a in m.arms:
            pts = np.stack([a.hand[j], a.hand[j] - a.wrist[j, :, 2]*140, a.tip[j]])
            pts[:, 0] += .09*pts[:, 2]
            pts[:, 1] -= .19*pts[:, 2]
            pts[:, 2] = 0
            q = project(pts)
            cv2.line(t, q[0], q[1], .32, 52)
            cv2.line(t, q[0], q[2], .17, 32)
        dark += .68*cv2.GaussianBlur(t, (0, 0), 19)
        # Diffuse red reflected light between grains.
        bounce = bead_shadow*cv2.GaussianBlur(field, (0, 0), size*1.4)
        return (cv2.resize(np.maximum(.33, 1 - dark), (self.w, self.h)),
                cv2.resize(bounce, (self.w, self.h)))

    def draw(self, m, j, beads):
        attenuation, red = self.shadow(m, j, beads)
        frame = self.base*attenuation[:, :, None]
        frame[:, :, 0] += red*65
        frame[:, :, 1] *= 1 - red*.64
        frame[:, :, 2] *= 1 - red*.45
        depth = self.depth.copy()
        raster.draw(self.v.ctypes.data, self.w, self.h, depth.ctypes.data, frame.ctypes.data,
                    len(m.count), m.count.ctypes.data, m.tf.ctypes.data, m.v.ctypes.data,
                    len(m.faces), m.faces.ctypes.data, len(beads), beads.ctypes.data)
        raster.ambient(self.w, self.h, self.scale, depth.ctypes.data, frame.ctypes.data)
        img = cv2.resize(frame, self.cam.size, interpolation=cv2.INTER_AREA)
        if self.cam is camera:
            img = cv2.GaussianBlur(img, (3, 3), .58)
        else:
            img -= .68*np.maximum(0, img - 220)
        return img.clip(0, 255).astype(np.uint8)


def bead_style(g):
    beads = np.empty((len(g), 5), dtype='f')
    r = np.random.default_rng(941)
    beads[:, 2] = g[:, 2] + r.uniform(0, 1.8, len(g))
    beads[:, 3] = g[:, 2]*1.28
    beads[:, 4] = r.uniform(.85, 1.13, len(g))
    return beads


def visibility(m):
    """Depth test against robot parts at camera resolution, before chroma sampling."""
    w, h = camera.size
    v = np.r_[camera.R.ravel(), camera.eye, camera.f, camera.c].astype('f')
    z = np.empty((h, w), 'f')
    rgb = np.empty((h, w, 3), 'f')
    y, x = np.mgrid[:h, :w]
    plane_depth = 1/((camera.unproject(np.stack([x, y], -1), 3) - camera.eye) @ camera.R[2])
    for j in range(len(m.transforms)):
        m.update(j)
        z.fill(0)
        raster.draw(v.ctypes.data, w, h, z.ctypes.data, rgb.ctypes.data,
                    len(m.count), m.count.ctypes.data, m.tf.ctypes.data, m.v.ctypes.data,
                    len(m.faces), m.faces.ctypes.data, 0, None)
        yield (z > plane_depth).reshape(h//2, 2, w//2, 2).sum((1, 3)) >= 2


def video(path, models, grains, pos, cam, scale, first=None):
    import imageio_ffmpeg
    out = imageio_ffmpeg.write_frames(str(path), cam.size, fps=10, codec='libx264',
            pix_fmt_in='rgb24', pix_fmt_out='yuv420p', macro_block_size=1, quality=None,
            output_params=['-threads', '1', '-filter_threads', '1', '-preset', 'fast', '-crf', '15'])
    view = View(cam, scale)
    if cam is camera and first is not None:
        view.table_light(first)
    b = bead_style(grains)
    out.send(None)
    try:
        for j, xy in enumerate(pos):
            b[:, :2] = xy
            models.update(j)
            out.send(view.draw(models, j, b))
    finally:
        out.close()
