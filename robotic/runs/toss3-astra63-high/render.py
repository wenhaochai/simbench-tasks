import ctypes as ct
from pathlib import Path
import numpy as np
import cv2
import imageio_ffmpeg

from geometry import block, build_arm, unit, Mesh

# Surveyed locations of the circular table markings in the arm frame.
MARKS = np.array([[483, 107], [299, 94], [414, 42], [442, 41], [343, 41], [376, 41], [284, 40], [313, 43], [251, 31], [230, 28], [413, 8], [444, 10], [205, 24], [348, 8], [381, 9], [284, 7], [313, 9], [446, -14], [258, 2], [413, -17], [211, -5], [233, -3], [384, -21], [287, -23], [315, -23], [350, -25], [451, -41], [261, -31], [413, -44], [239, -36], [211, -39], [380, -54], [322, -56], [352, -57], [450, -65], [293, -58], [266, -62], [415, -74], [240, -64], [385, -78], [215, -70], [355, -84], [296, -84], [326, -86], [243, -88], [266, -88], [219, -90]])


def alternate(cam):
    from copy import copy
    c = copy(cam)
    c.eye = np.array([-65., -640., 600.])
    c.center = np.array([319.5, 239.5])
    c.k = 0.
    c.f = 710.
    forward = unit([240, -31, 89]-c.eye)
    right = unit(np.cross(forward, [0, 0, 1]))
    c.axes = np.column_stack((right, np.cross(forward, right), forward))
    return c


def backdrop(cam, novel, first):
    # A matte wall and satin laminate table. Fit the white balance to the
    # uncluttered portion of the input. No robot or blocks in this pass.
    y, x = np.mgrid[:480, :640].astype(np.float32)
    seam = cam.project([[-350, 400, 0], [980, 400, 0]])
    distance = y-(seam[0, 1]+(x-seam[0, 0])*(seam[1, 1]-seam[0, 1])/(seam[1, 0]-seam[0, 0]))
    vignette = ((x-315)/336)**2
    wall = np.array([156., 150., 142.])+np.stack([-.012*y-10*vignette, -.017*y-11*vignette, -.03*y+12*vignette], -1)
    wall -= np.maximum(0, x-545)[:, :, None]*.095
    wall += np.maximum(0, 86-y)[:, :, None]*.066
    table = np.array([120., 128., 135.])+np.stack([-.046*distance+.015*(x-310), .014*distance+.017*(x-310), .045*distance+.007*(x-310)], -1)
    table -= vignette[:, :, None]*3
    if novel:
        table += 4
        wall += 4
        table -= np.exp(-np.maximum(distance, 0.)*.018)[:, :, None]*11
    else:
        wall -= np.maximum(0, 13-x)[:, :, None]*1.6
        wall += np.clip(np.median(first[35:255, 280:600]-wall[35:255, 280:600], (0, 1)), -12, 12)
        table += np.clip(np.median(first[320:480, 225:605]-table[320:480, 225:605], (0, 1)), -10, 10)
        table -= np.maximum(0, x-545)[:, :, None]*.035
    if novel:
        o = cam.project([43, 0, 0])
        dx = x-o[0]
        dy = y-o[1]
        table -= np.exp(-((dx/46)**2+(dy/32)**2))[:, :, None]*45
    table += np.random.default_rng(8).normal(0, .95, x.shape)[:, :, None]
    blend = 1/(1+np.exp(np.clip(-distance/(1.1 if novel else 3), -40, 40)))
    im = np.uint8((table*blend[:, :, None]+wall*(1-blend[:, :, None])).clip(0, 255))
    # Draw the rings as concentric, foreshortened circles.
    surface = cv2.resize(im, (1920, 1440), interpolation=cv2.INTER_LINEAR)
    t = np.arange(32)*np.pi/16
    for i, (x0, y0) in enumerate(MARKS):
        for radius, color in [(3.56, (45, 44, 47)), (1.86, (173, 178, 184)), (.81, (117, 131, 141))]:
            pts = np.c_[x0+np.cos(t)*radius, y0+np.sin(t)*radius, np.zeros_like(t)]
            q = np.int32(np.round(3*cam.project(pts)+1))
            cv2.fillConvexPoly(surface, q, color, cv2.LINE_AA)
    return cv2.resize(surface, (640, 480), interpolation=cv2.INTER_AREA)


def blur(img, sigma):
    small = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma*.5), (640, 480))


class Draw:
    def __init__(self, p, boxes, cam, novel=False, first=None):
        self.cam = alternate(cam) if novel else cam
        c = self.cam
        self.bg = backdrop(c, novel, first) if first is not None else None
        self.novel = novel
        self.scale = 2
        s = self.scale
        self.par = np.r_[c.eye, c.axes.T.ravel(), s*c.f, s*(c.center+.5)-.5, c.k]
        w, h = self.w, self.h = 640*s, 480*s
        self.depth = np.empty((h, w), np.float32)
        self.obj = np.empty((h, w), np.uint8)
        self.rgb = np.empty((h, w, 3), np.uint8)
        self.shadow = np.empty((4, h, w), np.uint8)
        self.arm = build_arm(p)
        self.blocks = [block(b[3], i != 0) for i, b in enumerate(boxes)]
        self.boxes = boxes
        self.identity = np.r_[np.zeros(3), np.eye(3).ravel()]
        lib = ct.CDLL(str(Path(__file__).with_name('draw.so')))
        self.draw = lib.draw
        integer = ct.c_int
        buf = np.ctypeslib.ndpointer(flags='C_CONTIGUOUS')
        self.draw.argtypes = [integer, integer, buf, buf, buf, buf, buf, integer, buf, buf, integer, integer, integer]
        self.draw.restype = None
        if first is not None:
            self.maps = np.empty((5, 920, 1260), np.float32)
            self.tmp = np.empty((920, 1260), np.uint8)
            self.light = lib.light_maps
            self.light.argtypes = [buf, buf, integer, buf, buf]
            self.light.restype = None
            self.shade = lib.illumination
            self.shade.argtypes = [integer, integer, buf, buf, buf, buf, buf]
            self.shade.restype = None

    def cable(self, arms):
        # Flexible section between the forearm and shoulder wiring harness.
        a = arms[3]
        b = arms[7]
        plug = a[:3]+np.array([21, -8, -13]) @ a[3:].reshape(3, 3)
        inlet = b[:3]+np.array([-9, -22, -29]) @ b[3:].reshape(3, 3)
        pts = np.array([plug, plug+[1, 0, -15], .73*plug+.27*inlet+[11, -8, -59],
                      .35*plug+.65*inlet+[5, -10, -43], inlet])
        m = Mesh()
        m.tube(pts, 1.5, (38, 24, 35, 16), steps=34)
        m.tube(pts+[0, -1, 0], .53, (30, 21, 111, 5), steps=34)
        return m.build()

    def raster(self, arms, states, mask):
        self.depth.fill(1e6)
        self.obj.fill(0)
        if not mask:
            self.rgb.fill(0)
            self.shadow.fill(0)
            self.maps.fill(1e6)
        def draw_one(mesh, tf, idx, layer):
            if not mask: self.light(self.maps, self.tmp, len(mesh), mesh, tf)
            self.draw(self.w, self.h, self.par, self.depth, self.obj, self.rgb, self.shadow, len(mesh), mesh, tf, idx, mask, layer)
        if not mask: draw_one(self.cable(arms), self.identity, 3, -1)
        for i, mesh in enumerate(self.blocks): draw_one(mesh, states[i, :12], i+1, i)
        for part, mesh in self.arm:
            tf = self.identity if part < 0 else arms[part]
            draw_one(mesh, tf, 3, 2 if part in (0, 1, -1, 7) else 3)

    def mask(self, arms, states):
        self.raster(arms, states, True)
        ids = (self.obj == 1).astype('uint8')*255
        return cv2.resize(ids, (640, 480), interpolation=cv2.INTER_AREA) >= 128

    def render(self, arms, states):
        self.raster(arms, states, False)
        self.shade(self.w, self.h, self.par, self.depth, self.obj, self.rgb, self.maps)
        shade = np.zeros((480, 640), dtype=np.float32)
        reflect = np.zeros((480, 640, 3), dtype=np.uint8)
        for i, box in enumerate(self.boxes):
            x, y, z = states[i, :3];L = box[3];height = max(0., z-L/2)
            shade += blur(self.shadow[i], 1.65+height*.19)*(.24/255)
            # Local occlusion and a diffuse reflection on the support plane
            if height < 35:
                pc = self.cam.project([x, y, 0])
                u, v = pc.round().astype(int)
                size = int(np.linalg.norm(self.cam.project([x+L*.59, y, 0])-pc))
                frac = np.exp(-height*.092)
                dot = np.zeros((480, 640), np.uint8)
                cv2.ellipse(dot, (u, v), (size, max(2, int(size*(.72 if self.novel else .32)))), 0, 0, 360, 255, -1)
                shade += blur(dot, 3)*(.31/255*frac)
                cv2.ellipse(reflect, (u, v+size//2), (size, size), 0, 0, 360, (int(27*frac), int(21*frac), int((1 if i == 0 else 16)*frac)), -1)
        shade += blur(self.shadow[2], 7)*(.21/255)
        shade += blur(self.shadow[3], 17)*(.17/255)
        bg = cv2.subtract(self.bg, blur(reflect, 12))
        alpha = cv2.resize((self.obj == 0).astype('uint8')*255, (640, 480), interpolation=cv2.INTER_AREA)
        trans = (alpha*(1/255.)*(1-np.minimum(shade, .72))).astype(np.float32)
        background = cv2.multiply(bg, cv2.merge([trans]*3), dtype=cv2.CV_8U)
        fg = cv2.resize(self.rgb, (640, 480), interpolation=cv2.INTER_AREA)
        return cv2.add(background, fg)


def encode(out, states, arm_frames, cam, boxes, p, first, sampling):
    # Integrate sub-exposures at actual physics steps during rapid movement.
    for novel, name in [(False, 'camera'), (True, 'novel')]:
        draw = Draw(p, boxes, cam, novel, first)
        video = imageio_ffmpeg.write_frames(str(out/(name+'.mp4')), (640, 480), fps=30, pix_fmt_in='bgr24',
                codec='libx264', quality=None, output_params=['-threads', '1', '-crf', '16', '-preset', 'veryfast'])
        video.send(None)
        try:
            for t in range(0, len(states), sampling):
                before = max(t-sampling, 0)
                after = min(t+sampling, len(states)-1)
                displacement = np.linalg.norm(arm_frames[after, :, :3]-arm_frames[before, :, :3], axis=1).max()
                rotation = 20*np.linalg.norm(arm_frames[after, :, 3:]-arm_frames[before, :, 3:], axis=1).max()
                speed = np.max(np.linalg.norm(states[t, :, 12:15], axis=-1))/30
                motion = max(displacement*.5, rotation, speed)
                samples = 1 if motion < 3.25 else 3 if motion < 9 or novel else 7
                if t == 0 or t == len(states)-1: samples = 1
                if samples == 1: im = draw.render(arm_frames[t], states[t])
                else:
                    radius = int(round((.12 if novel else .3)*sampling))
                    accum = np.zeros((480, 640, 3), np.float32)
                    for offset in np.rint(np.linspace(-radius, radius, samples)).astype(int):
                        accum += draw.render(arm_frames[t+offset], states[t+offset])
                    im = cv2.convertScaleAbs(accum, alpha=1/samples)
                video.send(cv2.GaussianBlur(im, (5, 5), .48 if novel else .8).tobytes())
        finally: video.close()
