"""Software rendering, with the same depth test as for the segmentation."""
import numpy as np
import cv2
import imageio_ffmpeg
from scene import Camera, cam
from models import (kitchen, GRIP, ALUM, STEEL, CHROME, TRIM, GRAY, INNER, GLASS,
                    HOT, ENAMEL, WALL, SIDE, WHITE, RUBBER, BLACK, BAND, WOOD,
                    RING, IVORY, TOP)
from raster import Buffer, unit

# Linear combination of diffuse and highlight terms, in display RGB
colors = np.array([
 [49, 61, 67], [132, 169, 184], [98, 135, 151], [159, 188, 192], [216, 187, 166], [226, 194, 164],
 [218, 227, 242], [29, 36, 45], [70, 74, 82], [140, 140, 144], [77, 87, 97], [61, 66, 74], [232, 230, 222], [105, 112, 120],
 [232, 198, 166], [46, 57, 63], [38, 45, 54], [149, 55, 55], [103, 104, 97], [113, 119, 128], [40, 43, 48], [156, 158, 162], [247, 243, 246], [62, 59, 64], [161, 137, 116]
], np.float32)
spec = np.array([0, 18, 7, 44, 28, 38, 43, 14, 8, 68, 28, 23, 25, 51, 11, 0, 11, 12, 9, 84, 5, 125, 19, 9, 2], np.float32)
shine = np.array([1, 24, 14, 33, 29, 49, 9, 27, 40, 38, 22, 26, 15, 49, 22, 10, 15, 11, 9, 33, 27, 38, 26, 34, 12], np.float32)
LIGHTDIR = unit(np.array([-.29, -.49, 1.0]))

# Orthographic visibility from samples on a large ceiling light
class Shadow:
    def __init__(self, count=19):
        self.buf = Buffer(cam, 2)
        self.s = self.buf.width/10
        a = np.arange(count)*2.39996323
        self.dirs = LIGHTDIR[:2]/LIGHTDIR[2]+np.stack([np.cos(a), np.sin(a)], axis=-1)*np.sqrt(np.arange(count)[:, None]/count)*.36

    def coords(self, p):
        return np.column_stack(((p[:, :2]-[3.4, 2.9])*self.s+self.buf.width/2, p[:, 2]*self.s)).astype(np.float32)

    def map(self, mesh):
        v, n, f, m = mesh
        coords = self.coords(v)
        maps = []
        for d in self.dirs:
            xy = coords[:, :2]-coords[:, 2:]*d
            maps.append(self.buf.zbuffer(xy, v[:, 2]+8, f, m)[0].ravel())
        return maps

    def apply(self, maps, coords, z):
        u, v, h = np.ascontiguousarray(coords.T)
        a = np.zeros_like(u)
        w = self.buf.width
        for sm, (dx, dy) in zip(maps, self.dirs.astype(np.float32)):
            x = (u+.5-dx*h).astype(np.int32)
            y = (v+.5-dy*h).astype(np.int32)
            idx = (x+w*y).clip(0, w*w-1)
            a += np.minimum(1, np.maximum(0, (sm[idx]-z-8.043)*13))
        return a/len(maps)

def shade(camera, labels, info):
    y, x, n, pos = info
    m = labels[y, x]
    eye = unit(camera.eye-pos)
    n = np.where(((n*eye).sum(1) < 0)[:, None], -n, n)
    diffuse = (n @ LIGHTDIR).clip(0, 1)
    hemi = n[:, 2]*.5+.5
    front = (-n[:, 1]).clip(0, 1)
    value = .602+.208*hemi+.26*diffuse+.133*front
    refl = 2*(eye*n).sum(1)[:, None]*n-eye
    highlight = np.maximum(refl @ LIGHTDIR, 0)**(shine[m]*.58)
    highlight += .57*np.maximum(refl @ unit(np.array([.78, -.91, .25])), 0)**(shine[m]*.64)
    # Broad white light panels reflected by brushed metal
    metal = np.isin(m, [ALUM, STEEL, CHROME, TRIM, GRAY])
    panel = (np.abs(refl[:, 2]-.19)*8).clip(0, 1)
    highlight += metal*(.47*(1-panel)+.56*np.maximum(0, refl[:, 2])**10)
    value[metal] *= .78+.19*(1+refl[metal, 2])
    value[m == INNER] *= .94
    value[m == GLASS] *= 1.17
    value[m == HOT] *= 1.19
    value[m == ENAMEL] *= 1.03
    wall = m == WALL
    value[wall] = .91+.17*np.clip(pos[wall, 2]*.4, 0, 1)
    value[m == SIDE] *= 1.06+.26*np.exp(-np.square((pos[m == SIDE, 1]-2.72)*9))
    value[m == WHITE] *= 1.085
    value[m == STEEL] *= 1.31
    value[m == RUBBER] *= 1.09
    value[m == BLACK] *= 1.24
    rgb = colors[m]*value[:, None]+(highlight*spec[m])[:, None]
    # Cool window and warm counter reflected in the enamel and metal
    shine_x = refl[:, 0]
    streak = np.exp(-np.square((shine_x+.31)*5.8))
    rgb += (streak*(12*(m == ENAMEL)+23*(m == BAND)+19*(m == WHITE)+26*metal))[:, None]
    under = (m == ENAMEL) & (refl[:, 2] < 0)
    rgb[under] += np.array([16, 10, 5])*np.abs(refl[under, 2:3])
    # ambient occlusion in concave surfaces and under the faucet
    X, Y, Z = pos.T
    sink = np.isin(m, [ALUM, CHROME]) & (Z < TOP+.03) & (Y > 1.5)
    rgb[sink] *= np.clip(.98+(Z[sink, None]-TOP)*.32, .65, .99)
    floor = (m == WOOD) | (m == GLASS)
    rgb[floor] *= (1-.23*np.exp(-((X[floor]-5.25)**2+(Y[floor]-4.3)**2)*4)-.19*np.exp(-np.square((Y[floor]-4.86)*2)))[:, None]
    rgb[m == WOOD] += np.sin(pos[m == WOOD, 1:2]*99+np.sin(pos[m == WOOD, 0:1]*6))*2.2
    rgb += np.array([3, 5, 8])
    if camera is cam:
        # Mild veiling glare in the original lens
        rgb += np.array([4, 5, 5])
    return rgb.astype(np.float32)

class View:
    def __init__(self, camera, static, shadow, first=None, mask=None, scale=3):
        self.buf = Buffer(camera, scale)
        self.camera = camera
        self.shadow = shadow
        self.original = first is not None
        z, lab, info = self.buf.render(static)
        self.depth = z
        y, x, N, P = info
        base = np.zeros((*z.shape, 3), np.float32)
        base[:] = [48, 59, 66]
        base[y, x] = shade(camera, lab, info)
        if first is None:
            ao = shadow.apply(shadow.baked, shadow.coords(P), P[:, 2])
            base[y, x] *= 1-.26*ao[:, None]
            # diffuse fill reflected from the walls of the kitchen
            base *= 1-.08*((np.indices(z.shape)[1][:, :, None]/len(z)-.52)**2*3)
        self.floor = np.isin(lab, [WOOD, GLASS, RING, HOT, ALUM, CHROME, IVORY, SIDE])
        l = self.floor[y, x]
        self.coords = shadow.coords(P[l])
        self.h = P[l, 2].astype(np.float32)
        self.receivers = P[l].astype(np.float32)
        self.base = base
        self.alpha = None
        if first is not None:
            # Clean plate from input. Replace occluded and shadowed areas by the 3D set.
            yy, xx = np.mgrid[:224, :224]
            region = ((yy < 65) & (xx < 52)) | cv2.dilate(mask.astype('uint8'), np.ones((15, 21), np.uint8)).astype(bool)
            region |= (yy < 96) & (xx < 92) & (yy < 73+xx*.28) & (yy > 60)
            alpha = cv2.GaussianBlur(region.astype(np.float32), (0, 0), 2.)
            alpha = cv2.resize(alpha, z.shape)[:, :, None]
            self.alpha = alpha
            plate = first[:, :, ::-1].astype(np.float32)
            plate += .49*(plate-cv2.GaussianBlur(plate, (5, 5), .94))
            self.plate = cv2.resize(plate, z.shape, interpolation=cv2.INTER_CUBIC)

    def frame(self, mesh, sm):
        z, m, info = self.buf.render(mesh)
        y, x, N, P = info
        vis = z[y, x] > self.depth[y, x]
        rgb = shade(self.camera, m, info)
        sh = self.shadow.apply(sm, self.shadow.coords(P), P[:, 2])
        rgb *= 1-sh[:, None]*np.where(m[y, x, None] <= GRIP, .25, .075)
        # Light bouncing off the counter is weaker deep inside the sink.
        pot = m[y, x] <= GRIP
        rgb[pot] *= 1-.24*np.clip((TOP-P[pot, 2:3])*1.4, 0, 1)
        area = self.base.copy()
        if self.original:
            area = self.alpha*area+(1-self.alpha)*self.plate
        sh = self.shadow.apply(sm, self.coords, self.h)
        factor = np.zeros_like(self.depth)
        # Contact shadow from the bowl, strongest near the receiving surface.
        bowl = mesh[0][mesh[2][mesh[3] <= GRIP].ravel()]
        center = (np.min(bowl,axis=0)+np.max(bowl,axis=0))*.5
        distance = np.sum((self.receivers[:, :2]-center[:2])**2,axis=1)
        penumbra = np.exp(-np.square((bowl[:,2].min()-self.h)*4))
        sh += (1-sh)*penumbra*np.clip((.49-distance)*2.8,0,.76)
        factor[self.floor] = sh
        factor = .38*cv2.GaussianBlur(factor, (13, 13), 2.2)+.62*factor
        area *= 1-.41*factor[:, :, None]
        area[y[vis], x[vis]] = rgb[vis]
        size = 224 if self.original else 448
        frame = cv2.resize(area, (size, size), interpolation=cv2.INTER_AREA)
        frame = cv2.GaussianBlur(frame, (5, 5), .53 if self.original else .49)
        if self.original:
            frame += .084*cv2.GaussianBlur(np.maximum(0, frame-184), (0, 0), 1.75)
        return np.clip(frame, 0, 255).astype(np.uint8)

def alternate():
    camera = Camera(.81, .747, 0, 391)
    camera.t = np.array([0, 0, 14.55])-camera.R @ np.array([3.47, 2.78, 1.03])
    camera.eye = -camera.t @ camera.R
    return camera

def render_both(out, first, mask, x, traj, objects):
    shadow = Shadow()
    static = kitchen()
    shadow.baked = shadow.map(static)
    views = [View(cam, static, shadow, first, mask), View(alternate(), static, shadow)]
    writers = []
    for name, n in [('camera', 224), ('novel', 448)]:
        stream = imageio_ffmpeg.write_frames(str(out/(name+'.mp4')), (n, n), fps=5, quality=9, codec='libx264', output_params=['-threads', '1', '-filter_threads', '1'])
        stream.send(None)
        writers.append(stream)
    try:
        for state, q in zip(x, traj):
            mesh = objects.dynamic(state, q)
            sm = shadow.map(mesh)
            for view, writer in zip(views, writers):
                writer.send(np.ascontiguousarray(view.frame(mesh, sm)))
    finally:
        for writer in writers:
            writer.close()
