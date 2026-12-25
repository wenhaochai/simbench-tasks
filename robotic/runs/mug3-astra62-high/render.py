import ctypes
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scene import (BASE_H, CAM_R, CENTER, FLOOR, FOCAL, ORIGIN, PEG_R, POST_H,
                   branch_axes, foot_ring, post_ring, project, yawrot)
from physics import PAD_RAKE
from meshes import Mesh, tube, rect, unit, mug_mesh
from robot import robot_meshes, jaw_mesh, cable_mesh, fk
_lib = ctypes.CDLL(str(Path(__file__).with_name('raster.so')))
_ptr = ctypes.c_void_p
_lib.draw.argtypes = [_ptr, _ptr, ctypes.c_int, ctypes.c_uint8, ctypes.c_int, ctypes.c_int, _ptr, _ptr, _ptr]
_lib.draw.restype = None
I = np.eye(3)
ZERO = np.zeros(3)
LIGHT = unit(np.array([-0.42, 0.1, 0.9]))
FILL = unit(np.array([0.6, 0.4, 0.6]))

class Camera:

    def __init__(self, pos, rot, f, center):
        self.pos, self.rot, self.f, self.center = (pos, rot, f, center)

    def project(self, points):
        v = (points - self.pos) @ self.rot.T
        return (v[:, :2] * (self.f / np.maximum(v[:, 2:], 0.001)) + self.center, v[:, 2])

    def rays(self):
        y, x = np.mgrid[:360, :640]
        return np.dstack([(x - self.center[0]) / self.f, (y - self.center[1]) / self.f, np.ones(x.shape)]) @ self.rot
REAL = Camera(ORIGIN, CAM_R, FOCAL, CENTER)

def lookat(eye, target, f):
    eye, target = (np.array(eye), np.array(target))
    forward = unit(target - eye)
    right = unit(np.cross(forward, [0, 0, 1]))
    up = np.cross(forward, right)
    return Camera(eye, np.array([right, up, forward]), f, np.array([319.5, 179.5]))

class Buffer:

    def __init__(self, color=None):
        self.depth = np.full((360, 640), 1000000.0, np.float32)
        self.ids = np.zeros((360, 640), np.uint8)
        self.rgb = color

    def copy(self):
        b = object.__new__(Buffer)
        b.depth = self.depth.copy()
        b.ids = self.ids.copy()
        b.rgb = None if self.rgb is None else self.rgb.copy()
        return b

def draw(buf, cam, mesh, rot, pos, label, rgb=True):
    v, n, c, f = mesh
    v = v @ rot.T + pos
    uv, z = cam.project(v)
    if z.max() < 0.015 or uv[:, 0].max() < 0 or uv[:, 0].min() > 639 or (uv[:, 1].max() < 0) or (uv[:, 1].min() > 359):
        return
    data = np.empty((len(v), 6), np.float32)
    data[:, :2] = uv
    data[:, 2] = z
    shade = rgb and buf.rgb is not None
    if shade:
        n = n @ rot.T
        d = n @ LIGHT
        ev = unit(cam.pos - v)
        gloss = np.maximum(0, np.sum(unit(ev + LIGHT) * n, axis=1)) ** 18
        light = 0.63 + 0.4 * np.maximum(0, d) + 0.13 * np.maximum(0, n @ FILL) + 0.055 * n[:, 2]
        if label==1:
            # Diffuse transmission through the thin lime plastic fills the shadows.
            light = .84+.20*np.maximum(0,d)+.075*np.maximum(0,n@FILL)+.075*n[:,2]
        col = c * light[:, None] + (0.17 * gloss)[:, None]
        data[:, 3:] = 255 * col[:, ::-1]
    _lib.draw(data.ctypes.data, f.ctypes.data, len(f), label, 640, 360, buf.depth.ctypes.data, buf.ids.ctypes.data, buf.rgb.ctypes.data if shade else None)

def wood_mesh():
    m = Mesh()
    for levels, color in [([foot_ring(0), foot_ring(BASE_H - 0.0015), foot_ring(BASE_H) * [0.987, 0.987, 1]], [0.93, 0.79, 0.53]), ([post_ring(BASE_H), post_ring(POST_H - 0.002), post_ring(POST_H) * [0.94, 0.94, 1]], [0.81, 0.63, 0.36])]:
        for lower, upper in zip(levels, levels[1:]):
            for j in range(len(lower)):
                m.poly([lower[j - 1], lower[j], upper[j], upper[j - 1]], color)
        m.poly(levels[-1], color)
    for start, end in branch_axes():
        tube(m, start, end, PEG_R, [0.91, 0.78, 0.52], PEG_R * 0.85, 24)
    return m.finish()

def bench_mesh():
    m = Mesh()
    frame = [0.18, 0.25, 0.27]
    blue = [0.19, 0.31, 0.39]
    rect(m, [-0.595, -0.068, -0.025], [0.955, 0.553, 0.023], blue)
    for x in [-1.49, 0.302]:
        for y in [-0.577, 0.44]:
            tube(m, [x, y, -0.79], [x, y, -0.04], 0.034, frame, n=24)
            tube(m, [x, y, -0.8], [x, y, -0.78], 0.044, [0.14, 0.14, 0.14])
        rect(m, [x, -0.068, -0.12], [0.026, 0.53, 0.045], blue)
    for y in [-0.577, 0.44]:
        rect(m, [-0.595, y, -0.091], [0.9, 0.026, 0.045], frame)
    rect(m, [-0.825, -0.135, 0.001], [0.721, 0.478, FLOOR - 0.001], [0.36, 0.35, 0.32])
    return m.finish()

def clean_image(im, mask, tree_mask, arm_mask):
    # Use nearby mat texture in the footprint and soft contact shadow left
    # behind the cup. All source pixels come from the supplied first image.
    footprint = cv2.dilate(mask.astype('uint8'), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
    surround = cv2.dilate(footprint, np.ones((11, 11), np.uint8)).astype(bool) & ~footprint.astype(bool)
    bad = (tree_mask > 0) | (arm_mask > 0) | (footprint > 0)
    rows, cols = np.where(footprint)
    y, x = np.where(surround)
    best, shift = (np.inf, None)
    for dx in [-92, -72, -48, 0, 48, 72, 92]:
        for dy in [-64, -36, 0, 36, 64]:
            if cols.min() + dx < 1 or cols.max() + dx >= im.shape[1] - 1 or rows.min() + dy < 1 or (rows.max() + dy >= im.shape[0] - 1):
                continue
            if bad[rows + dy, cols + dx].mean() > 0.02:
                continue
            xx = np.clip(x + dx, 0, im.shape[1] - 1)
            yy = np.clip(y + dy, 0, im.shape[0] - 1)
            diff = im[yy, xx].astype(float) - im[y, x]
            cost = np.minimum(np.abs(diff), 45).mean()
            if cost < best:
                best, shift = (cost, (dy, dx))
    if shift is None:
        bg = cv2.inpaint(im, footprint, 6, cv2.INPAINT_TELEA)
    else:
        patch = np.roll(im, (-shift[0], -shift[1]), axis=(0, 1))
        alpha = cv2.GaussianBlur(footprint.astype(np.float32), (0, 0), 2.2)[:, :, None]
        bg = np.uint8(im * (1 - alpha) + patch * alpha)
    a = cv2.dilate(arm_mask, np.ones((5, 5), np.uint8))
    bg = cv2.inpaint(bg, a, 4, cv2.INPAINT_TELEA)
    # A second clean plate serves as a projective texture for the alternate view.
    tm = cv2.dilate(tree_mask, np.ones((11, 11), np.uint8))
    pl = cv2.inpaint(bg, tm, 7, cv2.INPAINT_TELEA)
    return (bg, pl)

def sample_pixels(image, uv):
    x = np.clip(uv[:,0],0,image.shape[1]-1)
    y = np.clip(uv[:,1],0,image.shape[0]-1)
    x0,y0 = x.astype(int),y.astype(int)
    x1 = np.minimum(x0+1,image.shape[1]-1)
    y1 = np.minimum(y0+1,image.shape[0]-1)
    a,b = x-x0,y-y0
    if image.ndim==3:
        a,b = a[:,None],b[:,None]
    return ((1-b)*((1-a)*image[y0,x0]+a*image[y0,x1])
             + b*((1-a)*image[y1,x0]+a*image[y1,x1]))


class SceneRenderer:

    def __init__(self, im, mask, tree, initial, render):
        self.start = initial[:2]
        self.tree = tree
        self.wood = wood_mesh()
        self.arm = robot_meshes()
        self.jaws = [jaw_mesh(s, PAD_RAKE) for s in [1, -1]]
        self.cup = mug_mesh()
        self.render = render
        pos, angle = tree
        buf = Buffer()
        draw(buf, REAL, self.wood, yawrot(angle), pos, 2, False)
        # The real camera supplies an additional measurement of the static
        # outlines. Associate the wood pixels with the depth of the close 3D fit.
        wood_fit = buf.ids == 2
        b, g, r = im.astype(float).transpose(2, 0, 1)
        wood = (r > b + 20) & (g > b + 10) & (r > 105) & (r > g + 3)
        roi = cv2.dilate(wood_fit.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
        wood &= roi & ((g>153) | ((r-b>64) & (g>111)))
        nearest = cv2.erode(buf.depth, np.ones((3, 3), np.uint8))
        buf.depth[wood & ~wood_fit] = nearest[wood & ~wood_fit]
        buf.depth[~wood] = 1000000.0
        buf.ids[:] = wood * 2
        self.fixed = buf
        if render:
            base = Buffer()
            Tf = fk(initial[-1])
            for j in range(1, 7):
                draw(base, REAL, self.arm[j], Tf[j][:3, :3], Tf[j][:3, 3], 3, False)
            bg, plate = clean_image(im, mask, wood.astype('uint8'), (base.ids > 0).astype('uint8'))
            buf.rgb = bg
            self.cam2 = lookat([-1.62, 0.53, 0.93], [-0.43, -0.17, 0.385], 452)
            self.first = im.copy()
            self.novel = self.make_novel(plate)
            self.reference_links = Tf
            self.base_source = Buffer(np.zeros_like(im))
            for i in range(7):
                draw(self.base_source,REAL,self.arm[i],Tf[i][:3,:3],Tf[i][:3,3],5+i)
            self.source = Buffer(np.zeros_like(im))
            draw(self.source, REAL, self.cup, initial[1], initial[0], 1)
            self.mug_color = (mask & (g > r * 0.98) & (g > b + 16)).astype('uint8')
            self.camera_rays = {id(camera): camera.rays() for camera in [REAL, self.cam2]}
            self.plate_bounds = {}
            for camera in [REAL, self.cam2]:
                rays = self.camera_rays[id(camera)]
                dep = (FLOOR - camera.pos[2]) / np.minimum(-1e-05, rays[:, :, 2])
                pt = camera.pos + dep[:, :, None] * rays
                self.plate_bounds[id(camera)] = (rays[:, :, 2] < 0) & (pt[:, :, 0] > -1.55) & (pt[:, :, 0] < 0.36) & (pt[:, :, 1] > -0.62) & (pt[:, :, 1] < 0.485)

    def make_novel(self, plate):
        cam = self.cam2
        rays = cam.rays()
        shape = rays.shape[:2]
        # Painted walls meet an epoxy floor behind the framed optical bench.
        with np.errstate(divide='ignore', invalid='ignore'):
            planes = np.stack([(1.23 - cam.pos[0]) / rays[:, :, 0], (-1.72 - cam.pos[1]) / rays[:, :, 1], (-0.81 - cam.pos[2]) / rays[:, :, 2]])
        planes[planes <= 0] = 100000.0
        which = np.argmin(planes, axis=0)
        dep = planes.min(axis=0)
        xyz = cam.pos + rays * dep[:, :, None]
        X, Y, Z = xyz.transpose(2, 0, 1)
        floor = which == 2
        corner = np.minimum(abs(X - 1.23), abs(Y + 1.72))
        level = 0.97 - 0.12 * np.exp(-corner / 0.2) - 0.08 * np.exp(-np.maximum(0, Z + 0.81) / 0.15)
        baseboard = ~floor & (Z < -0.71)
        level[baseboard] *= 0.8
        colors = np.array([[211, 214, 213], [217, 220, 218], [188, 194, 196]], float)[which]
        room = colors * level[:, :, None]
        rng = np.random.default_rng(130)
        room += rng.normal(0, 1.3, shape)[:, :, None]
        room = np.uint8(np.clip(room, 0, 255))
        buf = Buffer(room)
        buf.depth[:] = dep
        draw(buf, cam, bench_mesh(), I, ZERO, 4)
        # Use the original photograph as a perspective texture on both horizontal
        # surfaces. Unseen parts are covered with a repeat of the mat and plate.
        for z, kind in [(-0.002, 'plate'), (FLOOR, 'mat')]:
            depth = np.minimum(100.0, (z - cam.pos[2]) / np.minimum(rays[:, :, 2], -1e-09))
            pt = cam.pos + rays * depth[:, :, None]
            X, Y = (pt[:, :, 0], pt[:, :, 1])
            xmin, xmax, ymin, ymax = (-1.55, 0.36, -0.621, 0.485) if kind == 'plate' else (-1.546, -0.104, -0.613, 0.343)
            valid = (X > xmin) & (X < xmax) & (Y > ymin) & (Y < ymax) & (depth < buf.depth + 0.005) & (rays[:, :, 2] < 0)
            uv = project(pt)
            u, v = uv.transpose(2, 0, 1)
            avail = (u > 1) & (u < 638) & (v > 1) & (v < 358)
            if kind == 'mat':
                # A mirrored sample in the table plane avoids scale changes at
                # the edge of the calibrated camera's field of view.
                tile_pt = pt.copy()
                tile_pt[:, :, 0] = -1.0 + np.abs((X + 0.09) % 0.32 - 0.16)
                tile_pt[:, :, 1] = 0.023 + np.abs((Y + 0.1) % 0.32 - 0.16)
                tile_uv = project(tile_pt).astype('float32')
                fallback = cv2.remap(plate, tile_uv[:, :, 0], tile_uv[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            else:
                dx = abs((X + 0.00625) % 0.0125 - 0.00625)
                dy = abs((Y + 0.00625) % 0.0125 - 0.00625)
                dist = np.hypot(dx, dy)
                # Large mounting holes recur among the small perforations.
                big = (np.floor(X / 0.0125 + 0.5).astype('int32') % 5 == 0) & (np.floor(Y / 0.0125 + 0.5).astype('int32') % 4 < 3)
                rad = np.where(big, 0.0032, 0.0014)
                dark = np.clip((rad - dist) / 0.0009 + 0.55, 0, 1)
                reflection = np.exp(-((Y + 0.45) / 0.29) ** 2) * 0.14
                amb = 0.87 - 0.25 * np.exp(-(X ** 2 + Y ** 2) / 0.019)
                fallback = (np.array([118, 88, 63]) * (amb + reflection - 0.43 * dark)[:, :, None]).astype(np.uint8)
                avail &= (X ** 2 + Y ** 2 > 0.13 ** 2) & ((X > -0.102) | (Y > 0.36))
            sample = cv2.remap(plate, u.astype('float32'), v.astype('float32'), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if kind == 'mat':
                bb, gg, rr = sample.astype(float).transpose(2, 0, 1)
                avail &= (rr > bb - 9) & (abs(rr - gg) < 23) & (gg > 52) & (gg < 174)
            alpha = np.minimum(cv2.distanceTransform(avail.astype('uint8'), cv2.DIST_L2, 3) / 9, 1)[:, :, None]
            vals = alpha * sample + (1 - alpha) * fallback
            buf.rgb[valid] = vals[valid]
            buf.depth[valid] = depth[valid]
            buf.ids[valid] = 4
        pos, yaw = self.tree
        draw(buf, cam, self.wood, yawrot(yaw), pos, 2)
        y, x = np.where(buf.ids == 2)
        points = cam.pos + rays[y, x] * buf.depth[y, x, None]
        uv, z = REAL.project(points)
        u, v = uv.astype('float32').T
        orig = cv2.remap(self.first, u[:, None], v[:, None], cv2.INTER_LINEAR)[:, 0].astype(float)
        source_z = cv2.remap(self.fixed.depth, u[:, None], v[:, None], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1000000.0)[:, 0]
        visibility = np.clip(1 - abs(source_z - z) / 0.008, 0, 1) * 0.78
        local = (points - pos) @ yawrot(yaw)
        grain = 1 + 0.019 * np.sin(2130 * local[:, 0] + 2500 * local[:, 1] + 1.3 * np.cos(33 * local[:, 2]))
        color = buf.rgb[y, x].astype(float) * grain[:, None]
        buf.rgb[y, x] = np.uint8(np.clip(color + (orig - color) * visibility[:, None], 0, 255))
        return buf

    def objects(self, state):
        p, R, pads, h, G, j = state
        trans = fk(j)
        ans = [(self.cup, R, p, 1)]
        for i in range(7):
            T = trans[i]
            ans.append((self.arm[i], G if i == 6 else T[:3, :3], h if i == 6 else T[:3, 3], 5+i))
        for i, sign in enumerate([1, -1]):
            hold, fin = self.jaws[i]
            root = h + G @ [sign * pads[i], 0, 0]
            ang = pads[2 + i]
            local = Rotation.from_euler('y', ang).as_matrix()
            pivot = np.array([0, 0, 0.115])
            ans.append((hold, G, root, 3))
            ans.append((fin, G @ local, root + G @ (pivot - local @ pivot), 3))
        ans.append((cable_mesh(h, G, trans[3]), I, ZERO, 3))
        return ans

    def shadow(self, buf, cam, obs):
        # Project the mug and wrist onto the horizontal mat along the light
        # direction, filtering the silhouettes with the area light's penumbra.
        for objs, opacity, blur in [(obs[:1], 0.2, 4.0), (obs[4:], 0.15, 7.0)]:
            sh = np.zeros((180, 320), np.uint8)
            for mesh, R, p, _ in objs:
                pts = mesh[0][::3] @ R.T + p
                if pts[:, 2].min() > 1:
                    continue
                pts -= np.maximum(pts[:, 2:3] - FLOOR, 0) * LIGHT / LIGHT[2]
                uv, z = cam.project(pts)
                uv = uv[z > 0]
                if len(uv) > 2:
                    cv2.fillConvexPoly(sh, cv2.convexHull(np.int32(np.rint(uv * 0.5))), 255)
            a = cv2.resize(cv2.GaussianBlur(sh, (0, 0), blur * 0.5), (640, 360)).astype(float) * (opacity / 255)
            a[(buf.ids == 2) | ~self.plate_bounds[id(cam)]] = 0
            buf.rgb[:] = np.uint8(buf.rgb * (1 - a[:, :, None]))

    def appearance(self, buf, cam, state):
        # Project the measured ceramic/plastic surface radiance back onto the
        # visible surface. The depth comparison rejects self-occluded texels.
        ys, xs = np.where(buf.ids == 1)
        p, R = state[:2]
        p0, R0 = self.start
        if len(xs):
            xyz = cam.pos + self.camera_rays[id(cam)][ys, xs] * buf.depth[ys, xs, None]
            material = (xyz - p) @ R
            initial = material @ R0.T + p0
            uv, z = REAL.project(initial)
            obs = sample_pixels(self.first,uv)
            rendered = sample_pixels(self.source.rgb,uv)
            confidence = np.clip(1-np.abs(sample_pixels(self.source.depth,uv)-z)/.007,0,1)
            confidence *= sample_pixels(self.mug_color,uv)
            col = buf.rgb[ys, xs].astype(float)
            ratio = np.clip((col.mean(1) + 1) / (rendered.mean(1) + 1), 0.89, 1.13)
            photo = obs * ratio[:, None]
            old_view = unit(REAL.pos-p0) @ R0
            new_view = unit(cam.pos-p) @ R
            match = np.clip((old_view@new_view-.62)/.36,0,1)**2
            col += (photo-col) * confidence[:,None] * (.12+.84*match)
            # Soft ambient shadow of the housing, and warm bounced light from
            # the orange pads inside the mouth.
            rel = (xyz - state[3]) @ state[4]
            distance = np.linalg.norm(rel - [0, 0, 0.1], axis=1)
            cavity = np.exp(-(distance / 0.134) ** 2)
            col *= 1 - 0.175 * cavity[:, None]
            col[:, 2] += 3 * cavity
            buf.rgb[ys, xs] = np.uint8(np.clip(col, 0, 255))
        # The first frame also observes the base and part of the shoulder.
        transforms = fk(state[-1])
        for i in range(3):
            ys,xs = np.where(buf.ids==5+i)
            if not len(xs):
                continue
            xyz = cam.pos+self.camera_rays[id(cam)][ys,xs]*buf.depth[ys,xs,None]
            T,T0 = transforms[i],self.reference_links[i]
            local = (xyz-T[:3,3])@T[:3,:3]
            uv,z = REAL.project(local@T0[:3,:3].T+T0[:3,3])
            inside = (uv[:,0]>=0)&(uv[:,0]<=639)&(uv[:,1]>=0)&(uv[:,1]<=359)
            weight = inside*np.clip(1-abs(sample_pixels(self.base_source.depth,uv)-z)/.010,0,1)
            observed = sample_pixels(self.first,uv)
            # The dark blue bench holes can border the reconstructed mount.
            weight *= (observed[:,2]>65)|(observed[:,0]-observed[:,2]<21)
            col = buf.rgb[ys,xs].astype(float)
            col += (observed-col)*weight[:,None]*(.96 if cam is REAL else .58)
            buf.rgb[ys,xs] = np.uint8(np.clip(col,0,255))
        dynamic = (buf.ids == 1) | (buf.ids == 3) | (buf.ids >= 5)
        if cam is self.cam2:
            dynamic |= buf.ids == 2
        blend = cv2.dilate(dynamic.astype('uint8'), np.ones((3, 3), np.uint8)) > 0
        softened = cv2.GaussianBlur(buf.rgb, (3, 3), 0.67)
        buf.rgb[blend] = softened[blend]

    def frame(self, state):
        objects = self.objects(state)
        cam_buf = self.fixed.copy()
        rgb = self.render
        if rgb:
            self.shadow(cam_buf, REAL, objects)
        for mesh, R, p, label in objects:
            draw(cam_buf, REAL, mesh, R, p, label, rgb)
        m = cam_buf.ids == 1
        if not rgb:
            return (m, None, None)
        alt = self.novel.copy()
        self.shadow(alt, self.cam2, objects)
        for mesh, R, p, label in objects:
            draw(alt, self.cam2, mesh, R, p, label, True)
        self.appearance(cam_buf, REAL, state)
        self.appearance(alt, self.cam2, state)
        return (m, cam_buf.rgb, alt.rgb)
