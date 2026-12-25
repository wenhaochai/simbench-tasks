import ctypes as ct

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from model import ROOT, MOUNT, BASIS, NORMAL, FOCAL, PRINCIPAL, optics, camera_to_table, transforms, project
from links import Links

lib = ct.CDLL(str(ROOT / 'engine.so'))
ptr = ct.c_void_p
lib.splat.argtypes = [ct.c_int, ptr, ptr, ptr, ptr, ptr, ct.c_float, ct.c_int, ct.c_int, ptr, ptr]


def address(array):
    return array.ctypes.data


def draw(parts, r, t, intr, image, depth):
    h, w = depth.shape
    for p, color, step in parts:
        lib.splat(len(p), address(p), address(color), address(r), address(t), address(intr),
                  step * .88, w, h, address(image), address(depth))


class Wrist:
    def __init__(self, side):
        data = np.load(ROOT / f'wrist{side}.npz')
        self.part = data['p'], data['c'], float(data['step'])
        self.reflection = data['grad'].astype('f')
        self.direction = data['dir'].astype('f')
        self.normal = data['n'].astype('f') / 127

    def surface(self, r, t, light, painted):
        p, base, step = self.part
        if not painted:
            return self.part
        camera = (-t @ r).astype('f')
        ray = camera - p
        ray /= np.maximum(1.e-6, np.linalg.norm(ray, axis=1, keepdims=True))
        color = base + np.einsum('ni,nic->nc', ray-self.direction, self.reflection)
        # Dielectric highlights on the dark body of the wrist.
        halfway = ray + light
        halfway /= np.maximum(1.e-6, np.linalg.norm(halfway, axis=1, keepdims=True))
        gloss = np.maximum(0, np.sum(halfway*self.normal, axis=1)) ** 25
        color += (22 * gloss * (base[:,1] < 115))[:,None]
        return p, np.clip(color, 0, 255).astype(np.uint8), step


class Brush:
    def __init__(self, side):
        surface = np.load(ROOT / f'brush{side}.npz')
        self.part = surface['p'], surface['c'], float(surface['step'])
        p, c, _ = self.part
        self.landmarks = MOUNT[side, 6:].reshape(-1, 3)
        self.metal = surface['material'] == 1
        self.basecolor = np.median(c[self.metal], axis=0)
        self.optical = {k: v.astype('f') for k, v in np.load(ROOT / f'metal{side}.npz').items()}
        self.bristles = np.flatnonzero(surface['material'] == 2)
        base, tip = self.landmarks[:2], self.landmarks[2:4]
        span = base[1] - base[0]
        u = np.clip((p[self.bristles] - base[0]) @ span / (span @ span), 0, 1)
        base_at = base[0] + u[:, None] * span
        length = tip[0] + u[:, None] * (tip[1] - tip[0]) - base_at
        h = np.sum((p[self.bristles] - base_at) * length, axis=1) / np.sum(length * length, axis=1)
        self.bend = np.clip((h - .40) / .60, 0, 1)[:, None] ** 1.5
        self.node = np.minimum((12*u).astype(int), 11)
        self.blend = (12*u-self.node)[:, None]

    def shape(self, rot, trans, edge, deflection):
        p = self.part[0]
        if edge is None or edge[:2, 2].min() > 22:
            return p
        # Interpolate the deformed free ends along the width. The unloaded
        # ferrule region is rigid, while the unsupported fibres bend.
        rigid = camera_to_table(self.landmarks[2:4] @ rot.T + trans) * 1000
        weight = np.linspace(0, 1, 13)[:, None]
        rest = rigid[0] + weight * (rigid[1] - rigid[0])
        target = edge[0] + weight * (edge[1] - edge[0])
        target[:, :2] += deflection
        target[:, 2] = np.maximum(0, target[:, 2])
        load = np.clip((22 - (edge[0, 2] + weight*(edge[1, 2]-edge[0, 2]))) / 22, 0, 1)
        offset = (target - rest) * load
        # A finite bundle of bristles straddles the effective contact sheet.
        offset[:, :2] *= .62
        local = (offset * .001) @ BASIS @ rot
        warped = p.copy()
        interp = local[self.node] + self.blend*(local[self.node+1]-local[self.node])
        warped[self.bristles] += self.bend * interp
        return warped

    def colors(self, r, t, scene_rot):
        center = .74*self.landmarks[:2].mean(0) + .26*self.landmarks[2:4].mean(0)
        toward = -(center @ r.T + t) @ r
        toward /= max(1.e-8, np.linalg.norm(toward))
        features = np.r_[1., toward, NORMAL @ scene_rot, toward*toward, toward[[0,0,1]]*toward[[1,2,2]]]
        fit = self.optical
        color = ((features-fit['mean']) / fit['std']) @ fit['coeff']
        incoming = np.r_[toward, NORMAL @ scene_rot].astype('f')
        variation = np.einsum('ni,nic->nc', incoming-fit['center'], fit['gradient'])
        c = self.part[1].copy()
        texture = .20*(c[self.metal]-self.basecolor) + .80*(fit['offset']+variation)
        c[self.metal] = np.clip(np.clip(color, 105, 248) + texture, 64, 254).astype(np.uint8)
        return c


class Arms:
    def __init__(self, robot):
        self.tf = [transforms(robot, side) for side in range(2)]
        self.links = Links(robot, lib)
        self.wrists, self.brushes = [], []
        self.initial = []
        for side in range(2):
            self.wrists.append(Wrist(side))
            self.brushes.append(Brush(side))

    def set_initial(self, first):
        from appearance import robot_foreground
        raw = robot_foreground(first)
        self.initial_mask = np.zeros_like(raw)
        for side, (rs, ts) in enumerate(self.tf):
            r, t = np.ascontiguousarray(rs[0]), np.ascontiguousarray(ts[0])
            canvas = np.zeros_like(first)
            depth = np.full((224, 224), np.inf, 'f')
            parts = [self.wrists[side].part, self.brushes[side].part]
            draw(parts, r, t, np.r_[FOCAL, PRINCIPAL], canvas, depth)
            hit = np.isfinite(depth)
            if not hit.any():
                self.initial.append(None)
                continue
            near, nearest = distance_transform_edt(~hit, return_indices=True)
            mask = (near < 9) & (raw > 0)
            mask[:5] |= hit[:5] & (first[:5,:,0] < first[:5,:,2]*1.25)
            self.initial_mask |= mask.astype(np.uint8)
            dense = depth[tuple(nearest)]
            y, x = np.where(cv2.resize(mask.astype('f'), (448,448)) > .54)
            uv = np.c_[(x+.5)*.5-.5, (y+.5)*.5-.5]
            u, v = np.rint(uv).astype(int).clip(0,223).T
            z = dense[v, u]
            cam = np.c_[((uv-PRINCIPAL)/FOCAL)*z[:,None], z]
            local = np.ascontiguousarray((cam-t) @ r, dtype='f')
            col = np.ascontiguousarray(cv2.resize(first,(448,448))[y,x])
            step = max(.00045, float(np.median(z))*.5/FOCAL[0]) if len(z) else .0007
            fitted = []
            for p, c, sp in parts:
                orig = p @ r.T + t
                uv = np.rint(project(orig)).astype(int)
                ok = (uv>=0).all(1) & (uv<224).all(1) & (orig[:,2]>.06)
                u, v = uv.clip(0,223).T
                visible = mask[v,u] & ok & (orig[:,2]<dense[v,u]+sp*3)
                shaded = c.copy()
                shaded[visible] = first[v[visible],u[visible]]
                keep = ~ok | mask[v,u]
                fitted.append((p[keep], shaded[keep], sp))
            self.initial.append([*fitted, (local, col, step)])

    def raster(self, frame, scale=1, view=None, bed=None, painted=True):
        size = 224*scale
        image = np.zeros((size,size,3), np.uint8)
        depth = np.full((size,size), np.inf, np.float32)
        focal, center = optics(view)
        intr = np.r_[focal*scale, (center+.5)*scale-.5]
        bent = bed.deflections() if bed is not None else [None, None]
        for side, (rs, ts) in enumerate(self.tf):
            r, t = rs[frame], ts[frame]
            delta = np.linalg.norm(rs[0]-r) + 2.4*np.linalg.norm(t-ts[0])
            if view is not None:
                r, t = view[0] @ r, view[0] @ t + view[1]
            r, t = np.ascontiguousarray(r), np.ascontiguousarray(t)
            if view is None and delta < .38 and self.initial[side] is not None:
                parts = self.initial[side]
            else:
                b = self.brushes[side]
                edge = bed.path[frame, side] if bed is not None else None
                p = b.shape(rs[frame], ts[frame], edge, bent[side])
                c = b.colors(r, t, rs[frame]) if painted else b.part[1]
                light = np.array([-.40, -.49, -.77]) @ rs[frame]
                wrist = self.wrists[side].surface(r, t, light.astype('f'), painted)
                parts = [wrist, (p, c, b.part[2])]
            draw(parts, r, t, intr, image, depth)
        self.links.render(frame, scale, view, image, depth)
        return image, depth
