import ctypes as ct
import json

import cv2
import numpy as np
from scipy.spatial import cKDTree

from model import ROOT, MOUNT, camera_to_table, table_to_camera, project, unproject, optics
from scene import lib, ptr, address

lib.grain_image.argtypes = [ct.c_int, ptr, ptr, ptr, ptr, ct.c_float, ct.c_int, ct.c_int, ptr, ptr]
lib.newpack.argtypes = [ptr, ct.c_int, ct.c_float, ptr]
lib.newpack.restype = ptr
lib.runpack.argtypes = [ptr, ct.c_float, ct.c_int, ptr, ptr, ptr]
lib.delpack.argtypes = [ptr]
lib.bent_tips.argtypes = [ptr, ptr]
with open(ROOT / 'material.json') as f:
    MATERIAL = json.load(f)


def brush_paths(arms, pars):
    contact = np.load(ROOT / 'contact.npy')
    paths = []
    for side, (rot, trans) in enumerate(arms.tf):
        root = MOUNT[side, 6:].reshape(-1, 3)[:2]
        tips = contact[side]
        tips = tips.mean(0) + (tips - tips.mean(0)) * pars['width']

        def in_table(points):
            camera = np.einsum('tij,kj->tki', rot, points) + trans[:, None]
            return camera_to_table(camera) * 1000

        end = in_table(tips).astype('f')
        end[:, :, 2] -= pars['extraR' if side else 'extraL']
        axis = end[:, 1, :2] - end[:, 0, :2]
        axis /= np.maximum(.001, np.linalg.norm(axis, axis=1, keepdims=True))
        normal = axis[:, ::-1] * np.array([1., -1.]) * (1 if side else -1)
        shift = pars['forward'] if side else pars['forwardL']
        along = pars['flexY'] if side else pars['alongL']
        end[:, :, :2] += (shift + pars['curl'] * np.maximum(-end[:, :, 2:], 0)) * normal[:, None] + along * axis[:, None]
        if side == 0:
            end[:, :, 2] += np.array([.5, -.5]) * pars['tiltL']
            xy = end[:, :, :2]
            end[:, :, :2] = xy.mean(1, keepdims=True) + (xy - xy.mean(1, keepdims=True)) * pars['extraWidthL']
        paths.append(np.concatenate([end, in_table(root)], axis=1))
    return np.ascontiguousarray(np.stack(paths, axis=1), dtype='f')


def initial_grains(first, mask, pars):
    y, x = np.nonzero(mask)
    if not len(x):
        return np.empty((0, 6), 'f'), np.empty((0, 3), 'uint8')
    rng = np.random.default_rng(121)
    space = pars['spacing']
    radius = space * pars['packing'] / 2
    dist = cv2.distanceTransform(mask.astype('uint8'), cv2.DIST_L2, 5)
    region = unproject(np.c_[x, y], radius * .001)[:, :2] * 1000
    lo, hi = region.min(0) - 3 * space, region.max(0) + 3 * space
    ax = np.arange(lo[0], hi[0]+space, space)
    ay = np.arange(lo[1], hi[1]+space, space * .8660254)
    gx, gy = np.meshgrid(ax, ay)
    gx[::2] += space / 2
    lattice = np.column_stack([gx.ravel(), gy.ravel()])
    grains, colors = [], []
    for layer in range(int(np.ceil(pars['layers']))):
        xy = lattice + ([space*.5, space*.288675] if layer % 2 else [0., 0.])
        xy += rng.uniform(-.055, .055, xy.shape) * space
        rad = radius * rng.uniform(.94, 1.06, len(xy))
        xyz = np.c_[xy, rad + layer * (.813 * space)]
        uv = np.rint(project(table_to_camera(xyz * .001))).astype(int)
        keep = (uv >= 0).all(1) & (uv < 224).all(1)
        u, v = uv.clip(0, 223).T
        keep &= dist[v, u] > layer * .75
        fraction = pars['layers'] - layer
        if fraction < 1:
            taper = np.clip(dist[v, u] / pars['taper'], 0, 1)
            keep &= rng.random(len(xy)) < fraction * taper
        grains.append(np.c_[xyz[keep], rad[keep], rng.uniform(.78, 1.22, keep.sum())])
        colors.append(first[v[keep], u[keep]])
    data = np.concatenate(grains)
    sample_colors = np.concatenate(colors)
    # A tiny isolated component can lie between lattice sites. Represent it
    # with one sphere whose projected area fits the supplied component.
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    sampled = np.rint(project(table_to_camera(data[:,:3]*.001))).astype(int).clip(0,223)
    present = set(labels[sampled[:,1], sampled[:,0]])
    for component in range(1, count):
        if component in present:
            continue
        v, u = np.where(labels == component)
        cx, cy = centers[component]
        at = np.argmin((u-cx)**2 + (v-cy)**2)
        uv = np.array([u[at], v[at]])
        cam = table_to_camera(unproject(uv))
        focal, _ = optics(None)
        rad = np.clip(np.sqrt(stats[component,-1]/np.pi)*cam[2]*1000/np.sqrt(np.prod(focal)), .8, radius)
        xy = unproject(uv, rad*.001)[:2]*1000
        data = np.vstack([data, [*xy, rad, rad, 1.]])
        sample_colors = np.vstack([sample_colors, first[v[at],u[at]]])
    n_seeds = max(1, int(np.prod(hi - lo) / pars['clump']**2))
    seeds = rng.uniform(lo, hi, (n_seeds, 2))
    groups = cKDTree(seeds).query(data[:, :2])[1]
    return np.ascontiguousarray(np.c_[data, groups], dtype='f'), sample_colors


LIGHT = np.load(ROOT / 'light.npy')


def illumination(xyz):
    # Smooth illumination of the translucent red material across the tabletop.
    x = np.clip(xyz[:, 0] / 280., -1.35, 1.35)
    y = np.clip((xyz[:, 1] + 250.) / 280., -1.25, 1.25)
    return np.column_stack([np.ones_like(x), x, y, x*x, x*y, y*y]) @ LIGHT


class Pack:
    def __init__(self, first, mask, arms, pars=MATERIAL):
        self.pars = pars
        self.path = brush_paths(arms, pars)
        data, self.color = initial_grains(first, mask, pars)
        self.xyz = np.ascontiguousarray(data[:, :3])
        self.radii = np.ascontiguousarray(data[:, 3] * .001)
        self.initial_light = illumination(self.xyz)
        fields = ('spring', 'damping', 'shear', 'friction', 'blade', 'grip', 'gravity',
                  'adhesion', 'pad', 'padFriction', 'bristleK', 'bristleInvMass',
                  'bristleFriction', 'staticRatio', 'slopeX', 'slopeY', 'clusterK', 'radiusL', 'radius',
                  'lift', 'roughEdge', 'pressureFactor', 'flare', 'gap')
        material = np.array([pars[k] for k in fields], dtype='f')
        cell = 2.3316 * data[:, 3].max(initial=1.)
        self.handle = lib.newpack(address(data), len(data), float(cell), address(material))

    def settle(self):
        # Prepare a supported starting layer before applying the first motion.
        raised = self.path[0].copy()
        raised[:, :, 2] += 1000.
        quiet = 0
        for _ in range(45):
            before = self.xyz.copy()
            lib.runpack(self.handle, .10, self.pars['substeps'], address(raised), address(raised), address(self.xyz))
            movement = np.linalg.norm(self.xyz-before, axis=1).max(initial=0.)
            quiet = quiet+1 if movement < .02 else 0
            if quiet >= 3:
                break

    def deflections(self):
        result = np.empty((2, 13, 2), 'f')
        lib.bent_tips(self.handle, address(result))
        return result

    def advance(self, i, dt):
        if dt <= 0:
            return
        steps = max(1, int(np.ceil(dt * 10 * self.pars['substeps'] - 1.e-4)))
        lib.runpack(self.handle, float(dt), steps, address(self.path[i-1]), address(self.path[i]), address(self.xyz))

    def render(self, scale, view=None):
        points = table_to_camera(self.xyz * .001)
        if view is not None:
            points = points @ view[0].T + view[1]
        points = np.ascontiguousarray(points, dtype='f')
        n = 224 * scale
        im = np.zeros((n, n, 3), np.uint8)
        depth = np.full((n, n), np.inf, 'f')
        focal, center = optics(view)
        light = np.array([-.30, -.47, -.83])
        if view is not None:
            light = view[0] @ light
        intr = np.r_[focal*scale, (center+.5)*scale-.5, light]
        color = np.clip(self.color + .90*(illumination(self.xyz)-self.initial_light), 0, 255).astype(np.uint8)
        lib.grain_image(len(points), address(points), address(self.radii), address(color), address(intr),
                        self.pars['coverage'], n, n, address(im), address(depth))
        return im, depth

    def close(self):
        lib.delpack(self.handle)
