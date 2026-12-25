"""Table coordinates are in mm, with X away from the bases, Y left, Z up."""
import ctypes
from pathlib import Path

import cv2
import numpy as np


class Camera:
    def __init__(self, eye, rotation, focal, center, size):
        self.eye = np.array(eye)
        self.R = np.array(rotation)
        self.f = np.array(focal)
        self.c = np.array(center)
        self.size = size
        self.P = np.array([[self.f[0], 0, self.c[0]],
                           [0, self.f[1], self.c[1]], [0, 0, 1.]]) @ self.R

    def project(self, xyz):
        h = (xyz - self.eye) @ self.P.T
        return h[..., :2] / np.maximum(h[..., 2:], .01)

    def unproject(self, uv, z=0.):
        n = (uv - self.c) / self.f
        rays = np.concatenate([n, np.ones_like(n[..., :1])], axis=-1) @ self.R
        return self.eye + rays * ((z - self.eye[2]) / rays[..., 2:])


def rotation(x, y, z):
    c, s = np.cos([x, y, z]), np.sin([x, y, z])
    rz = np.array([[c[2], -s[2], 0], [s[2], c[2], 0], [0, 0, 1]])
    ry = np.array([[c[1], 0, s[1]], [0, 1, 0], [-s[1], 0, c[1]]])
    rx = np.array([[1, 0, 0], [0, c[0], -s[0]], [0, s[0], c[0]]])
    return rz @ ry @ rx


def rotvec(v):
    x, y, z = v
    a = np.linalg.norm(v)
    m = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + m * (np.sin(a)/a) + m @ m * ((1-np.cos(a))/a**2)


def recorded_camera():
    a = .517
    R = rotation(0, 0, -.014) @ np.array([[0, -1, 0], [-np.cos(a), 0, -np.sin(a)],
                                          [np.sin(a), 0, -np.cos(a)]])
    return Camera([239.53, 0., 0.] - R[2]*473.82, R, [141.47, 188.30],
                  [112.31, 109.65], (224, 224))


camera = recorded_camera()
# Base location and heading, then brush origin and rotation vector in the hand.
mounts = [([0, -292.91, 0], -.016, [22.36, 2.35, 267.41], [-.111, .192, .039]),
          ([.98, 283.86, 0], -.009, [2.09, -10.9, 278.18], [.109, .082, -.008])]


def blend(v, t):
    t = t.clip(0, len(v)-1)
    j = t.astype(int)
    weight = (t-j).reshape((-1,) + (1,)*(v.ndim-1))
    return v[j] + (v[np.minimum(j+1, len(v)-1)] - v[j])*weight


class Arm:
    def __init__(self, data, side, lag=1.20):
        self.side = side
        suffix = ['_right', '_left'][side]
        self.base, angle, offset, twist = mounts[side]
        self.R = rotation(0, 0, angle)
        # Common pose-to-exposure delay, in frames. Project interpolated matrices
        # back onto the rotation group before transforming the tools.
        t = np.arange(len(data['t'])) - lag
        self.q = blend(data['joints'+suffix], t)
        self.hand = blend(data['hand'+suffix], t) * 1000 @ self.R.T + self.base
        u, _, v = np.linalg.svd(blend(data['hand_rot'+suffix], t))
        self.wrist = self.R @ u @ v
        self.tip = self.hand + self.wrist @ offset
        self.brush = self.wrist @ rotvec(twist)

    def edge(self, opt, steps):
        # The visible tuft and the effective pressure-bearing part have slightly
        # different lengths. A negative height represents compression of fibers.
        x, y, z, width, tilt, bend = opt['left' if self.side else 'right']
        tau = np.arange((len(self.tip)-1)*steps+1) / steps
        shaft = blend(self.brush[:, :, 2], tau)
        edges = []
        for sign in [-1, 1]:
            edge = self.tip + self.brush @ [x+width*sign/2, y, z+tilt*sign]
            edge = blend(edge, tau)
            compression = np.maximum(0, -edge[:, 2:])
            edge[:, :2] -= shaft[:, :2] * (bend*compression/np.maximum(.5, -shaft[:, 2:]))
            edges.append(edge)
        return np.concatenate(edges, axis=-1)


native = ctypes.CDLL(str(Path(__file__).with_name('grains.so')))
ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
native.solve.argtypes = [ctypes.c_int]*3 + [ptr]*4
native.place.argtypes = [ctypes.c_int, ptr]
native.splat.argtypes = [ctypes.c_int]*2 + [ptr]*3 + [ctypes.c_float]*2 + [ctypes.c_void_p]
native.solve.restype = native.place.restype = native.splat.restype = None

# One shared development fit. Physics coefficients follow Settings in grains.cpp.
params = dict(
    right=[-10.94687, -8.12819, -13.06168, 99.71813, -3.64112, .32746],
    left=[-2.95688, 10.19152, -5.37483, 98.92257, -.35831, .17794],
    physics=[7549.45, 46., 47.14476, 422.063, 1.92918,
             10.93054, 28709.22, 121.991, 1.12315, 9.08493, 0.],
    step=32, diameter=7.07235, packing=.816682, blur=(1.08, .41))


def populate(mask, opt):
    # Exclude isolated glints (e.g. a red reflection on the ferrule).
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    mask = stats[labels, 4] > max(stats[1:, 4], default=0)*.025
    mask[labels == 0] = False
    rng = np.random.default_rng(971)
    diameter = opt['diameter']
    pitch = diameter / opt['packing']
    uv = np.argwhere(mask)[:, ::-1]
    xy = camera.unproject(uv, z=diameter*.5)[:, :2]
    if len(xy) == 0:
        return np.empty((0, 4), np.float32)
    # Seed a jittered triangular packing in the plane. Sample the first mask
    # at projected grain centers, allowing a margin for the grain radius.
    lo, hi = xy.min(0), xy.max(0)
    center = (lo+hi)*.5
    n = int(np.linalg.norm(hi-lo)*.63/pitch) + 3
    i, j = np.mgrid[-n:n, -n:n]
    grid = np.stack([i + j%2*.5, j*.8660254], -1).reshape(-1, 2)
    grid += rng.uniform(-.38, .38, size=grid.shape)
    x = grid @ rotation(0, 0, .24)[:2, :2] * pitch + center
    dist = cv2.distanceTransform(mask.astype('uint8'), cv2.DIST_L2, 5)
    uv = camera.project(np.c_[x, np.full(len(x), diameter*.5)]).astype('f')
    uv = uv.reshape(2*n, 2*n, 2)
    good = cv2.remap(dist, uv, None, cv2.INTER_LINEAR).ravel() > 1.02
    x = x[good]
    r = diameter*.5*rng.uniform(.90, 1.10, len(x))
    mu = rng.uniform(.74, 1.26, len(x))
    grains = np.ascontiguousarray(np.c_[x, r, mu], dtype='f')
    native.place(len(x), grains)  # relax overlaps only during initial fitting
    return grains


def dynamics(arms, grains, opt):
    frames = len(arms[0].q)
    steps = opt['step']
    edge = np.ascontiguousarray(np.stack([a.edge(opt, steps) for a in arms], 1), dtype='f')
    pos = np.empty((frames, len(grains), 2), 'f')
    native.solve(len(grains), frames, steps, np.array(opt['physics'], 'f'), grains, edge, pos)
    return pos


def silhouette(pos, grains, occ, opt):
    P = np.ascontiguousarray(np.c_[camera.P, -camera.P @ camera.eye], dtype='f')
    b = np.zeros((len(pos), 112, 112), dtype=bool)
    native.splat(len(grains), len(pos), P, pos, grains, *opt['blur'], b.ctypes.data)
    return b & ~occ
