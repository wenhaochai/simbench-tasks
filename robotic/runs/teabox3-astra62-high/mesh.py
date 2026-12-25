import ctypes as ct
from pathlib import Path
import numpy as np
from scene import P, project


class Mesh:

    def __init__(self):
        self.p = []
        self.t = []
        self.m = []

    def face(self, pts, color, group=0, tex=None):
        pts = np.asarray(pts)
        idx = np.array([[0, i, i + 1] for i in range(1, len(pts) - 1)])
        self.p.append(pts[idx])
        self.t.append(np.asarray(tex)[idx] if tex is not None else np.zeros((len(idx), 3, 2)))
        self.m.append(np.tile([*np.clip(color, 0, 255), group, int(tex is not None), 0], (len(idx), 1)))

    def prism(self, side, extrude, color, group):
        side = np.asarray(side)
        extrude = np.asarray(extrude)
        self.face(side, color, group)
        self.face(side + extrude, np.array(color) * 0.83, group)
        for i in range(len(side)):
            a = side[i]
            b = side[i - 1]
            self.face([b, a, a + extrude, b + extrude], np.array(color) * (0.88 + 0.08 * (i % 3)), group)

    def box(self, center, axes, half, color, group):
        a, b, c = np.array(half)[:, None] * axes
        self.prism(np.array([center - a - b + c, center + a - b + c, center + a + b + c, center - a + b + c]), -2 * c, color, group)

    def cylinder(self, c, axis, r, length, col, g, sides=10):
        axis = axis / np.linalg.norm(axis)
        v = np.cross(axis, [0, 0, 1] if abs(axis[2]) < 0.8 else [0, 1, 0])
        v /= np.linalg.norm(v)
        z = np.cross(axis, v)
        th = np.arange(sides) * 2 * np.pi / sides
        poly = c + (np.cos(th)[:, None] * v + np.sin(th)[:, None] * z) * r
        self.prism(poly, -length * axis, col, g)

    def arrays(self):
        return (np.concatenate(self.p), np.concatenate(self.t), np.concatenate(self.m).astype('int32'))


class Camera:

    def __init__(self, novel=False):
        self.novel = novel
        self.eye = np.array([0.405, 0.018, 0.243]) if novel else np.zeros(3)
        target = np.array([-0.01, 0.438, 0.052])
        look = target - self.eye
        look /= np.linalg.norm(look)
        right = np.cross(look, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(look, right)
        self.axes = np.stack([right, down, look])
        self.f = 602.0

    def screen(self, points):
        if self.novel:
            pc = (points - self.eye) @ self.axes.T
            z = pc[..., 2]
            uv = pc[..., :2] / np.maximum(0.02, z[..., None]) * self.f + np.array([320, 240])
        else:
            uv = project(points, P)
            z = points[..., 1] * np.cos(P[1]) + points[..., 2] * np.sin(P[1])
        return np.concatenate([uv, 1 / np.maximum(0.001, z[..., None])], axis=-1)
_lib = ct.CDLL(str(Path(__file__).with_name('raster.so')))
_r = _lib.raster
V = ct.c_void_p
I = ct.c_int
_r.argtypes = [I, I, I, V, V, V, V, I, I, V, V, V, I]
_r.restype = None
_r_faces = _lib.raster_faces
_r_faces.argtypes = [*_r.argtypes, V]
_r_faces.restype = None


def draw(mesh, cam, texture, background, color, starting_depth=None, with_faces=False):
    p, t, m = mesh
    v = np.ascontiguousarray(cam.screen(p), 'float32')
    t = np.ascontiguousarray(t, 'float32')
    m = np.ascontiguousarray(m, 'int32')
    h, w = (480, 640)
    labels = np.zeros((h, w), 'int16')
    depth = np.zeros((h, w), 'float32') if starting_depth is None else starting_depth.copy()
    im = background.copy() if color else np.empty((1, 1, 3), 'uint8')
    ptr = lambda x: x.ctypes.data_as(V)
    args = (len(v), w, h, ptr(v), ptr(t), ptr(m), ptr(texture), texture.shape[1], texture.shape[0],
            ptr(im), ptr(depth), ptr(labels), color)
    if with_faces:
        faces = np.full((h, w), -1, 'int32')
        _r_faces(*args, ptr(faces))
        return im, labels, depth, faces
    _r(*args)
    return (im, labels, depth)


def shadow_depth(vertices, size):
    v = np.ascontiguousarray(vertices, 'float32')
    depth = np.zeros((size, size), 'float32')
    _lib.shadow_depth(len(v), size, v.ctypes.data_as(V), depth.ctypes.data_as(V))
    return depth


_lib.shadow_depth.argtypes = [I, I, V, V]
_lib.shadow_depth.restype = None
