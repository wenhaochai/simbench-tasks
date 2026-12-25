from pathlib import Path
import ctypes
import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt
from geometry import CAM, unit
from pot import CIRCLE, PROFILE, handle
_LIB = ctypes.CDLL(str(Path(__file__).with_name('raster.so')))
_PTR = ctypes.c_void_p
_LIB.raster.argtypes = [
    ctypes.c_int,
    ctypes.c_int,
    _PTR,
    _PTR,
    _PTR,
    ctypes.c_int,
    _PTR,
    _PTR,
    _PTR,
    _PTR,
    _PTR,
    ctypes.c_int,
    ctypes.c_int,
]

class Mesh:

    def __init__(self, triangles, color, label=0):
        self.xyz = np.asarray(triangles, dtype=float).reshape(-1, 3, 3)
        self.color = np.clip(np.broadcast_to(color, (len(self.xyz), 3)), 0, 255).astype('uint8')
        self.label = np.broadcast_to(np.uint8(label), len(self.xyz)).copy()
        self.uv = np.full((len(self.xyz), 3, 2), -1.0, np.float32)

    def at(self, pos, rot=None):
        out = Mesh.__new__(Mesh)
        out.xyz = (self.xyz if rot is None else self.xyz @ rot.T) + pos
        out.color = self.color
        out.label = self.label
        out.uv = self.uv
        return out

    @classmethod
    def merge(cls, *parts):
        out = cls.__new__(cls)
        for attr in ('xyz', 'color', 'label', 'uv'):
            setattr(out, attr, np.concatenate([getattr(m, attr) for m in parts]))
        return out

def draw(camera, mesh, buffer, texture):
    img, depth, ids = buffer
    size = len(img)
    scale = size / 224
    cam = (mesh.xyz - camera.center) @ camera.R.T
    iz = 1 / np.maximum(0.001, cam[:, :, 2])
    uv = (cam[:, :, :2] * iz[:, :, None] * camera.f + camera.pp + 0.5) * scale - 0.5
    points = np.ascontiguousarray(np.dstack((uv, iz)), np.float32)
    points[:, :, 2][cam[:, :, 2] <= 0.001] = -1
    ptr = lambda arr: arr.ctypes.data_as(_PTR)
    _LIB.raster(
        size,
        size,
        ptr(depth),
        ptr(img),
        ptr(ids),
        len(points),
        ptr(points),
        ptr(mesh.uv),
        ptr(mesh.color),
        ptr(mesh.label),
        ptr(texture),
        texture.shape[0],
        texture.shape[1],
    )

def blank(size, color=(47, 48, 43)):
    img = np.empty((size, size, 3), np.uint8)
    img[:] = color
    return (img, np.zeros((size, size), np.float32), np.zeros((size, size), np.uint8))

def strips(ring1, ring2):
    a, b = (ring1, ring2)
    c = np.roll(b, -1, axis=0)
    d = np.roll(a, -1, axis=0)
    return np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])

def surface(rings, colors, label, lighting=0.18, cap=True):
    rings = np.asarray(rings)
    polys = []
    shades = []
    for i, (a, b) in enumerate(zip(rings, rings[1:])):
        tr = strips(a, b)
        polys.extend(tr)
        normals = np.cross(tr[:, 2] - tr[:, 0], tr[:, 1] - tr[:, 0])
        normals /= np.maximum(1e-08, np.linalg.norm(normals, axis=1, keepdims=True))
        direct = normals @ unit(np.array([-0.5, -0.72, 0.85]))
        fac = (1 - lighting * 0.25 + lighting * direct)[:, None]
        shades.extend(fac * np.asarray(colors[i]))
    if cap:
        for idx, col in [(0, colors[0]), (-1, colors[-1])]:
            r = rings[idx]
            polys.extend(np.stack([r, np.roll(r, 1, axis=0), np.tile(r.mean(0), (len(r), 1))], 1))
            shades.extend([col] * len(r))
    return Mesh(polys, shades, label)

def pot_mesh(p):
    start, r, h, angle = p
    rings = []
    levels = list(PROFILE[:7])
    for outer, inner in zip(PROFILE[6:-1], PROFILE[7:]):
        for f in np.linspace(0, 1, 8)[1:]:
            levels.append(outer + (inner - outer) * f)
    for radius, z in levels:
        rings.append(np.column_stack([r * radius * CIRCLE, np.full(len(CIRCLE), h * z)]))
    blue = (160, 151, 111)
    lightblue = (172, 164, 125)
    brass = (158, 177, 198)
    interior = (118, 115, 84)
    cols = [blue, blue, lightblue, brass, brass, lightblue] + [interior] * (len(rings) - 7)
    body = surface(rings, cols, 1, 0.22)
    parts = [body]
    for a in (angle, angle + np.pi):
        parts.append(surface(handle(r, h, a), [brass], 1, 0.2))
    mesh = Mesh.merge(*parts)
    mesh.inner = slice(6 * len(CIRCLE) * 2, len(body.xyz))
    return mesh

def photograph(mesh, pos, mask, first, rot=None, strict=True):
    placed = mesh.at(pos, rot)
    buf = blank(448)
    draw(CAM, placed, buf, first)
    uv = CAM.project(placed.xyz)
    centers = placed.xyz.mean(1)
    pix = CAM.project(centers)
    px = np.rint(pix).astype(int)
    ij = np.clip(px, 0, 223).T
    z = (centers - CAM.center) @ CAM.R[2]
    hi = np.clip(np.rint(2 * pix + 0.5).astype(int), 0, 447).T
    visible = np.abs(1 / np.maximum(0.001, buf[1][hi[1], hi[0]]) - z) < 0.052
    valid = visible & np.all((px >= 0) & (px < 224), axis=1) & mask[ij[1], ij[0]]
    if np.all(mesh.label == 1):
        # Newly exposed interior surfaces use the enamel color measured inside the rim.
        inner = mesh.inner
        valid[inner] = False
        h = mesh.xyz[:, :, 2].max()
        rim = CAM.project(pos + [0, 0, h])
        yy, xx = np.indices(mask.shape)
        patch = mask & (((xx - rim[0]) / 10) ** 2 + ((yy - rim[1]) / 2.7) ** 2 < 1)
        if patch.any():
            base = np.median(first[patch], axis=0)
            local = mesh.xyz[inner].mean(1)
            R = np.max(np.linalg.norm(local[:, :2], axis=1))
            rel = local / R
            Z = local[:, 2] / h
            # Diffuse skylight fades with depth. Estimate the directional component of
            # the blue enamel's reflection on the visible back wall of the vessel.
            basis = np.column_stack([np.ones(len(local)), rel[:, :2], Z - 0.7])
            prior = np.vstack([base, 0.17 * base, 0.055 * base, 0.42 * base])
            pxi = ij[0, inner]
            pyi = ij[1, inner]
            sample = visible[inner] & patch[pyi, pxi] & (Z > 0.1)
            X = basis[sample]
            C = first[pyi[sample], pxi[sample]].astype(float)
            ridge = np.diag([55, 105, 105, 120])
            coef = np.linalg.solve(X.T @ X + ridge, X.T @ C + ridge @ prior)
            mesh.color[inner] = np.clip(basis @ coef, 16, 220)
    if strict:
        # Pull boundary texels inside the object to avoid a halo from the stove.
        solid = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if solid.any():
            indexes = distance_transform_edt(~solid, return_distances=False, return_indices=True)
            v = np.clip(np.rint(uv).astype(int), 0, 223)
            inside = solid[v[:, :, 1], v[:, :, 0]]
            uv = np.where(inside[:, :, None], uv, indexes[:, v[:, :, 1], v[:, :, 0]].transpose(1, 2, 0)[:, :, ::-1])
    mesh.uv[valid] = uv[valid]
    mesh.color[valid] = 255
    return mesh

def lathe(profile, colors, label=2, n=48, lighting=0.2):
    a = np.arange(n) * 2 * np.pi / n
    rings = []
    for x, y, z, rx, ry, power in profile:
        c = np.cos(a)
        s = np.sin(a)
        rings.append(np.stack([x + rx * np.sign(c) * abs(c) ** power, y + ry * np.sign(s) * abs(s) ** power, np.full(n, z)], 1))
    return surface(rings, colors, label, lighting)

def tube(path, radii, colors, label, n=28):
    path = np.asarray(path, float)
    tan = np.gradient(path, axis=0)
    tan /= np.maximum(1e-09, np.linalg.norm(tan, axis=1, keepdims=True))
    axis = np.eye(3)[np.max(np.abs(tan), axis=0).argmin()]
    basis = np.cross(tan, axis)
    basis /= np.maximum(1e-07, np.linalg.norm(basis, axis=1, keepdims=True))
    other = np.cross(tan, basis)
    a = np.arange(n) * 2 * np.pi / n
    ring = path[:, None] + np.array(radii)[:, None, None] * (np.cos(a)[None, :, None] * basis[:, None] + np.sin(a)[None, :, None] * other[:, None])
    return surface(ring, colors, label, 0.26)
