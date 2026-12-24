"""Small procedural triangle modeler. Units mm, colors in BGR photo space.

The last two material channels are specular gain and exponent. Negative
exponents denote luminous / already shaded surfaces.
"""
import numpy as np
import cv2
from geometry import rx, ry, rz

X, Y, Z = I = np.eye(3)


def unit(p):
    return p / np.maximum(1.e-8, np.linalg.norm(p, axis=-1, keepdims=True))


def orient(z, hint=None):
    z = unit(np.array(z))
    if hint is None:
        hint = X if abs(z[0]) < .8 else Y
    y = unit(np.cross(z, hint))
    return np.array([np.cross(y, z), y, z]).T


def quads(rows, cols, wrap=False):
    """Triangulate a grid."""
    i = np.arange(rows*cols, dtype=np.int32).reshape(rows, cols)[:-1]
    j = np.roll(i, -1, axis=1)
    if not wrap:
        i, j = i[:, :-1], j[:, :-1]
    return np.stack([i, j, j+cols, j+cols, i+cols, i], -1).reshape(-1, 3)


class Mesh:
    def __init__(self, p, n, f, mat):
        self.p = np.asarray(p, np.float32)
        self.n = np.asarray(n, np.float32)
        self.f = np.ascontiguousarray(f, np.int32)
        self.mat = np.ascontiguousarray(mat, np.float32)

    def at(self, a=I, b=(0, 0, 0), scale=None):
        a = np.asarray(a, 'f')
        b = np.asarray(b, 'f')
        if scale is None:
            p, n = self.p, self.n
        else:
            scale = np.asarray(scale, 'f')
            p, n = self.p*scale, unit(self.n/scale)
        return Mesh(p @ a.T + b, n @ a.T, self.f, self.mat)

    def paint(self, color):
        mat = self.mat.copy()
        mat[:, :3] = color
        return Mesh(self.p, self.n, self.f, mat)

    def depth(self, cam, scale=1, buf=None):
        if buf is None:
            buf = np.full((480*scale, 640*scale), 8000., 'f')
        cam.raster(self.p, self.f, buf)
        return buf


def combine(parts):
    if len(parts) == 1:
        return parts[0]
    fs = []
    base = 0
    for m in parts:
        fs.append(m.f+base)
        base += len(m.p)
    return Mesh(np.vstack([m.p for m in parts]), np.vstack([m.n for m in parts]),
                np.vstack(fs), np.vstack([m.mat for m in parts]))


class Build:
    def __init__(self):
        self.items = []

    def done(self):
        return combine(self.items)

    def add(self, mesh):
        self.items.append(mesh)
        return mesh

    def surface(self, p, n, f, mat):
        p = np.asarray(p).reshape(-1, 3)
        normals = np.broadcast_to(np.reshape(n, (-1, 3)), p.shape)
        if len(mat) == 3:
            mat = (*mat, 0., 1.)
        return self.add(Mesh(p, normals, f, np.broadcast_to(mat, (len(p), 5))))

    def plane(self, origin, u, v, mat, normal=None, nx=1, ny=1):
        u, v = np.asarray(u), np.asarray(v)
        a = np.linspace(0, 1, nx+1)[None, :, None]
        b = np.linspace(0, 1, ny+1)[:, None, None]
        p = origin + a*u + b*v
        if normal is None:
            normal = unit(np.cross(u, v))
        return self.surface(p, normal, quads(ny+1, nx+1), mat)

    def box(self, center, size, mat, bevel=0., axes=I, steps=1):
        """Rounded cuboid: grids on the six sides of an offset surface."""
        half = np.array(size, float) / 2.
        r = min(np.min(half)-.001, bevel)
        if r <= 1e-5:
            for k in range(3):
                x, y, n = axes[:, [k-2, k-1, k]].T * half[[k-2, k-1, k], None]
                for sign in (-1, 1):
                    self.plane(center-x-y+sign*n, 2*x, 2*y, mat, sign*axes[:, k])
            return
        inner = half - r
        # The same corner positions are generated from each adjacent face.
        t = np.tan(np.linspace(0., np.pi/4, steps+1))
        coords = [np.r_[-a-r*t[::-1], a+r*t] for a in inner]
        faces = quads(len(t)*2, len(t)*2)
        for k in range(3):
            i, j = k-2, k-1
            b = coords[i][None, :, None]*I[i] + coords[j][:, None, None]*I[j]
            for sign in (-1, 1):
                q = b+sign*half[k]*I[k]
                mid = np.clip(q, -inner, inner)
                n = unit(q-mid)
                self.surface((mid + n*r) @ axes.T + center, n @ axes.T, faces, mat)

    def lathe(self, center, axis, profile, mat, count=24):
        """Revolve a (radius, distance along axis) profile including caps."""
        a = orient(axis)
        th = 2.*np.pi*np.arange(count)/count
        uv = np.column_stack([np.cos(th), np.sin(th)]) @ a[:, :2].T
        prof = np.asarray(profile, float)
        dif = unit(np.diff(prof, axis=0))
        # Split sharp edges by repeating the profile vertex in normal space.
        norms = np.stack([dif[:, 1], -dif[:, 0]], -1)
        interp = unit(norms[:-1] + norms[1:])
        smooth = np.sum(norms[:-1]*norms[1:], axis=1) > .38
        ids = np.repeat(np.arange(len(prof)), 2)[1:-1]
        nm = np.repeat(norms, 2, 0)
        nm[1:-1:2][smooth] = interp[smooth]
        nm[2:-1:2][smooth] = interp[smooth]
        pp = prof[ids, 0, None, None]*uv + prof[ids, 1, None, None]*a[:, 2]
        nn = nm[:, 0, None, None]*uv + nm[:, 1, None, None]*a[:, 2]
        faces = quads(2, count, True)[None] + np.arange(len(dif))[:, None, None]*(2*count)
        self.surface(pp+center, nn, faces.reshape(-1, 3), mat)

    def rod(self, start, end, rad, mat, count=16, bevel=0.):
        v = np.array(end) - start
        length = np.linalg.norm(v)
        b = min(length/2.-.001, rad-.001, bevel)
        if b > 0:
            prof = [(0, 0), (rad-b, 0), (rad, b), (rad, length-b), (rad-b, length), (0, length)]
        else:
            prof = [(0., 0.), (rad, 0.), (rad, length), (0., length)]
        self.lathe(start, v, prof, mat, count)

    def pipe(self, path, rad, mat, count=8):
        p = np.asarray(path)
        v = unit(np.gradient(p, axis=0))
        a = np.arange(count) * (2*np.pi/count)
        x = orient(v[0])[:, 0]
        normals = []
        for z in v:
            y = unit(np.cross(z, x))
            x = np.cross(y, z)
            normals.append(np.cos(a)[:, None]*x + np.sin(a)[:, None]*y)
        nn = np.array(normals)
        self.surface(p[:, None, :]+rad*nn, nn, quads(len(p), count, True), mat)

    def chamfer(self, path, start, end, mat, axes=I):
        """Extrude a polygon in local XY along its Z axis."""
        path = np.asarray(path, np.float32)
        for j in range(len(path)):
            u, v = path[j-1], path[j]
            a = (axes[:, :2] @ u) + axes[:, 2]*start
            self.plane(a, axes[:, :2] @ (v-u), axes[:, 2]*(end-start), mat)
        # Fan about polygon mean (convex or star shaped outline).
        ctr = np.mean(path, axis=0)
        ids = np.arange(1, len(path)+1)
        f = np.column_stack([ids*0, ids, np.roll(ids, -1)])
        for sgn, z in ((-1, start), (1, end)):
            self.surface(np.vstack((ctr, path)) @ axes[:, :2].T + axes[:, 2]*z,
                         sgn*axes[:, 2], f, mat)


def rounded_rect(width, height, r, n=6):
    x, y = width/2-r, height/2-r
    t = np.linspace(0, np.pi*.5, n, endpoint=True)
    xy = np.array([[x, y], [-x, y], [-x, -y], [x, -y]])
    return np.vstack([c + r*np.column_stack([np.cos(t+i*np.pi*.5), np.sin(t+i*np.pi*.5)])
                      for i, c in enumerate(xy)])
