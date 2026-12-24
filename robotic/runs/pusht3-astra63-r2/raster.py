"""Small CPU renderer. Analytic ray/solid intersections in projected bounds.
Normals, depth and material IDs are kept until visibility is resolved.
"""
from math import sqrt
import numpy as np

Z = np.array([0., 0., 1.])
X = np.array([1., 0., 0.])
Y = np.array([0., 1., 0.])
SIGNS = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])


def unit(a):
    return a / max(1.e-12, np.linalg.norm(a))


def look_at(eye, at, f, width, height):
    e = np.asarray(eye, float)
    forward = unit(np.asarray(at, float)-e)
    right = unit(np.cross(Z, forward))
    down = np.cross(right, forward)
    rot = np.vstack([right, down, forward])
    K = np.array([[f, 0., (width-1.)/2], [0., f, (height-1.)/2], [0., 0., 1.]])
    return K @ np.column_stack((rot, -rot @ e))


class Camera:
    def __init__(self, projection, width=320, height=240, samples=2):
        self.w, self.h = width*samples, height*samples
        self.scale = samples
        self.P = projection.copy() / np.linalg.norm(projection[2, :3])
        self.P[:2] = samples*self.P[:2]+(.5*samples-.5)*self.P[2]
        inv = np.linalg.inv(self.P[:, :3])
        self.eye = -inv @ self.P[:, 3]
        y, x = np.mgrid[:self.h, :self.w]
        self.rays = np.array([a*x+b*y+c for a, b, c in inv], dtype=np.float32)
        self.rr = np.einsum('ijk,ijk->jk', self.rays, self.rays)

    def bounds(self, center, extents):
        # Projected bounds of the oriented bounding box. If it intersects the
        # camera's near plane, fall back to a conservative full-screen test.
        M = self.P[:, :3]
        p = (SIGNS @ extents) @ M.T + (M @ center + self.P[:, 3])
        if np.min(p[:, 2]) < 1.:
            if np.max(p[:, 2]) < 1.:
                return None
            return np.s_[:, :]
        xy = p[:, :2] / p[:, 2:]
        a, b = xy.min(0)
        c, d = xy.max(0)
        if a >= self.w or b >= self.h or c < 0 or d < 0:
            return None
        return np.s_[max(0, int(b)):int(d)+1, max(0, int(a)):int(c)+1]

    def screen(self, points):
        v = np.asarray(points) @ self.P[:, :3].T + self.P[:, 3]
        return v[..., :2] / v[..., 2:]


def dot3(k, x, y, z):
    return k[0]*x + k[1]*y + k[2]*z


class Buffer:
    def __init__(self, camera):
        self.cam = camera
        h, w = camera.h, camera.w
        self.depth = np.full((h, w), 1.e6, np.float32)
        self.mat = np.zeros((h, w), np.uint8)
        self.normal = np.zeros((3, h, w), np.float32)

    def sphere(self, center, radius, material):
        sl = self.cam.bounds(center, np.eye(3)*radius)
        if sl is None:
            return
        origin = (self.cam.eye-center).astype(np.float32)
        rays = self.cam.rays[(slice(None),)+sl]
        a = self.cam.rr[sl]
        b = dot3(origin, *rays)
        d = b*b - a*(origin @ origin-radius*radius)
        t = (-b-np.sqrt(np.maximum(0., d)))/a
        ix = (d > 0) & (t > 0.) & (t < self.depth[sl])
        self.mat[sl][ix] = material
        self.depth[sl][ix] = t[ix]
        for ch in range(3):
            self.normal[ch][sl][ix] = (origin[ch]+t[ix]*rays[ch][ix])/radius

    def tube(self, start, end, radius, material, radius2=None):
        """Capped cylinder or conical frustum."""
        axis = end-start
        length = sqrt(axis @ axis)
        if length < 1.e-5:
            return
        axis = axis / length
        r1 = radius if radius2 is None else radius2
        r = max(radius, r1)
        x, y, z = axis
        if abs(z) < .8:
            hxy = sqrt(x*x + y*y)
            u = np.array([y/hxy, -x/hxy, 0.])
            v = np.array([x*z/hxy, y*z/hxy, -hxy])
        else:
            hyz = sqrt(y*y + z*z)
            u = np.array([0., z/hyz, -y/hyz])
            v = np.array([-hyz, x*y/hyz, x*z/hyz])
        sl = self.cam.bounds(.5*(start+end), (u*r, v*r, axis*(.5*length)))
        if sl is None:
            return
        rays = self.cam.rays[(slice(None),)+sl]
        offset = self.cam.eye-start
        h0 = float(axis @ offset)
        slope = (r1-radius)/length
        base = radius+slope*h0
        h = dot3(axis.astype(np.float32), *rays)
        a = self.cam.rr[sl] - h*h*(1.+slope*slope)
        b = dot3((offset-axis*(h0+base*slope)).astype(np.float32), *rays)
        c = float(offset @ offset - h0*h0 - base*base)
        disc = b*b-a*c
        t = (-b-np.sqrt(np.maximum(0., disc)))/np.where(np.abs(a)>1e-10, a, 1.e-10)
        z = h0+t*h
        ok = (disc >= 0.) & (t > 0.) & (z >= 0.) & (z <= length)
        # Only the near cap can be visible from outside the solid.
        cap = None
        if h0 < 0. or h0 > length:
            sign = -1. if h0 < 0. else 1.
            hc = 0. if h0 < 0. else length
            tc = (hc-h0)/np.where(np.abs(h)>1e-9, h, 1.e-9)
            cap = (tc > 0.) & ((a*tc+2.*b)*tc+c <= 0.) & (~ok | (tc < t))
            t[cap] = tc[cap]
            ok |= cap
        ok &= t < self.depth[sl]
        if not ok.any():
            return
        self.mat[sl][ok] = material
        self.depth[sl][ok] = t[ok]
        tv, zv = t[ok], z[ok]
        if cap is not None:
            iscap = cap[ok]
        invr = 1. / (np.maximum(.01, radius+slope*zv)*sqrt(1.+slope*slope))
        adj = zv + slope*(radius+slope*zv)
        for k in range(3):
            normal = ((rays[k][ok]*tv+float(offset[k]))-float(axis[k])*adj)*invr
            if cap is not None:
                normal[iscap] = sign*axis[k]
            self.normal[k][sl][ok] = normal

    def box(self, center, dims, material, axes=None):
        center = np.asarray(center, dtype=float)
        basis = np.eye(3) if axes is None else np.asarray(axes)
        half = np.asarray(dims)*.5
        sl = self.cam.bounds(center, basis*half[:, None])
        if sl is None:
            return
        rays = self.cam.rays[(slice(None),)+sl]
        eye = basis @ (self.cam.eye-center)
        depth = self.depth[sl]
        # Test just the up to three camera-facing planes.
        dr = [dot3(row.astype(np.float32), *rays) for row in basis]
        for k in range(3):
            if abs(eye[k]) <= half[k]:
                continue
            sign = np.sign(eye[k])
            t = float(sign*half[k]-eye[k])/np.where(abs(dr[k])>1e-9, dr[k], 1.e-9)
            hit = (t > 0.) & (t < depth)
            for j in range(3):
                if j != k:
                    hit &= abs(float(eye[j])+t*dr[j]) <= float(half[j])
            if hit.any():
                depth[hit] = t[hit]
                self.mat[sl][hit] = material
                for ch in range(3):
                    self.normal[ch][sl][hit] = basis[k, ch]*sign

    def wire(self, points, radius, material):
        # Round joints avoid small gaps when seen in profile.
        for a, b in zip(points, points[1:]):
            self.tube(a, b, radius, material)
            self.sphere(b, radius, material)
