"""Small pinhole ray caster for machined parts and rectangular solids."""
import numpy as np
import cv2
from geometry import project

Z = np.array([0., 0., 1.])


def unit(v):
    return v/np.linalg.norm(v)


def camera(eye, at, f):
    front = unit(at-eye)
    right = unit(np.cross(Z, front))
    down = np.cross(right, front)
    p = np.stack([right*f+159.5*front, down*f+119.5*front, front])
    return np.column_stack([p, -p @ eye])

# Base BGR colors, ambient fraction, specular reflectance and sharpness
materials = {
    'shell': ((97, 96, 94), .45, 33, 14),
    'blue': ((175, 154, 126), .45, 26, 19),
    'black': ((32, 29, 28), .41, 18, 16),
    'rubber': ((23, 20, 19), .53, 9, 34),
    'tip': ((49, 42, 37), .48, 13, 18),
    'bolt': ((145, 145, 141), .47, 105, 22),
    'tube': ((142, 137, 137), .46, 131, 35),
    'band': ((23, 21, 19), .48, 94, 70),
    'body': ((60, 58, 56), .51, 17, 24),
    'red': ((40, 39, 166), .59, 6, 8),
    'stand': ((49, 46, 43), .55, 9, 6),
    'bolt_edge': ((98, 97, 95), .51, 10, 5),
    'edge': ((151, 151, 154), .58, 11, 8)
}

class View:
    def __init__(self, M, bg, ss=3):
        self.ss = ss
        self.M = M
        inv = np.linalg.inv(M[:, :3])
        self.o = -inv @ M[:, 3]
        y, x = np.mgrid[:240*ss, :320*ss]
        self.rays = np.stack([(x+.5)/ss-.5, (y+.5)/ss-.5, np.ones_like(x)], 2) @ inv.T
        self.rays /= np.linalg.norm(self.rays, axis=2, keepdims=True)
        self.rays = np.ascontiguousarray(self.rays, np.float32)
        self.bg = cv2.resize(bg, (320*ss, 240*ss), interpolation=cv2.INTER_CUBIC)
        self.reset()

    def reset(self):
        self.im = self.bg.copy()
        self.depth = np.full(self.im.shape[:2], np.inf, np.float32)

    def bounds(self, points):
        dep = points @ self.M[2, :3]+self.M[2, 3]
        if dep.max() <= 0:
            return None
        if dep.min() <= 0:
            return np.s_[:, :]
        uv = (project(self.M, points)+.5)*self.ss
        x, y = np.maximum(np.floor(uv.min(0))-1, 0).astype(int)
        x1, y1 = np.minimum(np.ceil(uv.max(0))+1, [320*self.ss, 240*self.ss]).astype(int)
        if x1 > x and y1 > y:
            return np.s_[y:y1, x:x1]

    def shade(self, sl, mask, normal, mat, ao, axis=None):
        base, ambient, gloss, exponent = materials[mat]
        v = -self.rays[sl][mask]
        n = normal
        # Large overhead light and a dimmer strip highlight
        lambert = np.maximum(n @ np.array([-.20, .17, .965], np.float32), 0.)
        facing = np.sum(n*v, axis=1)
        reflected = 2*facing[:, None]*n-v
        diffuse = ambient+(1-ambient)*lambert
        spec = np.maximum(reflected @ np.array([-.2, .17, .965], np.float32), 0.)**exponent
        if mat in ('tube', 'band', 'bolt'):
            env = np.array([-.11, .68, .75], np.float32)
            strip = unit(env-(env @ axis)*axis)
            spec = .19*spec+np.maximum(n @ strip, 0.)**exponent
            spec += .19*np.maximum(n @ strip, 0.)**6
            spec += .28*np.maximum(n @ np.array([.76, .25, .6], np.float32), 0.)**40
        col = diffuse[:, None]*np.array(base, np.float32)+gloss*spec[:, None]
        col += np.maximum(1-facing, 0.)[:, None]**4*9
        if mat in ('blue', 'shell', 'tube', 'bolt'):
            # Ambient shading at edges of the metal housings
            col *= .92+.08*facing[:, None]
        self.im[sl][mask] = np.clip(col*ao, 0, 255).astype(np.uint8)

    def tube(self, a, b, r, mat, bevel=.001, ao=1.):
        axis = unit(b-a)
        length = np.linalg.norm(b-a)
        u = unit(np.cross(axis, Z if abs(axis[2]) < .9 else [1, 0, 0]))*r
        v = np.cross(axis, u)
        ring = np.array([u+v, u-v, -u-v, v-u])
        sl = self.bounds(np.concatenate([a+ring, b+ring]))
        if sl is None:
            return
        # Intersect the infinite cylinder, then clip along the axis
        axis = axis.astype(np.float32)
        oc = (self.o-a).astype(np.float32)
        axial = oc @ axis
        radial = oc-axial*axis
        rays = self.rays[sl]
        da = rays @ axis
        A = np.maximum(1-da*da, 1.e-8)
        h = rays @ radial
        disc = h*h-A*(radial @ radial-r*r)
        root = np.sqrt(np.maximum(0., disc))
        d0 = -axial/(da+1.e-12)
        d1 = (length-axial)/(da+1.e-12)
        near = np.maximum((-h-root)/A, np.minimum(d0, d1))
        far = np.minimum((-h+root)/A, np.maximum(d0, d1))
        depth = self.depth[sl]
        mask = (disc >= 0)&(near > 0)&(near <= far)&(near < depth)
        if not np.any(mask):
            return
        t = near[mask].astype(np.float32)
        depth[mask] = t
        hit = oc+rays[mask]*t[:, None]
        z = hit @ axis
        n = hit-z[:, None]*axis
        radius = np.sqrt(np.sum(n*n, axis=1))
        # Fillet approximation for turned edges
        dz = np.minimum(z, length-z)
        blend = np.clip(.5+.5*(r-radius-dz)/bevel, 0., 1.)
        n = n*((1.-blend)/r)[:, None]+np.where(z > length*.5, blend, -blend)[:, None]*axis
        n /= np.sqrt(np.sum(n*n, axis=1, keepdims=True))
        if mat in ('shell', 'tube', 'blue'):
            # Soft occlusion near the seams, leaving the blue lid lit
            end_factor = .10 if mat == 'blue' else .22
            ao = ao*(1.-end_factor*np.exp(-np.abs(dz)/.009)*(1.-blend))[:, None]
        self.shade(sl, mask, n, mat, ao, axis)

    def box(self, center, dims, mat, angle=0., ao=1.):
        c, s = np.cos(angle), np.sin(angle)
        axes = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], np.float32)
        size = np.array(dims, np.float32)*.5
        corners = np.array([[a, b, c] for a in [-1, 1] for b in [-1, 1] for c in [-1, 1]])
        sl = self.bounds((corners*size) @ axes+center)
        if sl is None:
            return
        oc = axes @ (self.o-center).astype(np.float32)
        ray = self.rays[sl] @ axes.T
        inv = 1./(ray+1.e-12)
        t0 = (-size-oc)*inv
        t1 = (size-oc)*inv
        a = np.minimum(t0, t1)
        b = np.maximum(t0, t1)
        near = np.max(a, axis=2)
        depth = self.depth[sl]
        mask = (near > 0)&(near <= np.min(b, axis=2))&(near < depth)
        if not np.any(mask):
            return
        depth[mask] = near[mask]
        hit = oc+near[mask, None]*ray[mask]
        n = hit-np.clip(hit, -size+.0009, size-.0009)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        if mat == 'red':
            xy = center[:2]+hit[:, :2] @ axes[:2, :2]
            d2 = np.sum((xy-self.tip)**2, axis=1)
            ao = (1.-.29*np.exp(-d2/.012)-.33*np.exp(-d2/.0006))[:, None]
        self.shade(sl, mask, n @ axes, mat, ao)

    def result(self, blur):
        frame = cv2.resize(self.im, (320, 240), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(frame, (5, 5), blur)
