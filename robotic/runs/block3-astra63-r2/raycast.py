"""A small analytic CPU renderer: finite cylinders, balls and convex solids.

Camera rays have unit *forward* component, so the parameter at a surface
is also its z-buffer value. The solids can be defined in a moving frame.
"""
import numpy as np


SIGNS = np.array([[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (-1.,1.)])
IDENTITY = np.eye(3)


def unit(x):
    return x / np.maximum(1.e-15, np.linalg.norm(x, axis=-1, keepdims=True))


def grid(size, ss):
    y, x = np.mgrid[0:size*ss, 0:size*ss]
    return (np.stack((x, y), -1) + .5)/ss - .5


class RayBuffer:
    def __init__(self, cam, ss):
        self.cam = cam
        self.ss = ss
        self.n = cam.size*ss
        self.all_rays = cam.rays(grid(cam.size,ss))
        self.crop(0, 0, cam.size, cam.size)

    def crop(self, left, top, right, bottom):
        """Trace a window in the same camera, e.g. for the object ID pass."""
        self.x0, self.y0 = left*self.ss, top*self.ss
        self.x1, self.y1 = right*self.ss, bottom*self.ss
        rays = self.all_rays[self.y0:self.y1, self.x0:self.x1]
        self.ray = rays.reshape(-1,3)
        self.ids = np.arange(len(self.ray)).reshape(rays.shape[:2])
        self.depth = np.empty(len(self.ray))
        self.mat = np.empty(len(self.ray),np.int32)
        self.normal = np.empty_like(self.ray)
        self.clear()

    def clear(self):
        self.depth.fill(np.inf)
        self.mat.fill(0)
        self.frame(np.zeros(3))

    def frame(self, origin, basis=IDENTITY):
        self.origin = np.asarray(origin)
        self.basis = basis
        self.eye = (self.cam.eye-self.origin) @ basis

    def region(self, points):
        uv, z = self.cam.project(points @ self.basis.T + self.origin, depth=True)
        if z.max() < 0:
            return None
        uv = (uv+.5)*self.ss
        x, y = np.maximum([self.x0,self.y0], np.floor(uv.min(0)-1).astype(int))
        x1, y1 = np.minimum([self.x1,self.y1], np.ceil(uv.max(0)+1).astype(int))
        if x1<=x or y1<=y:
            return None
        return self.ids[y-self.y0:y1-self.y0,x-self.x0:x1-self.x0].ravel()

    def ball(self, c, r, mat):
        c = np.asarray(c)
        ids = self.region(c + r*SIGNS)
        if ids is None:
            return
        d = self.ray[ids]@self.basis
        e = self.eye - c
        k = np.einsum('ij,ij->i', d, d)
        b = d@e
        disc = b*b - k*(e@e - r*r)
        t = (-b - np.sqrt(np.maximum(0,disc)))/k
        use = (disc>0) & (t>0) & (t<self.depth[ids])
        h = ids[use]
        self.mat[h] = mat
        self.depth[h] = t[use]
        self.normal[h] = ((d[use]*t[use,None]+e)/r)@self.basis.T

    def tube(self, a, b, r, mat, cap=False):
        """Closed cylinder, optionally with hemispherical ends."""
        a, b = np.asarray(a), np.asarray(b)
        angle = b-a
        length = np.linalg.norm(angle)
        if length < 1.e-7:
            return
        axis = angle/length
        radial = r*np.sqrt(np.maximum(0,1-axis*axis))
        if cap:
            self.ball(a, r, mat)
            self.ball(b, r, mat)
        ids = self.region(np.vstack((a+SIGNS*radial,b+SIGNS*radial)))
        if ids is None:
            return
        d = self.ray[ids]@self.basis
        e = self.eye-a
        du = d@axis
        eu = e@axis
        ep = e - axis*eu
        u = np.maximum(1.e-15,np.einsum('ij,ij->i', d, d) - du*du)
        v = d@ep
        disc = v*v - u*(ep@ep - r*r)
        t = (-v - np.sqrt(np.maximum(0.,disc)))/u
        h = eu+du*t
        hit = (disc>=0.) & (t>0) & (t<self.depth[ids]) & (h>=0.) & (h<=length)
        ix = ids[hit]
        self.depth[ix] = t[hit]
        self.mat[ix] = mat
        self.normal[ix] = ((e + t[hit,None]*d[hit] - h[hit,None]*axis)/r)@self.basis.T
        if not cap and not (0 <= eu <= length):
            z = length if eu>length else 0.
            t = (z-eu)/np.where(abs(du)>1.e-12,du,1.e-12)
            delta = e - axis*z + t[:,None]*d
            hit = (t>0) & (t<self.depth[ids]) & (np.einsum('ij,ij->i',delta,delta)<r*r)
            ix = ids[hit]
            self.mat[ix] = mat
            self.depth[ix] = t[hit]
            self.normal[ix] = (axis if eu>length else -axis) @ self.basis.T

    def convex(self, points, normals, offsets, mat, tags=None):
        """Intersection of the halfspaces n.x <= offset with outward unit n."""
        ids = self.region(points)
        if ids is None:
            return
        d = self.ray[ids]@self.basis
        e = offsets - normals@self.eye
        enter = np.zeros(len(d))
        leave = self.depth[ids].copy()
        face = np.zeros(len(d), np.int32)
        for i, n in enumerate(normals):
            dn = d@n
            t = e[i]/np.where(abs(dn)<1.e-12,1.e-12,dn)
            closer = (dn<0)&(t>enter)
            enter[closer] = t[closer]
            face[closer] = i
            np.minimum(leave, t, out=leave, where=(dn>=0))
        use = (enter<leave)&(enter>0)
        h = ids[use]
        face = face[use]
        self.depth[h] = enter[use]
        self.normal[h] = (normals@self.basis.T)[face]
        self.mat[h] = np.asarray(tags)[face] if tags is not None else mat

    def box(self, c, sizes, mat, axes=IDENTITY):
        c, half = np.asarray(c), np.asarray(sizes)*.5
        n = np.vstack((axes.T,-axes.T))
        self.convex(c+(SIGNS*half)@axes.T, n, n@c + np.tile(half,2), mat)

    def panel(self, outline, center_y, thickness, mat, bevel=0.):
        """Extrusion of a convex CCW x,z profile with front and back chamfers."""
        outline = np.asarray(outline)
        deltas = np.roll(outline,-1,axis=0)-outline
        n = unit(np.stack([deltas[:,1],np.zeros(len(deltas)),-deltas[:,0]], -1))
        points = np.column_stack([outline[:,0],np.full(len(n),center_y),outline[:,1]])
        d = np.sum(n*points,axis=1)
        ext = np.array([0., thickness*.5, 0.])
        normals = [n]
        bounds = [d]
        for s in [1,-1]:
            y = np.array([0., s, 0.])
            dy = s*center_y + thickness*.5
            normals.append(y[None])
            bounds.append([dy])
            if bevel:
                normals.append((n+y)/np.sqrt(2.))
                bounds.append((d+dy-bevel)/np.sqrt(2.))
        self.convex(np.vstack([points+ext,points-ext]), np.vstack(normals),
                    np.concatenate(bounds), mat)
