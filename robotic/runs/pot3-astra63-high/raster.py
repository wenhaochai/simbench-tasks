"""Small NumPy triangle renderer. Vertices and normals are in world coordinates."""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

def unit(x):
    return x/np.sqrt(np.maximum(1e-16, (x*x).sum(axis=-1, keepdims=True)))

def joined(*objects):
    v, n, f, m = zip(*objects)
    return np.vstack(v), np.vstack(n), np.vstack([a+off for a, off in zip(f, np.cumsum([0]+list(map(len, v))))]), np.hstack(m)

def move(obj, p=(0, 0, 0), rot=None):
    v, n, f, m = obj
    if rot is not None:
        r = rot.as_matrix().T
        v, n = v @ r, n @ r
    return v+p, n, f, m

def surface(rows, mat, sharp=()):
    # Surface joins consecutive closed contours. Duplicate hard edges for lighting.
    rows = np.asarray(rows)
    h, w, _ = rows.shape
    edge = unit(np.roll(rows, -1, axis=1)-rows)
    edge = unit(edge+np.roll(edge, 1, axis=1))
    u = unit(np.diff(rows, axis=0))
    mid = unit(u[:-1]+u[1:])
    a = np.concatenate((u[:1], mid))
    b = np.concatenate((mid, u[-1:]))
    if len(sharp):
        k = np.asarray(sharp)
        a[k] = u[k]
        b[k-1] = u[k-1]
    normals = np.stack([np.cross(edge[:-1], a), np.cross(edge[1:], b)], 1)
    vv = np.stack([rows[:-1], rows[1:]], 1).reshape(-1, 3)
    i = np.arange(w)[None, :]+2*w*np.arange(h-1)[:, None]
    j = np.roll(i, -1, axis=1)
    ff = np.stack((i, j, j+w, i, j+w, i+w), 2).reshape(-1, 3)
    mm = np.broadcast_to(mat, (h-1,)).repeat(w*2).astype(np.int32)
    return vv, unit(normals.reshape(-1, 3)), ff, mm

def lathe(profile, mat, p=(0, 0, 0), rot=None, sides=48, sharp=()):
    t = np.arange(sides)*2*np.pi/sides
    rows = [np.stack([np.cos(t)*max(.00001, r), np.sin(t)*max(.00001, r), np.full_like(t, z)], 1) for z, r in profile]
    return move(surface(rows, mat, sharp), p, rot)

def cyl(p, r, h, mat, rot=None, sides=32):
    return lathe([(-h/2, 0), (-h/2, r), (h/2, r), (h/2, 0)], mat, p, rot, sides, (1, 2))

def roundrect(w, d, r, n=6):
    ang = np.arange(4)[:, None]*np.pi/2+np.linspace(0, np.pi/2, n)[None, :]
    return np.stack([r*np.cos(ang)+(w/2-r)*np.array([1, -1, -1, 1])[:, None], r*np.sin(ang)+(d/2-r)*np.array([1, 1, -1, -1])[:, None]], 2).reshape(-1, 2)

def rectprofile(prof, mat, p=(0, 0, 0), rot=None, n=6, sharp=()):
    rows = [np.c_[roundrect(w, d, r, n), np.full(n*4, z)] for z, w, d, r in prof]
    return move(surface(rows, mat, sharp), p, rot)

def box(p, dims, mat, bevel=.006, rot=None, rad=None, n=4):
    w, d, h = dims
    b = min(bevel, .43*min(dims))
    r = min(.49*min(w, d), rad if rad else b*1.3)
    prof = [(-h*.5, .0001, .0001, .00004), (-h*.5, w-2*b, d-2*b, max(.0001, r-b)), (-h*.5+b, w, d, r),
          (h*.5-b, w, d, r), (h*.5, w-2*b, d-2*b, max(.0001, r-b)), (h*.5, .0001, .0001, .00004)]
    return rectprofile(prof, mat, p, rot, n, sharp=(1, 4))

class Buffer:
    def __init__(self, camera, scale=3):
        self.cam = camera
        self.scale = scale
        self.width = 224*scale

    def render(self, mesh, shade=True):
        v, n, f, m = mesh
        w = self.width
        V = v @ self.cam.R.T+self.cam.t
        inv = 1/V[:, 2]
        uv = w/2-.5+self.cam.f*self.scale*(V[:, :2]*inv[:, None])
        return self.zbuffer(uv, inv, f, m, n if shade else None)

    def zbuffer(self, uv, inv, f, m, normals=None):
        w = self.width
        uv = uv.astype(np.float32)
        inv = inv.astype(np.float32)
        p, q, r = uv[f].transpose(1, 0, 2)
        i0 = np.maximum(0, np.ceil(np.minimum(np.minimum(p, q), r)).astype(np.int32))
        i1 = np.minimum(w, np.floor(np.maximum(np.maximum(p, q), r)).astype(np.int32)+1)
        d = i1-i0
        count = d[:, 0]*d[:, 1]
        u = q-p
        v = r-p
        det = u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]
        idx = np.where((d[:, 0] > 0) & (d[:, 1] > 0) & (abs(det) > 1e-7) & (inv[f].min(axis=1) > 0))[0]
        safe = np.where(abs(det) < 1e-7, 1, det)
        a = v[:, 1]/safe
        b = -v[:, 0]/safe
        c = -u[:, 1]/safe
        e = u[:, 0]/safe
        i, j, k = inv[f].T
        z = np.zeros(w*w, np.uint64)
        # Test triangle bounding boxes in batches using barycentric coordinates.
        bins = np.cumsum(count[idx])//180000
        for L in np.split(idx, np.flatnonzero(np.diff(bins))+1):
            if not len(L):
                continue
            cnt = count[L]
            ids = np.repeat(L, cnt)
            l = np.arange(len(ids), dtype=np.int32)-np.repeat(np.cumsum(cnt, dtype=np.int32)-cnt, cnt)
            yy, xx = np.divmod(l, d[ids, 0])
            xx += i0[ids, 0]
            yy += i0[ids, 1]
            x = xx-p[ids, 0]
            y = yy-p[ids, 1]
            s = a[ids]*x+b[ids]*y
            t = c[ids]*x+e[ids]*y
            inside = (s >= -1e-5) & (t >= -1e-5) & (s+t <= 1.00001)
            ids = ids[inside]
            s = s[inside]
            t = t[inside]
            dist = (i[ids]*(1-s-t)+j[ids]*s+k[ids]*t).astype(np.float32)
            # For positive depths, sorting by float bit pattern is monotone.
            # Pack a triangle ID in the low word for a vectorized z-test.
            packed = (dist.view(np.uint32).astype(np.uint64) << 32) | ids.astype(np.uint64)
            np.maximum.at(z, yy[inside]*w+xx[inside], packed)
        depth = (z >> 32).astype(np.uint32).view(np.float32).reshape(w, w)
        ids = (z & 0xffffffff).astype(np.int32).reshape(w, w)
        labels = m[ids]
        labels[depth == 0] = 0
        if normals is None:
            return depth, labels
        y, x = np.nonzero(depth)
        ids = ids[y, x]
        dx = x-p[ids, 0]
        dy = y-p[ids, 1]
        s = a[ids]*dx+b[ids]*dy
        t = c[ids]*dx+e[ids]*dy
        weights = np.stack([(1-s-t)*i[ids], s*j[ids], t*k[ids]], 1)
        N = unit(np.einsum('ijk,ij->ik', normals[f[ids]], weights))
        rays = np.stack([x+.5-w*.5, y+.5-w*.5, np.full(len(x), self.cam.f*self.scale)], 1) @ self.cam.R
        X = self.cam.eye+rays/(depth[y, x]*self.cam.f*self.scale)[:, None]
        return depth, labels, (y, x, N, X)
