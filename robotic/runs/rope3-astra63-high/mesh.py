import numpy as np
import ctypes, os
from functools import lru_cache
from scipy.interpolate import CubicSpline

lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), 'raster.so'))
ptr = np.ctypeslib.ndpointer(flags='C_CONTIGUOUS')
lib.draw.argtypes = [ctypes.c_int]*2+[ptr]*3+[ctypes.c_int, ptr, ptr]
lib.draw.restype = None

def render(mesh, cam, scale=1):
    v, t = mesh
    data = np.array([*cam.eye, *cam.R.ravel(), cam.f, cam.k, *cam.center], np.float32)
    frame = np.zeros((480*scale, 640*scale, 4), np.uint8)
    depth = np.zeros(frame.shape[:2], np.float32)
    lib.draw(len(v), len(t), np.ascontiguousarray(v, np.float32), np.ascontiguousarray(t, np.int32), data, scale, frame, depth)
    return frame

def unit(a):
    return a/np.maximum(1.e-10, np.linalg.norm(a, axis=-1, keepdims=True))

def axes(z):
    z = unit(np.array(z))
    x = unit(np.cross(z, [0, 1, 0] if abs(z[1]) < .9 else [1, 0, 0]))
    return np.array([x, np.cross(z, x), z])

@lru_cache(None)
def grid(m, n):
    i = np.arange((m-1)*n, dtype=np.int32).reshape(-1, n)
    j = np.roll(i, -1, 1)
    return np.stack([i, i+n, j, j, i+n, j+n], 2).reshape(-1, 3)

@lru_cache(None)
def trig(n):
    a = np.arange(n)*(np.pi*2/n)
    return np.cos(a)[:, None], np.sin(a)[:, None]

def transform(mesh, pos, R):
    v, t = mesh
    w = v.copy()
    w[:, :3] = v[:, :3]@R+pos
    w[:, 3:6] = v[:, 3:6]@R
    return w, t

class Mesh:
    def __init__(self, label=2):
        self.label = label
        self.v = []
        self.t = []
        self.n = 0
    def add(self, part, pos=None, R=None):
        v, t = part if pos is None else transform(part, pos, R)
        self.v.append(v)
        self.t.append(t+self.n)
        self.n += len(v)
    def finish(self):return np.concatenate(self.v), np.concatenate(self.t)
    def put(self, x, n, c, t):
        x = x.reshape(-1, 3)
        v = np.empty((len(x), 10), np.float32)
        v[:, :3] = x
        v[:, 3:6] = np.broadcast_to(n, x.shape) if n.ndim == 1 else n.reshape(-1, 3)
        v[:, 6:9] = np.asarray(c).reshape(-1, 3)
        v[:, 9] = self.label
        self.add((v, t))
    def face(self, points, color):
        p = np.array(points, float)
        n = unit(np.cross(p[1]-p[0], p[2]-p[0]))
        t = np.array([[0, i, i+1] for i in range(1, len(p)-1)], np.int32)
        self.put(p, n, color, t)
    def box(self, p, size, color, bevel=1.2, R=None):
        h = np.array(size)*.5
        rad = min(bevel, min(h)*.97)
        flat = h-rad
        for i in range(3):
            for sign in (-1, 1):
                j = (i+1)%3
                k = (i+2)%3
                if rad <= 0:
                    pts = np.zeros((4, 3))
                    pts[:, i] = sign*h[i]
                    pts[:, j] = h[j]*np.array([-1, 1, 1, -1])
                    pts[:, k] = sign*h[k]*np.array([-1, -1, 1, 1])
                    self.face(p+(pts if R is None else pts@R), color)
                    continue
                a, b = np.meshgrid([-h[j], -flat[j], flat[j], h[j]], [-h[k], -flat[k], flat[k], h[k]])
                sample = np.zeros((16, 3))
                sample[:, i] = sign*h[i]
                sample[:, j] = a.ravel()
                sample[:, k] = b.ravel()
                nn = unit(sample-np.clip(sample, -flat, flat))
                x = np.clip(sample, -flat, flat)+rad*nn
                if R is not None:
                    x = x@R
                    nn = nn@R
                self.put(x+p, nn, color, grid(4, 4).reshape(3, 4, 6)[:, :3, :].reshape(-1, 3))
    def cylinder(self, a, b, r, color, rad=0, n=16):
        a = np.array(a)
        b = np.array(b)
        Z = unit(b-a)
        X, Y, _ = axes(Z)
        c, s = trig(n)
        U = c*X+s*Y
        rad = min(r*.8, rad, np.linalg.norm(a-b)*.4)
        p = np.stack([a+U*0, a+U*(r-rad), a+Z*rad+U*r, b-Z*rad+U*r, b+U*(r-rad), b+U*0])
        norm = np.stack([-Z+U*0, -Z+U*0, U, U, Z+U*0, Z+U*0])
        self.put(p, norm, color, grid(6, n))
    def tube(self, path, r, color, n=9, frame=None):
        p = np.asarray(path)
        z = unit(np.gradient(p, axis=0))
        if frame is None:
            x = axes(z[0])[0]
            # Parallel transport along the curve
            a = unit(z[1:]+z[:-1])
            H = np.eye(3)-2*a[:, :, None]*a[:, None, :]
            M = H@(np.eye(3)-2*z[:-1, :, None]*z[:-1, None, :])
            b = [x]
            for mat in M:
                b.append(mat@b[-1])
            x = np.array(b)
            y = np.cross(z, x)
        else:
            x, y = frame
        c, s = trig(n)
        u = c*x[:, None]+s*y[:, None]
        self.put(p[:, None]+np.asarray(r).reshape(-1, 1, 1)*u, u, color, grid(len(p), n))
    def wire(self, points, r, color, n=7):
        x = np.arange(len(points))
        p = CubicSpline(x, points)(np.linspace(0, x[-1], len(x)*4))
        self.tube(p, r, color, n)
    def prism(self, outline, depth, color, offset=0):
        q = np.array(outline)
        front = np.c_[q, np.full(len(q), depth/2+offset)]
        back = front-[0, 0, depth]
        cross = np.dot(q[:, 0], np.roll(q[:, 1], -1))-np.dot(q[:, 1], np.roll(q[:, 0], -1))
        if cross<0:
            front = front[::-1]
            back = back[::-1]
        self.face(front, color)
        self.face(back[::-1], color)
        for i in range(len(q)):
            self.face([front[i-1], back[i-1], back[i], front[i]], color)
