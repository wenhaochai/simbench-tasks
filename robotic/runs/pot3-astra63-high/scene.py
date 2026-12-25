import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize
from dynamics import HOB, TOP, HEIGHT

class Camera:
    def __init__(self, a=.32503, e=.36284, r=.006981, f=405.25, t=(-4.11216, .24933, 11.16484)):
        c, s = np.cos, np.sin
        self.R = Rotation.from_rotvec([0, 0, r]).as_matrix() @ np.array([[c(a), s(a), 0], [s(a)*s(e), -c(a)*s(e), -c(e)], [-s(a)*c(e), c(a)*c(e), -s(e)]])
        self.t = np.array(t)
        self.f = f
        self.eye = -self.t @ self.R

    def project(self, X):
        Y = X @ self.R.T+self.t
        return 111.5+self.f*Y[..., :2]/Y[..., 2:]

    def at_height(self, uv, z):
        D = np.r_[(np.asarray(uv)-111.5)/self.f, 1] @ self.R
        return self.eye+D*((z-self.eye[2])/D[2])

cam = Camera()

def ring(z, r, n=80):
    a = np.arange(n)*2*np.pi/n
    return np.c_[r*np.cos(a), r*np.sin(a), a*0+z]

body = np.vstack([ring(z, r) for z, r in [(0, .5), (.009, .535), (.033, .55), (.43, .582), (.46, .597), (.555, .599)]])
knob = np.array([[x, y, z] for z in [.41, .54] for x, y in [(.55, .18), (.7, .17), (.744, .13), (.744, -.13), (.7, -.17), (.55, -.18)]])

def fit(mask):
    # Match rendered outlines of the bowl and its two ears at subpixel resolution
    y, x = np.where(mask)
    xy = np.array([x.mean(), .5*(y.min()+y.max())-.24])
    z = HOB
    # Choose the support surface by intersecting the mask centre ray.
    initial = cam.at_height(xy, z+HEIGHT/2)
    if not (.72 < initial[0] < 2.89 and 1.45 < initial[1] < 4.51):
        z = TOP
    origin = cam.at_height(xy, z+HEIGHT/2)
    origin[2] = z
    off = xy.astype(int)-42
    target = mask[max(0, off[1]):off[1]+84, max(0, off[0]):off[0]+84].astype(np.float32)
    off = np.maximum(0, off)
    w, h = target.shape[::-1]
    frame = np.zeros((h*6, w*6), np.uint8)

    def cost(x):
        u, v, a = x
        p = origin+[u, v, 0]
        ear = knob @ Rotation.from_euler('z', a).as_matrix().T
        frame.fill(0)
        q = cam.project(np.concatenate([body, ear, ear*[-1, -1, 1]])+p)
        q = np.rint(((q-off+.5)*6-.5)*16).astype(np.int32)
        for shape in [q[:-24], q[-24:-12], q[-12:]]:
            cv2.fillConvexPoly(frame, cv2.convexHull(shape), 255, shift=4)
        diff = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)/255-target
        return np.sum(diff**2)+v*v*15
    # coarse angle search followed by a pose refinement
    candidates = []
    for a in np.arange(25)*np.pi/25:
        candidates.append((cost([0, 0, a]), a))
    best = min(candidates)[1]
    simplex = [[0, 0, best], [.04, 0, best], [0, .08, best], [0, 0, best+.09]]
    res = minimize(cost, [0, 0, best], method='Nelder-Mead',
                   options=dict(initial_simplex=simplex, xatol=.0006, fatol=.005, maxiter=100))
    dx, dy, angle = res.x
    return origin+[dx, dy, 0], angle
