"""Geometry and photogrammetry of the tabletop. Coordinates in mm, z up.
Use axes (-base_y, base_x, base_z) internally, i.e. +X along the unturned arm.
"""
import numpy as np
import cv2
from scipy.interpolate import CubicSpline


class Camera:
    def __init__(self, novel=False):
        self.novel = novel
        if not novel:
            self.C = np.array([388.7967, -249.6686, 136.3898])
            self.R = cv2.Rodrigues(np.array([1.9453664, .6204113, -.36341105]))[0]
            self.f = np.array([502.301, 503.103])
            self.c = np.array([281.392, 241.774])
            self.dist = np.array([-.054958, .0258335, 0., 0.])
        else:
            self.C = np.array([117., 545., 474.])
            z = unit(np.array([212., 30., 56.])-self.C)
            x = unit(np.cross(z, [0., 0., 1.]))
            self.R = np.array([x, np.cross(z, x), z])
            self.f = np.array([710., 710.])
            self.c = np.array([320., 240.])
            self.dist = np.zeros(4)
        self.K = np.array([[self.f[0], 0, self.c[0]], [0, self.f[1], self.c[1]], [0, 0, 1.]])

    def project(self, pts, depth=False):
        a = (pts - self.C) @ self.R.T
        z = a[..., 2:3]
        v = a[..., :2] / np.maximum(z, .1)
        r2 = np.sum(v*v, axis=-1, keepdims=True)
        scale = 1. + r2*(self.dist[0]+r2*self.dist[1])
        uv = self.c + self.f * (scale*v)
        if depth:
            return uv, z[..., 0], (self.f[0]*scale/z)[..., 0]
        return uv

    def unproject(self, uv, z):
        a = cv2.undistortPoints(np.float64(uv).reshape(-1, 1, 2), self.K, self.dist).reshape(-1, 2)
        rays = np.c_[a, np.ones(len(a))] @ self.R
        return self.C + rays * ((z-self.C[2])/rays[:, 2])[:, None]


def unit(a):
    return a / np.maximum(1.e-12, np.linalg.norm(a, axis=-1, keepdims=True))


CAM = Camera()


def fk(j):
    """Reconstructed SO-100 kinematic chain, including fitted zero corrections.
    Returns yaw, shoulder, elbow, wrist and tool bases. The local tool axes are
    D (towards tips), N (across jaw gap) and F (transverse to fingers).
    """
    a, b, c, d, e = np.deg2rad(j[..., :5] * [-.999516, 1, 1, 1, .99849] +
                              [0., -1.78561, -1.71741, -.41040, .22855]).T
    x = np.stack((np.cos(a), np.sin(a), np.zeros_like(a)), axis=-1)
    y = np.stack((-np.sin(a), np.cos(a), np.zeros_like(a)), axis=-1)
    z = np.array([0., 0., 1.])
    def rotate(v, w, ang):
        s, co = np.sin(ang)[..., None], np.cos(ang)[..., None]
        return co*v+s*w, co*w-s*v
    link1, u1 = rotate(x, z, b)
    link2, u2 = rotate(x, z, b-c)
    D, v = rotate(x, z, b-c-d)
    N, F = rotate(y, -v, e)
    shoulder = [45.2, 0., 119.] + 30.6*x
    elbow = shoulder+111.9456*link1-28.*u1
    wrist = elbow+135.7125*link2+5.2*u2
    if j.shape[-1] == 9:
        wrist = wrist + j[..., 6:9]
    tip = wrist+160.1*D
    return tip, D, N, F, shoulder, elbow, wrist, x, y, link1, u1, link2, u2, v


def motion(data, delay=.051):
    """Interpolate the readings smoothly, taking out fixed camera/sensor latency."""
    j = np.column_stack([data['joints'], data['gripper']])
    # Apply the kinematic calibration as a correction to the supplied hand
    # track. The nominal FK below reproduces 'hand' to a few microns. Keep
    # any independent translations of the hand in the input, too.
    a,b,c,d,_ = np.deg2rad(j[:,:5]).T
    rz = (30.6+119j + (112.57-28j)*np.exp(1j*b)
          + (134.9+5.2j)*np.exp(1j*(b-c)) + 160.1*np.exp(1j*(b-c-d)))
    nominal = np.c_[45.2+np.cos(a)*rz.real,-np.sin(a)*rz.real,rz.imag]
    x,y,z = data['hand'].T * 1000.
    offset = np.c_[-y,x,z]-nominal
    offset[np.abs(offset)<.005]=0.
    j = np.column_stack([j,offset])
    t = data['t'] - data['t'][0]
    if len(t) < 2:
        return j
    return CubicSpline(t, j, bc_type='natural')(np.clip(t-delay, 0, t[-1]))


def transforms(j, reach=10.1, lateral=-6.8, transverse=0., factor=.433, zero=2.65,
               taper=.145, pivot=80., offset=28.):
    """Frames of the fixed blade and the movable blade around its servo axis.
    Each origin is at the distal end of the inner edge. Local axes: along the
    finger towards the palm, inward unit normal and the remaining lateral axis.
    """
    h, d, n, f = fk(j)[:4]
    l = h+reach*d+lateral*n+transverse*f
    angle = np.deg2rad((j[..., 5:6]-zero)*factor)
    co, si = np.cos(angle), np.sin(angle)
    r = l+(pivot*(co-1)+offset*si)*d+(pivot*si+offset*(1-co))*n
    dr = co*d+si*n
    nr = co*n-si*d
    ct, st = np.cos(taper), np.sin(taper)
    return np.stack([l, -ct*d-st*n, ct*n-st*d, f,
                     r, -ct*dr+st*nr, -ct*nr-st*dr, f], axis=-2)
