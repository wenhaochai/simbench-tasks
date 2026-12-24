"""Geometry of the oven, fitting of the start state to the first frame, and a small ray caster (numpy) used both for the
door masks and for the rendered videos. World frame: recorded camera at the origin, X right, Y away, Z up."""
import cv2
import numpy as np
from scipy.optimize import minimize, minimize_scalar
import robot
import physics

H, W = 480, 640


# ---------------------------------------------------------------- start state from the first frame
def door_corners(th):
    d = physics.Door()
    x = np.array([[i, j, k] for i in (0, d.hi[0]) for j in (0, d.hi[1]) for k in (0, d.hi[2])], float)
    x[:, 2] += d.roll * (x[:, 0] - d.hi[0] / 2)
    return d.pivot() + (x - d.hinge) @ (d.base @ d.rot(th)).T


def hull_mask(th):
    uv, _ = robot.project(door_corners(th))
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull((uv * 16 - 8).round().astype(np.int32)), 1, 8, 4)
    return m > 0


def fit_start(mask_door, rob):
    """Fits the oven position in the image plane (dx, dz) and the initial door angle to the first door mask.
    Updates robot.P['door'] in place. Returns theta0, dx, dz."""
    base = list(robot.P['door'])
    free = ~robot.silhouette(rob, 0)

    def loss(th, dx, dz):
        g = list(base)
        g[2] += dx
        g[3] += dx
        g[4] += dz
        g[5] += dz
        robot.P['door'] = g
        return np.count_nonzero((hull_mask(th) & free) ^ (mask_door & free))

    ths = np.linspace(0, 1.9, 96)
    th = float(ths[np.argmin([loss(a, 0, 0) for a in ths])])
    if th < 0.07:
        th = 0.0
    r = minimize(lambda z: loss(th, z[0] * 0.004, z[1] * 0.004), [0, 0], method='Nelder-Mead',
                 options=dict(initial_simplex=[[0, 0], [1.2, 0], [0, 1.2]], xatol=0.05, maxiter=200))
    dx, dz = np.clip(r.x * 0.004, -0.02, 0.02)
    if th > 0:                                          # an open door does not fix the oven position: keep the fitted one
        dx, dz = 0.0, 0.0
    if th > 0:
        th = float(minimize_scalar(lambda a: loss(a, dx, dz), bounds=(max(th - 0.05, 0), th + 0.05), method='bounded').x)
    loss(th, dx, dz)
    return th, float(dx), float(dz)


# ---------------------------------------------------------------- ray casting
class Camera:
    def __init__(self, pos=(0, 0, 0), R=None, f=None):
        self.pos = np.array(pos, float)
        self.R = robot.RWC if R is None else R            # world -> camera
        self.f = robot.F if f is None else f
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        d = np.stack([(u - 320) / self.f, (v - 240) / self.f, np.ones_like(u, float)], -1)
        self.rays = d @ self.R                            # world directions, depth along the axis = t

    def box_of(self, pts, pad=2):
        """Screen rectangle that contains these world points (the whole screen if one is behind the camera)."""
        q = (pts - self.pos) @ self.R.T
        if np.any(q[:, 2] < 0.05):
            return 0, H, 0, W
        uv = self.f * q[:, :2] / q[:, 2:] + [320, 240]
        x0, y0 = np.clip(np.floor(uv.min(0)) - pad, 0, [W, H]).astype(int)
        x1, y1 = np.clip(np.ceil(uv.max(0)) + pad, 0, [W, H]).astype(int)
        return y0, y1, x0, x1


def ray_box(o, d, lo, hi):
    """Slab test in box coordinates. Returns t (inf if missed) and face index 0..5 (-x +x -y +y -z +z)."""
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    t0, t1 = (lo - o) / d, (hi - o) / d
    near, far = np.minimum(t0, t1), np.maximum(t0, t1)
    tn, tf = near.max(-1), far.min(-1)
    axis = near.argmax(-1)
    face = 2 * axis + (np.take_along_axis(d, axis[..., None], -1)[..., 0] < 0)
    return np.where((tn <= tf) & (tn > 0.02), tn, np.inf), face


def ray_capsule(o, d, a, b, r):
    """Returns t (inf if missed) and the surface normal."""
    ba, oa = b - a, o - a
    baba, bard, baoa = ba @ ba, d @ ba, ba @ oa
    rdoa, oaoa, rdrd = d @ oa, oa @ oa, np.sum(d * d, -1)
    best = np.full(rdrd.shape, np.inf)
    if baba > 1e-12:
        A = baba * rdrd - bard ** 2
        B = baba * rdoa - baoa * bard
        C = baba * oaoa - baoa ** 2 - r * r * baba
        h = B * B - A * C
        t = (-B - np.sqrt(np.maximum(h, 0))) / np.maximum(A, 1e-12)
        y = baoa + t * bard
        best = np.where((h >= 0) & (y > 0) & (y < baba) & (t > 0.02), t, best)
    for c in (a, b):
        oc = o - c
        B = d @ oc
        h = B * B - rdrd * (oc @ oc - r * r)
        t = (-B - np.sqrt(np.maximum(h, 0))) / rdrd
        best = np.where((h >= 0) & (t > 0.02) & (t < best), t, best)
    hit = np.isfinite(best)
    n = np.zeros(d.shape)
    if hit.any():
        p = o + d[hit] * best[hit][:, None]
        s = np.clip((p - a) @ ba / max(baba, 1e-12), 0, 1)
        n[hit] = (p - a - s[:, None] * ba) / r
    return best, n


def cast_capsule(cam, p0, p1, r):
    """Capsule restricted to its screen rectangle: returns (slices, t, normal) or None."""
    ends = np.array([p0, p1])
    corners = np.concatenate([ends + r * np.array([i, j, k]) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
    y0, y1, x0, x1 = cam.box_of(corners)
    if y1 <= y0 or x1 <= x0:
        return None
    sl = (slice(y0, y1), slice(x0, x1))
    t, n = ray_capsule(cam.pos, cam.rays[sl], p0, p1, r)
    return sl, t, n


def cast_door(cam, th):
    """Door at angle th: returns (slices, t, face, hit points in door coordinates) or None."""
    d = physics.Door()
    y0, y1, x0, x1 = cam.box_of(door_corners(th))
    if y1 <= y0 or x1 <= x0:
        return None
    sl = (slice(y0, y1), slice(x0, x1))
    M = d.base @ d.rot(th)
    o = (cam.pos - d.pivot()) @ M + d.hinge
    ray = cam.rays[sl] @ M
    o = o - [0, 0, d.roll * (o[0] - d.hi[0] / 2)]           # the roll of the door is a small shear
    ray = ray.copy()
    ray[..., 2] -= d.roll * ray[..., 0]
    t, face = ray_box(o, ray, d.lo, d.hi)
    local = o + ray * np.where(np.isfinite(t), t, 0)[..., None]
    return sl, t, face, local


def door_mask(cam, rob, i, th):
    """Visible part of the door: the rays that meet the door before any part of the robot."""
    out = np.zeros((H, W), bool)
    c = cast_door(cam, th)
    if c is None:
        return out
    sl, t, _f, _l = c
    z = np.full((H, W), np.inf)
    for side in robot.SIDES:
        for _n, p0, p1, r, _c in robot.capsules(rob, i, side):
            k = cast_capsule(cam, p0, p1, r)
            if k:
                s2, t2, _ = k
                z[s2] = np.minimum(z[s2], t2)
    out[sl] = np.isfinite(t) & (t < z[sl])
    return out
