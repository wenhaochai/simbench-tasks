"""Projection and z-buffer rasterisation of the scene; also gives the visible rope mask."""
import ctypes
import numpy as np
import robot, robot_mesh, simcore

LIB = simcore.LIB
W, H = 640, 480


class Camera:
    """pin-hole camera; the recorded one also has radial distortion"""

    def __init__(self, R=None, t=None, f=None, recorded=True, cx=W / 2, cy=H / 2):
        self.recorded = recorded
        if recorded:
            self.R, self.t = robot.CAM_R, robot.CAM_T
        else:
            self.R, self.t, self.f, self.cx, self.cy = R, t, f, cx, cy
        self.pos = -self.R.T @ self.t

    def project(self, P, scale=1.0):
        c = P @ self.R.T + self.t
        if self.recorded:
            uv = robot.camera_to_pixels(c)
        else:
            z = np.maximum(c[..., 2], 1e-3)
            uv = np.stack([self.f * c[..., 0] / z + self.cx, self.f * c[..., 1] / z + self.cy], -1)
        if scale != 1.0:
            uv = (uv + 0.5) * scale - 0.5
        return np.concatenate([uv, c[..., 2:3]], -1)


def subdivide(tris, limit):
    """split long triangles so that lens distortion bends their edges"""
    for _ in range(3):
        e = np.linalg.norm(tris - tris[:, [1, 2, 0]], axis=2).max(1)
        big = e > limit
        if not big.any():
            break
        t = tris[big]; m = (t + t[:, [1, 2, 0]]) / 2
        four = np.stack([np.stack([t[:, 0], m[:, 0], m[:, 2]], 1), np.stack([m[:, 0], t[:, 1], m[:, 1]], 1),
                         np.stack([m[:, 2], m[:, 1], t[:, 2]], 1), np.stack([m[:, 0], m[:, 1], m[:, 2]], 1)], 1)
        tris = np.concatenate([tris[~big], four.reshape(-1, 3, 3)])
    return tris


class Buffer:
    def __init__(self, camera, scale=1, image=None, size=None):
        self.cam, self.scale = camera, scale
        self.w, self.h = size or (W * scale, H * scale)
        if image is not None:
            self.h, self.w = image.shape[:2]
        self.depth = np.full((self.h, self.w), np.inf, np.float32)
        self.ids = np.zeros((self.h, self.w), np.int32)
        self.image = None
        if image is not None:
            self.image = np.ascontiguousarray(image, np.uint8)

    def draw(self, tris, colours, ident):
        """tris (n,3,3) in world, colours (n,3)"""
        if len(tris) == 0:
            return
        uvz = np.ascontiguousarray(self.cam.project(tris, self.scale), float)
        col = np.ascontiguousarray(colours, np.uint8)
        ids = np.full(len(tris), ident, np.int32)
        LIB.raster(self.w, self.h, len(tris), simcore.ptr(uvz), simcore.ptr(col, ctypes.c_uint8),
                   simcore.ptr(ids, ctypes.c_int32), simcore.ptr(self.depth, ctypes.c_float),
                   simcore.ptr(self.image, ctypes.c_uint8) if self.image is not None else None,
                   simcore.ptr(self.ids, ctypes.c_int32))


LIGHT = np.array([-0.35, -0.25, 0.9]); LIGHT /= np.linalg.norm(LIGHT)


def shade(tris, colour, amount=0.35):
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    k = (1 - amount) + amount * np.abs(n @ LIGHT) * 1.15
    return np.clip(k[:, None] * np.array(colour, float)[None], 0, 255)


def robot_triangles_split(R, p, b, limit):
    """like robot_triangles for one body, with long triangles split"""
    T, C = [], []
    for tris, col in robot_mesh.MESHES[b]:
        w = subdivide(tris @ R[b].T + p[b], limit)
        T.append(w)
        C.append(shade(w, col, 0.25))
    return np.concatenate(T), np.concatenate(C)


def robot_triangles(R, p, bodies=range(7)):
    """R (7,3,3), p (7,3) of one instant -> triangles, colours"""
    T, C = [], []
    for b in bodies:
        for tris, col in robot_mesh.MESHES[b]:
            w = tris @ R[b].T + p[b]
            T.append(w)
            C.append(shade(w, col, 0.25))
    return np.concatenate(T), np.concatenate(C)


# ---------------------------------------------------------------- the rope
def ico():
    t = (1 + 5 ** 0.5) / 2
    V = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
                  (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float)
    V /= np.linalg.norm(V, axis=1)[:, None]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    return V[np.array(F)]


ICO = ico()
ANG = np.linspace(0, 2 * np.pi, 8, endpoint=False)


def tube(X, radius):
    """triangles of a tube along the particle chain, with round joints where it is thick"""
    n = len(X)
    T = np.gradient(X, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1), 1e-9)[:, None]
    U = np.zeros_like(X); u = np.cross(T[0], [0, 0, 1.0])
    if np.linalg.norm(u) < 1e-3:
        u = np.cross(T[0], [1.0, 0, 0])
    for i in range(n):
        u = u - T[i] * (u @ T[i]); u /= max(np.linalg.norm(u), 1e-9); U[i] = u
    V = np.cross(T, U)
    ring = X[:, None] + radius[:, None, None] * (np.cos(ANG)[None, :, None] * U[:, None] + np.sin(ANG)[None, :, None] * V[:, None])
    a = ring[:-1]; b = ring[1:]
    a1 = np.roll(a, -1, 1); b1 = np.roll(b, -1, 1)
    tris = np.concatenate([np.stack([a, a1, b1], 2).reshape(-1, 3, 3), np.stack([a, b1, b], 2).reshape(-1, 3, 3)])
    caps = ICO[None] * radius[[0, -1], None, None, None] + X[[0, -1], None, None]
    return np.concatenate([tris, caps.reshape(-1, 3, 3)])


def knots(X, S, radius):
    idx = np.nonzero(S['kn'] > 0.5)[0]
    return (ICO[None] * radius[idx, None, None, None] + X[idx, None, None]).reshape(-1, 3, 3)


def bead_mesh(X, S, u, radius, half, hole=0.0032, n=6):
    """hex nut on the rope at arc position u"""
    s = S['s']
    c = np.array([np.interp(u, s, X[:, k]) for k in range(3)])
    a = np.array([np.interp(u + 0.006, s, X[:, k]) for k in range(3)])
    b = np.array([np.interp(u - 0.006, s, X[:, k]) for k in range(3)])
    d = a - b; d /= max(np.linalg.norm(d), 1e-9)
    e = np.cross(d, [0, 0, 1.0])
    if np.linalg.norm(e) < 1e-3:
        e = np.cross(d, [1.0, 0, 0])
    e /= np.linalg.norm(e); f = np.cross(d, e)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rim = np.cos(ang)[:, None] * e + np.sin(ang)[:, None] * f
    out0 = c - d * half + rim * radius; out1 = c + d * half + rim * radius
    in0 = c - d * half + rim * hole; in1 = c + d * half + rim * hole
    T = []
    for i in range(n):
        j = (i + 1) % n
        for q in ((out0[i], out0[j], out1[j], out1[i]), (in0[i], in1[i], in1[j], in0[j]),
                  (out0[i], in0[i], in0[j], out0[j]), (out1[i], out1[j], in1[j], in1[i])):
            T += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    return np.array(T)


ROPE_ID, BEAD_ID, ROBOT_ID = 2, 3, 1


def rope_triangles(X, S, u, P):
    rad = P['r_render'] + (P['r_render_knot'] - P['r_render']) * S['kn']
    tip = np.clip(1 - np.minimum(S['s'], S['s'][-1] - S['s']) / 0.012, 0, 1)
    rad = np.maximum(rad, P['r_render'] + (P['r_render_knot'] * 0.85 - P['r_render']) * tip)
    body = np.concatenate([tube(X, rad), knots(X, S, rad)])
    bead = bead_mesh(X, S, u, P['r_render_bead'], P['bead_half'])
    return body, bead


def rope_mask(X, S, u, R, p, P, camera=None, scale=2):
    """visible pixels of the rope (bead included) behind which the arm may hide"""
    camera = camera or Camera()
    buf = Buffer(camera, scale)
    body, bead = rope_triangles(X, S, u, P)
    zero = np.zeros((len(body), 3))
    buf.draw(body, zero, ROPE_ID)
    buf.draw(bead, zero[:len(bead)], BEAD_ID)
    if (buf.ids > 0).any():
        T, C = robot_triangles(R, p, bodies=range(1, 7))
        buf.draw(subdivide(T, 0.03), np.zeros((len(subdivide(T, 0.03)), 3)), ROBOT_ID)
    m = buf.ids >= ROPE_ID
    if scale == 2:
        return (m[0::2, 0::2].astype(np.uint8) + m[1::2, 0::2] + m[0::2, 1::2] + m[1::2, 1::2]) >= 2
    return m
