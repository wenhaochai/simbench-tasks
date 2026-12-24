"""Own renderer (triangle meshes + the z-buffer in engine.c): robot visual model, cups, shadows, background."""
import ctypes as C

import cv2
import numpy as np

import model as M
import physics as PH

LIGHT = np.array([0.15, -0.25, 1.0]); LIGHT /= np.linalg.norm(LIGHT)
ID_ROBOT, ID_CUP = 1, 2


# ---------------------------------------------------------------- meshes: (tri (n,3,3), normals (n,3,3), colour (n,3))
class Mesh:
    def __init__(self):
        self.t, self.n, self.c = [], [], []

    def add(self, tri, nrm, col):
        tri = np.asarray(tri, float)
        self.t.append(tri)
        self.n.append(np.broadcast_to(nrm, tri.shape).copy())
        self.c.append(np.broadcast_to(np.asarray(col, float), (len(tri), 3)).copy())

    def get(self):
        if not self.t:
            return np.zeros((0, 3, 3)), np.zeros((0, 3, 3)), np.zeros((0, 3))
        return np.concatenate(self.t), np.concatenate(self.n), np.concatenate(self.c)


def _frame(d):
    d = d / np.linalg.norm(d)
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(d, a); u /= np.linalg.norm(u)
    return u, np.cross(d, u)


def quads(p00, p10, p11, p01):
    return np.concatenate([np.stack([p00, p10, p11], 1), np.stack([p00, p11, p01], 1)])


def revolve(mesh, origin, axis, profile, col, seg=28, caps=True):
    """Surface of revolution. profile: list of (radius, height along axis)."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    u, v = _frame(axis)
    a = np.linspace(0, 2 * np.pi, seg + 1)
    rad = np.cos(a)[:, None] * u + np.sin(a)[:, None] * v
    pr = np.array(profile, float)
    for (r0, h0), (r1, h1) in zip(pr[:-1], pr[1:]):
        p0 = origin + axis * h0 + rad * r0
        p1 = origin + axis * h1 + rad * r1
        sl = np.array([h1 - h0, r0 - r1]); sl = sl / (np.linalg.norm(sl) + 1e-12)
        nr = rad * sl[0] + axis * sl[1]
        tri = quads(p0[:-1], p0[1:], p1[1:], p1[:-1])
        nrm = quads(nr[:-1], nr[1:], nr[1:], nr[:-1])
        mesh.add(tri, nrm, col)
    if caps:
        for (r, h), s in ((pr[0], -1), (pr[-1], 1)):
            if r <= 0:
                continue
            c = origin + axis * h
            ring = c + rad * r
            tri = np.stack([np.broadcast_to(c, ring[:-1].shape), ring[:-1], ring[1:]], 1)
            mesh.add(tri, axis * s, col)


def cylinder(mesh, p0, p1, r, col, seg=24, bevel=0.006):
    d = p1 - p0
    L = np.linalg.norm(d)
    if L < 1e-6:
        return
    b = min(bevel, r * 0.4, L * 0.4)
    revolve(mesh, p0, d, [(r - b, 0), (r, b), (r, L - b), (r - b, L)], col, seg)


def prism(mesh, T, poly, axis_lo, axis_hi, col, axis=0):
    """Extrude a polygon (given in the two other coordinates) along `axis` of frame T."""
    poly = np.asarray(poly, float)
    other = [i for i in range(3) if i != axis]
    n = len(poly)

    def pts(a):
        p = np.zeros((n, 3)); p[:, axis] = a; p[:, other] = poly
        return p @ T[:3, :3].T + T[:3, 3]
    lo, hi = pts(axis_lo), pts(axis_hi)
    ax = T[:3, axis]
    c = (lo.mean(0) + hi.mean(0)) / 2
    for i in range(n):
        j = (i + 1) % n
        tri = quads(lo[i:i + 1], lo[j:j + 1], hi[j:j + 1], hi[i:i + 1])
        nr = np.cross(lo[j] - lo[i], ax); nr /= np.linalg.norm(nr) + 1e-12
        if nr @ ((lo[i] + lo[j] + hi[i] + hi[j]) / 4 - c) < 0:
            nr = -nr
        mesh.add(tri, nr, col)
    for face, s in ((lo, -1), (hi, 1)):
        fc = face.mean(0)
        tri = np.stack([np.broadcast_to(fc, face.shape), face, np.roll(face, -1, 0)], 1)
        mesh.add(tri, ax * s, col)


def box(mesh, T, lo, hi, col):
    prism(mesh, T, [(lo[1], lo[2]), (hi[1], lo[2]), (hi[1], hi[2]), (lo[1], hi[2])], lo[0], hi[0], col, axis=0)


def tube(mesh, pts, r, col, seg=8):
    """Thin tube along a polyline (vectorised)."""
    pts = np.asarray(pts, float)
    d = np.gradient(pts, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    u = np.cross(d, [0.577, 0.578, 0.579])
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
    v = np.cross(d, u)
    a = np.linspace(0, 2 * np.pi, seg + 1)
    rad = np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * v[:, None]
    ring = pts[:, None] + r * rad
    q = lambda A: quads(A[:-1, :-1].reshape(-1, 3), A[:-1, 1:].reshape(-1, 3), A[1:, 1:].reshape(-1, 3),
                        A[1:, :-1].reshape(-1, 3))
    mesh.add(q(ring), q(rad), col)


def bezier(P, n=24):
    s = np.linspace(0, 1, n)[:, None]
    return ((1 - s) ** 3 * P[0] + 3 * s * (1 - s) ** 2 * P[1] + 3 * s ** 2 * (1 - s) * P[2] + s ** 3 * P[3])


# ---------------------------------------------------------------- the robot (colours BGR)
BLACK = (30, 29, 28); BLACK2 = (40, 39, 38); DARK = (22, 21, 20); SILVER = (185, 182, 178); LABEL = (205, 205, 200)


# radii and half-lengths of the arm's visual parts, metres (measured and adjusted on the dev videos)
DIM = dict(elbow_n=0.047, elbow_p=0.024, elbow_r=0.039, fore_r1=0.036, fore_r2=0.031, wrist_l=0.036, wrist_r=0.031,
           link_r=0.030, upper_r=0.027, shoulder_r=0.042, body_w=0.033, rail_l=0.071, rail_x=0.018)


def _robot_parts(q):
    """All rigid parts built at pose q, grouped by the frame they move with: -1 world, 0..5 joint frames,
    'f-1' / 'f1' the two fingers (hand frame, built closed)."""
    parts = {k: Mesh() for k in (-1, 1, 2, 4, 5, 'f-1', 'f1')}
    L = [T[0] for T in M.fk_links(q[None])]
    p = [T[:3, 3] for T in L]
    z = [T[:3, 2] for T in L]
    Th = L[5]
    R, x = Th[:3, :3], Th[:3, 3]
    H = lambda a, b, c: x + R @ np.array([a, b, c], float)
    base = np.array([0.0, 0, 0])
    # base and shoulder
    m = parts[-1]
    cylinder(m, base + [0, 0, -0.01], base + [0, 0, 0.075], 0.045, BLACK2)
    cylinder(m, base + [0, 0, 0.075], p[0] + [0, 0, 0.03], 0.040, BLACK)
    # shoulder joint and upper arm (move with joint frame 1)
    m = parts[1]
    cylinder(m, p[1] - z[1] * 0.048, p[1] + z[1] * 0.048, DIM['shoulder_r'], BLACK2)
    cylinder(m, p[1], p[2], DIM['upper_r'], BLACK)
    # elbow and forearm (joint frame 2)
    m = parts[2]
    cylinder(m, p[2] - z[2] * DIM['elbow_n'], p[2] + z[2] * DIM['elbow_p'], DIM['elbow_r'], BLACK2)
    d = p[3] - p[2]; d /= np.linalg.norm(d)
    cylinder(m, p[2] + d * 0.02, p[2] + d * 0.13, DIM['fore_r1'], BLACK)
    cylinder(m, p[2] + d * 0.12, p[3] - d * 0.022, DIM['fore_r2'], BLACK)
    # wrist motor and last link (joint frame 4)
    m = parts[4]
    cylinder(m, p[4] - z[4] * DIM['wrist_l'], p[4] + z[4] * DIM['wrist_l'], DIM['wrist_r'], BLACK2)
    d6 = x - p[4]; d6 /= np.linalg.norm(d6)
    cylinder(m, p[4], p[4] + d6 * 0.090, DIM['link_r'], BLACK)
    revolve(m, p[4] + d6 * 0.050, d6, [(DIM['link_r'] + 0.001, 0), (DIM['link_r'] + 0.001, 0.017)], LABEL, caps=False)
    # gripper body (hand frame)
    m = parts[5]
    yc = M.FINGER_YC
    box(m, Th, (-0.028, yc - DIM['body_w'], -0.002), (0.024, yc + DIM['body_w'], 0.058), BLACK)
    rl = DIM['rail_l']
    box(m, Th, (-0.022, yc - rl, 0.052), (DIM['rail_x'], yc + rl, 0.072), BLACK2)
    for s in (-1, 1):   # rail end caps
        box(m, Th, (-0.010, yc + s * rl - 0.012, 0.055), (DIM['rail_x'] + 0.006, yc + s * rl + 0.012, 0.072), BLACK)
    for s in (-1, 1):
        f = parts['f%d' % s]
        # carriage that slides on the rail
        box(f, Th, (-0.026, min(yc + s * 0.004, yc + s * 0.024), 0.050), (0.004, max(yc + s * 0.004, yc + s * 0.024), 0.078), BLACK)
        # claw-shaped finger: straight pad, curved back
        outer = [(0.006, 0.139), (0.0085, 0.128), (0.012, 0.115), (0.017, 0.101), (0.024, 0.087), (0.030, 0.078),
                 (0.031, 0.066)]
        poly = [(yc, 0.062), (yc, 0.1385), (yc + s * 0.002, 0.140)] + [(yc + s * a, b) for a, b in outer]
        prism(f, Th, poly, M.FINGER_X - 0.0085, M.FINGER_X + 0.0085, DARK, axis=0)
    # wrist camera: mount plate, bracket, silver body, two screws
    plate = [(-0.074, -0.001), (-0.068, -0.008), (-0.008, -0.008), (0.006, 0.000), (0.006, 0.017), (-0.074, 0.017)]
    prism(m, Th, plate, -0.0870, -0.0795, BLACK, axis=0)
    box(m, Th, (-0.086, -0.022, -0.010), (-0.028, 0.022, -0.001), BLACK)
    body = [(-0.070, 0.015), (0.004, 0.015), (0.010, 0.022), (0.010, 0.037), (0.004, 0.043), (-0.070, 0.043),
            (-0.078, 0.037), (-0.078, 0.022)]
    prism(m, Th, body, -0.0815, -0.056, SILVER, axis=0)
    for yy in (-0.0601, -0.0160):
        c = H(-0.0872, yy, 0.0114)
        revolve(m, c, -R[:, 0], [(0.0068, 0), (0.0058, 0.0016)], (196, 196, 192), seg=16)
        revolve(m, c - R[:, 0] * 0.0017, -R[:, 0], [(0.0022, 0), (0.0022, 0.0006)], (110, 110, 108), seg=8)
    for i in range(18):   # ventilation slots
        yy = -0.062 + i * 0.0036
        box(m, Th, (-0.0822, yy, 0.0245), (-0.0814, yy + 0.0017, 0.0300), (35, 35, 35))
    # to local coordinates of the carrying frame
    out = {}
    for k, mesh in parts.items():
        tri, nrm, col = mesh.get()
        if k != -1:
            T = L[5 if isinstance(k, str) else k]
            tri = (tri - T[:3, 3]) @ T[:3, :3]
            nrm = nrm @ T[:3, :3]
        out[k] = (tri, nrm, col)
    return out


_PARTS = None


def robot_mesh(q, gripper):
    """(tri, normals, colours) of the whole arm for joint angles q and gripper opening."""
    global _PARTS
    if _PARTS is None:
        _PARTS = _robot_parts(np.array([0.0, 1.0, -1.0, 0.0, 0.8, 0.0]))
    L = [T[0] for T in M.fk_links(q[None])]
    p = [T[:3, 3] for T in L]
    R, x = L[5][:3, :3], L[5][:3, 3]
    H = lambda a, b, c: x + R @ np.array([a, b, c], float)
    tris, nrms, cols = [], [], []
    for k, (tri, nrm, col) in _PARTS.items():
        if k != -1:
            T = L[5 if isinstance(k, str) else k]
            if isinstance(k, str):
                tri = tri + [0, int(k[1:]) * max(float(gripper), 0.0) / 2, 0]
            tri = tri @ T[:3, :3].T + T[:3, 3]
            nrm = nrm @ T[:3, :3].T
        tris.append(tri); nrms.append(nrm); cols.append(col)
    # cables (their shape depends on two frames, so they are rebuilt each time)
    m = Mesh()
    d = p[3] - p[2]; d /= np.linalg.norm(d)
    # usb cable from the camera to the forearm (control points fitted to the dev frames)
    a = H(-0.0815, -0.0715, 0.024)
    end = p[2] + d * 0.11 + np.array([-0.004, 0.005, -0.014])
    P = [a, a + R @ np.array([0.022, -0.142, -0.013]) + np.array([-0.003, -0.044, -0.012]),
         end + np.array([0.080, -0.066, -0.054]), end]
    tube(m, bezier(P, 22), 0.0030, (45, 44, 43), seg=6)
    # short second lead: loop beside the wrist
    P = [H(0.0009, 0.0364, -0.028), H(0.0484, -0.154, -0.040), H(0.0122, -0.107, -0.011), H(-0.043, 0.075, 0.043)]
    tube(m, bezier(P, 18)[:13], 0.0028, (45, 44, 43), seg=5)
    tri, nrm, col = m.get()
    tris.append(tri); nrms.append(nrm); cols.append(col)
    return np.concatenate(tris), np.concatenate(nrms), np.concatenate(cols)


# ---------------------------------------------------------------- cups
def cup_mesh(seg=40):
    """Cup in its own frame (origin at mouth centre): ribbed wall, rolled lip at the mouth, closed end."""
    m = Mesh()
    rb, rt, h = M.CUP_RB, M.CUP_RT, M.CUP_H
    o, ax = np.zeros(3), np.array([0, 0, 1.0])
    wall = (204, 201, 195)
    r_at = lambda f: rb - 0.0012 + (rt - rb + 0.0012) * f
    prof = [(rb - 0.0005, 0.0), (rb, 0.0016), (rb - 0.0008, 0.0035), (r_at(0.04), 0.0045)]
    revolve(m, o, ax, prof, (210, 208, 204), seg, caps=False)          # lip
    fs = [0.045, 0.30, 0.55, 0.80, 0.955]
    for f0, f1, k in zip(fs[:-1], fs[1:], (1.035, 1.01, 0.99, 0.97)):   # thinner plastic looks darker higher up
        revolve(m, o, ax, [(r_at(f0), h * f0), (r_at(f1), h * f1)], np.multiply(wall, k), seg, caps=False)
    revolve(m, o, ax, [(r_at(0.955), h * 0.955), (rt, h - 0.0022), (rt - 0.0012, h - 0.0004)], (208, 205, 200), seg, caps=False)
    revolve(m, o, ax, [(rt - 0.0012, h - 0.0004), (rt - 0.003, h - 0.0012)], (199, 196, 191), seg, caps=False)
    revolve(m, o, ax, [(rt - 0.003, h - 0.0012), (rt * 0.5, h - 0.0008), (0.0, h - 0.0008)], (210, 205, 201), seg, caps=False)
    return m.get()


# ---------------------------------------------------------------- shading and rasterisation
def shade(nrm, col, pts, eye, gloss):
    view = eye - pts
    view /= np.linalg.norm(view, axis=-1, keepdims=True) + 1e-12
    n = nrm / (np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-12)
    n = np.where((n * view).sum(-1, keepdims=True) < 0, -n, n)
    diff = np.clip(n @ LIGHT, 0, 1)
    hv = view + LIGHT
    hv /= np.linalg.norm(hv, axis=-1, keepdims=True)
    spec = np.clip((n * hv).sum(-1), 0, 1) ** 24
    return np.clip(col[:, None, :] * (0.62 + 0.45 * diff[..., None]) + gloss * spec[..., None], 0, 255)


def draw(cam, meshes, W=M.W, H=M.H, img=None, zbuf=None, idbuf=None):
    """meshes: list of (tri, nrm, col, id, gloss). Draws into img/zbuf/idbuf."""
    if zbuf is None:
        zbuf = np.zeros((H, W), np.float32)
    lib = PH.lib()
    P, Cc, I = [], [], []
    for tri, nrm, col, ident, gloss in meshes:
        if not len(tri):
            continue
        P.append(cam.project(tri))
        if img is not None:
            Cc.append(shade(nrm, col, tri, cam.pos, gloss))
        I.append(np.full(len(tri), ident, np.int32))
    if not P:
        return zbuf
    P = np.ascontiguousarray(np.concatenate(P), np.float64)
    I = np.ascontiguousarray(np.concatenate(I))
    col_arr = np.ascontiguousarray(np.concatenate(Cc), np.float32) if img is not None else None
    lib.raster(P.ctypes.data_as(C.c_void_p),
               col_arr.ctypes.data_as(C.c_void_p) if col_arr is not None else None,
               I.ctypes.data_as(C.c_void_p), C.c_int(len(I)), C.c_int(W), C.c_int(H),
               zbuf.ctypes.data_as(C.c_void_p),
               img.ctypes.data_as(C.c_void_p) if img is not None else None,
               idbuf.ctypes.data_as(C.c_void_p) if idbuf is not None else None)
    return zbuf


class Scene:
    def __init__(self):
        self.cup = cup_mesh(40)

    def cups(self, poses):
        tri, nrm, col = self.cup
        out = []
        for p in poses:
            R = M.rot_from_q(p[3:])
            out.append((tri @ R.T + p[:3], nrm @ R.T, col, ID_CUP, 25.0))
        return out

    def robot(self, q, g):
        return [robot_mesh(q, g) + (ID_ROBOT, 45.0)]

    def mask(self, cam, poses, q, g):
        """Visible part of the cups: cups drawn against the robot in the z-buffer."""
        ids = np.zeros((M.H, M.W), np.int32)
        draw(cam, self.cups(poses) + self.robot(q, g), idbuf=ids)
        return ids == ID_CUP


def robot_state(rob, t):
    q = np.array([np.interp(t + M.TAU, rob['t'], rob['joints'][:, j]) for j in range(6)])
    return q, np.interp(t + M.TAU, rob['t'], rob['gripper'])
