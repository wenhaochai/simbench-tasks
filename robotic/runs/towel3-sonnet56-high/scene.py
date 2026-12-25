"""Scene model: camera, the two arms (kinematics + shapes), the towel, and the call into the C++ engine.

World frame = base frame of the left arm (x away from the camera, y left, z up).
All constants below were fitted once on the three dev videos (see NOTES.md); nothing is fitted per test video
except the towel's start shape, which comes from first.png's mask.
"""
import ctypes
import json
import os
import subprocess
import tempfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
W_IMG, H_IMG = 640, 480
with open(os.path.join(HERE, 'params.json')) as _f:
    CFG = json.load(_f)
CAM = CFG['camera']          # f, cx, cy, k1, rvec, tvec
BASE_R = CFG['right_base']   # x, y, z, yaw of the right arm's base in the world frame
P0 = CFG['params']


# ---------------------------------------------------------------- engine
def _load_engine():
    path = os.path.join(HERE, 'engine.so')
    try:
        lib = ctypes.CDLL(path)
    except OSError:  # rebuild in a temporary directory if the shipped binary does not load here
        path = os.path.join(tempfile.mkdtemp(), 'engine.so')
        subprocess.check_call(['g++', '-O3', '-march=native', '-ffast-math', '-fno-finite-math-only', '-shared',
                               '-fPIC', os.path.join(HERE, 'engine.cpp'), '-o', path])
        lib = ctypes.CDLL(path)
    d = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    i = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
    fl = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
    I, D = ctypes.c_int, ctypes.c_double
    lib.simulate.argtypes = [I, d, d, I, i, d, d, I, I, d, d, I, I, I, D, d, i, i, d]
    lib.simulate.restype = I
    lib.raster.argtypes = [I, d, d, d, i, i, I, I, ctypes.c_void_p, I, I, ctypes.c_void_p, fl, i]
    lib.raster.restype = None
    return lib


ENGINE = _load_engine()

# ---------------------------------------------------------------- kinematics
# Joint axes and points of the arm at q = 0 (recovered from robot.npz: reproduces `hand` to 1e-15 m).
AXES = np.array([[0, 0, 1], [0, 1, 0], [0, -1, 0], [0, -1, 0], [0, 0, -1], [1, 0, 0]], float)
POINTS = np.array([[0, 0, 0], [0.02, 0, 0.104], [-0.244, 0, 0.104], [0.001, 0, 0.164], [0.075, 0, 0],
                   [0, 0, 0.164]], float)
PH = np.array([0.245, 0.0, 0.164])   # hand point at q = 0


def fk_frames(q):
    """q (n,6) -> list of 7 (R (n,3,3), t (n,3)) mapping q=0 coordinates of link k to the arm's base frame."""
    n = len(q)
    R = np.repeat(np.eye(3)[None], n, 0)
    t = np.zeros((n, 3))
    out = [(R.copy(), t.copy())]
    for j in range(6):
        Rj = Rotation.from_rotvec(AXES[j][None] * q[:, j, None]).as_matrix()
        t = t + np.einsum('nij,nj->ni', R, POINTS[j] - Rj @ POINTS[j])
        R = R @ Rj
        out.append((R.copy(), t.copy()))
    return out


def to_world(arm, offsets=None):
    """rigid transform (M, o) from an arm's base frame into the world frame"""
    o = np.zeros(3) if offsets is None else np.array(offsets, float)
    if arm == 'left':
        return np.eye(3), o
    c, s = np.cos(BASE_R[3]), np.sin(BASE_R[3])
    M = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return M, np.array(BASE_R[:3]) + o


def joints_at(rob, arm, frames, dt):
    """joint angles and gripper at fractional video frame numbers; dt = video-to-log offset in frames"""
    t = np.asarray(rob['t'], float)
    idx = np.arange(len(t))
    k = np.clip(frames + dt, 0, len(t) - 1)
    q = np.stack([np.interp(k, idx, rob['joints_' + arm][:, j]) for j in range(6)], 1)
    g = np.interp(k, idx, rob['gripper_' + arm])
    return q, g


# ---------------------------------------------------------------- camera
_RC = Rotation.from_rotvec(CAM['rvec']).as_matrix()
_TC = np.array(CAM['tvec'])
CAM_POS = -_RC.T @ _TC


def cam_coords(P):
    return P @ _RC.T + _TC


def project(P):
    """world points (...,3) -> pixels (...,2) and depth (...)"""
    Pc = P @ _RC.T + _TC
    z = Pc[..., 2]
    xy = Pc[..., :2] / np.maximum(z, 0.03)[..., None]
    r2 = np.minimum((xy ** 2).sum(-1, keepdims=True), 4.0)
    return CAM['f'] * xy * (1 + CAM['k1'] * r2) + [CAM['cx'], CAM['cy']], z


def unproject(uv, z):
    """pixels (n,2) -> world points on the horizontal plane of height z"""
    xy = (np.asarray(uv, float) - [CAM['cx'], CAM['cy']]) / CAM['f']
    u = xy.copy()
    for _ in range(8):
        u = xy / (1 + CAM['k1'] * (u ** 2).sum(-1, keepdims=True))
    d = np.c_[u, np.ones(len(u))] @ _RC
    s = (z - CAM_POS[2]) / d[:, 2]
    return CAM_POS + d * s[:, None]


# ---------------------------------------------------------------- towel
def towel_outline(mask):
    """boundary of the start mask split into four sides (far, right, near, left), each a polyline in pixels"""
    m = (mask > 127).astype(np.uint8) if mask.dtype == np.uint8 else mask.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    big = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    m = (lab == big).astype(np.uint8)
    up = cv2.resize(m * 255, None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR)
    cnt = max(cv2.findContours((up > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
              key=cv2.contourArea)[:, 0, :].astype(float)
    cnt = (cnt + 0.5) / 4 - 0.5
    if cv2.contourArea(cnt.astype(np.float32), oriented=True) < 0:   # make it clockwise on screen
        cnt = cnt[::-1]
    # corners: the four vertices of the largest quadrilateral inscribed in the convex hull
    hull = cv2.convexHull(cnt.astype(np.float32))
    eps = 1.0
    ap = hull[:, 0]
    while len(ap) > 16:
        ap = cv2.approxPolyDP(hull, eps, True)[:, 0]
        eps *= 1.3
    ap = np.array(ap, float)
    best, quad = -1, None
    import itertools
    for c in itertools.combinations(range(len(ap)), 4):
        a = cv2.contourArea(ap[list(c)].astype(np.float32))
        if a > best:
            best, quad = a, ap[list(c)]
    ids = sorted(int(np.argmin(((cnt - p) ** 2).sum(1))) for p in quad)
    corners = cnt[ids]
    # far-left corner first (smallest u+v)
    k = int(np.argmin(corners.sum(1)))
    ids = ids[k:] + ids[:k]
    sides = []
    for a, b in zip(ids, ids[1:] + ids[:1]):
        seg = cnt[a:b + 1] if b > a else np.r_[cnt[a:], cnt[:b + 1]]
        sides.append(seg)
    return sides


def _resample(poly, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, poly[:, k]) for k in range(poly.shape[1])], 1)


def make_towel(mask, zplane, spacing):
    """grid of particles (nv rows from far to near, nu columns from left to right) on the plane z = zplane"""
    sides = [unproject(s, zplane) for s in towel_outline(mask)]
    top, right, bottom, left = sides
    length = lambda p: np.linalg.norm(np.diff(_resample(p, 30), axis=0), axis=1).sum()
    wu = 0.5 * (length(top) + length(bottom))
    lv = 0.5 * (length(left) + length(right))
    nu = int(round(wu / spacing)) + 1
    nv = int(round(lv / spacing)) + 1
    T, B = _resample(top, nu), _resample(bottom[::-1], nu)
    L, R = _resample(left[::-1], nv), _resample(right, nv)
    u = np.linspace(0, 1, nu)[None, :, None]
    v = np.linspace(0, 1, nv)[:, None, None]
    c00, c10, c01, c11 = T[0], T[-1], B[0], B[-1]
    P = (1 - v) * T[None] + v * B[None] + (1 - u) * L[:, None] + u * R[:, None] \
        - ((1 - u) * (1 - v) * c00 + u * (1 - v) * c10 + (1 - u) * v * c01 + u * v * c11)
    P[:, :, 2] = zplane
    return P  # (nv, nu, 3)


def grid_topology(P, comp_stretch, comp_shear, comp_bend):
    nv, nu, _ = P.shape
    I = np.arange(nv * nu).reshape(nv, nu)
    pos = P.reshape(-1, 3)
    cons, comp = [], []

    def add(a, b, c):
        e = np.stack([a.ravel(), b.ravel()], 1)
        cons.append(e)
        comp.append(np.full(len(e), c))

    for par in (0, 1):   # red-black order for the structural edges
        add(I[:, par:-1:2], I[:, par + 1::2], comp_stretch)
        add(I[par:-1:2, :], I[par + 1::2, :], comp_stretch)
    add(I[:-1, :-1], I[1:, 1:], comp_shear)
    add(I[:-1, 1:], I[1:, :-1], comp_shear)
    add(I[:, :-2], I[:, 2:], comp_bend)
    add(I[:-2, :], I[2:, :], comp_bend)
    cons = np.ascontiguousarray(np.concatenate(cons), np.int32)
    comp = np.concatenate(comp)
    rest = np.linalg.norm(pos[cons[:, 0]] - pos[cons[:, 1]], axis=1)
    return cons, rest, comp


def grid_exclusions(P, dself):
    """pairs that never collide: neighbours that are closer at rest than the collision distance allows"""
    nv, nu, _ = P.shape
    I = np.arange(nv * nu).reshape(nv, nu)
    start = np.zeros(nv * nu + 1, np.int32)
    out = []
    for r in range(nv):
        for c in range(nu):
            r0, r1, c0, c1 = max(r - 2, 0), min(r + 3, nv), max(c - 2, 0), min(c + 3, nu)
            d = np.linalg.norm(P[r0:r1, c0:c1] - P[r, c], axis=2)
            ring = (np.abs(np.arange(r0, r1) - r)[:, None] <= 1) & (np.abs(np.arange(c0, c1) - c)[None] <= 1)
            sel = I[r0:r1, c0:c1][ring | (d < 1.25 * dself)]
            out.extend(sel.tolist())
            start[I[r, c] + 1] = len(out)
    return start, np.array(out, np.int32)


# ---------------------------------------------------------------- robot collision shapes
def collider_tracks(rob, par, nsamp, spf):
    """boxes of both grippers sampled spf times per video frame: (nsamp, nbox, 15) and friction factors"""
    frames = np.arange(nsamp) / spf
    tracks, mus = [], []
    for arm in ('left', 'right'):
        q, g = joints_at(rob, arm, frames, par['dt'])
        R6, t6 = fk_frames(q)[6]
        M, o = to_world(arm, [par[arm + '_dx'], par[arm + '_dy'], par[arm + '_dz']])
        R = M @ R6
        hand = (t6 + R6 @ PH) @ M.T + o
        fx0, fx1 = par['tip_x'] - par['finger_len'], par['tip_x']
        yc = par['finger_ty'] + (1 - g) * par['finger_stroke']
        boxes = [
            # (centre in hand frame (n,3), half sizes, friction factor)
            (np.stack([np.full(nsamp, 0.5 * (fx0 + fx1)), yc, np.full(nsamp, par['finger_z'])], 1),
             (0.5 * (fx1 - fx0), par['finger_ty'], par['finger_hz']), 1.0),
            (np.stack([np.full(nsamp, 0.5 * (fx0 + fx1)), -yc, np.full(nsamp, par['finger_z'])], 1),
             (0.5 * (fx1 - fx0), par['finger_ty'], par['finger_hz']), 1.0),
            (np.tile([fx0 - 0.014, 0, 0.0], (nsamp, 1)), (0.014, 0.068, 0.018), 0.5),   # carriage / rail
        ]
        for centre, half, mu in boxes:
            c = hand + np.einsum('nij,nj->ni', R, centre)
            tracks.append(np.concatenate([c, R.reshape(nsamp, 9), np.tile(half, (nsamp, 1))], 1))
            mus.append(mu)
    return np.ascontiguousarray(np.stack(tracks, 1)), np.array(mus, float)


# ---------------------------------------------------------------- simulation
def run_sim(rob, mask, overrides=None, spacing=None, substeps=None):
    par = dict(P0)
    if overrides:
        par.update(overrides)
    spacing = spacing or par['spacing']
    substeps = int(substeps or par['substeps'])
    nframes = len(rob['t'])
    zt, rad = par['z_table'], par['radius']
    P = make_towel(mask, zt + rad, spacing)
    nv, nu, _ = P.shape
    n = nv * nu
    cons, rest, comp = grid_topology(P, par['comp_stretch'], par['comp_shear'], par['comp_bend'])
    rest = rest.copy()
    dself = par['self_dist']
    start, excl = grid_exclusions(P, dself)
    mass = np.full(n, par['mass'] / n)
    spf = 5
    nsamp = (nframes - 1) * spf + 2
    boxes, boxmu = collider_tracks(rob, par, nsamp, spf)
    eng = np.array([zt, rad, dself, par['mu_table'], par['mu_self'], par['mu_robot'], par['damping'], 9.81,
                    par['box_round'], par['iterations']], float)
    out = np.zeros((nframes, n, 3))
    pos0 = np.ascontiguousarray(P.reshape(-1, 3))
    err = ENGINE.simulate(n, pos0, mass, len(cons), cons, np.ascontiguousarray(rest), np.ascontiguousarray(comp),
                          boxes.shape[1], nsamp, boxes, boxmu, spf, nframes, substeps, 10.0, eng, start, excl, out)
    if err:
        print('warning: the simulation became unstable')
    return out.reshape(nframes, nv, nu, 3), par


def grid_triangles(nv, nu):
    I = np.arange(nv * nu).reshape(nv, nu)
    a, b, c, d = I[:-1, :-1].ravel(), I[:-1, 1:].ravel(), I[1:, 1:].ravel(), I[1:, :-1].ravel()
    return np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
