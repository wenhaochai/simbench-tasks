"""Initial cup poses from the first mask, kinematic hand trajectory, and the call into engine.c.

The recorded joint angles and gripper opening enter the physics in one place, hand_parts(): it positions the
robot's own solids. The cups are not an input of that function, and nothing here moves a cup after the start state."""
import ctypes as C
import os
import subprocess
import tempfile

import cv2
import numpy as np

import model as M

HERE = os.path.dirname(os.path.abspath(__file__))

PARAMS = dict(
    dt=3.0e-4,
    k=150.0, c=0.25, kt=0.7, ct=0.7,           # cup-cup contact point: stiffness, damping, tangential factors
    mu_table=0.6, mu_cup=0.45, mu_hand=1.2,
    mass=0.012,
    k_hand=120.0, c_hand=0.25, k_table=150.0,   # cup-hand and cup-table contact points
    finger_wt=0.0065, finger_wb=0.028, finger_wx=0.017, tip_z=M.FINGER_TIP_Z,
    grip_off=-0.002,                           # added to the recorded gap between the pads (soft pad layer)
)
ENGINE_KEYS = ['dt', 'k', 'c', 'kt', 'ct', 'mu_table', 'mu_cup', 'mu_hand', 'mass', 'k_hand', 'c_hand', 'k_table']


# ---------------------------------------------------------------- engine loading
def _load():
    """engine.so built from engine.c; if it cannot be loaded, build it again in a temporary folder."""
    try:
        return C.CDLL(os.path.join(HERE, 'engine.so'))
    except OSError:
        tmp = tempfile.mkdtemp()
        obj, so = os.path.join(tmp, 'engine.o'), os.path.join(tmp, 'engine.so')
        subprocess.check_call(['gcc', '-O3', '-ffast-math', '-fPIC', '-c', os.path.join(HERE, 'engine.c'), '-o', obj])
        subprocess.check_call(['gcc', '-shared', obj, '-o', so, '-lm'])
        return C.CDLL(so)


_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = _load()
    return _lib


def _d(a):
    a = np.ascontiguousarray(a, np.float64)
    return a, a.ctypes.data_as(C.POINTER(C.c_double))


def _i(a):
    a = np.ascontiguousarray(a, np.int32)
    return a, a.ctypes.data_as(C.POINTER(C.c_int))


# ---------------------------------------------------------------- initial state from the first frame
def _sil(cam, xy, canvas, val=1):
    pts = M.cup_outline3d(np.array([xy[0], xy[1], M.Z_TABLE]), np.eye(3))
    uv = cam.project(pts)[:, :2]
    h = cv2.convexHull(uv.astype(np.float32))
    cv2.fillConvexPoly(canvas, np.round(h * 16).astype(np.int32), val, cv2.LINE_8, 4)
    return canvas


def estimate_cups(mask, cam=None, n=3):
    """Positions (n,2) on the table of the upside-down cups whose union silhouette best matches `mask`."""
    cam = cam or M.Camera()
    m = (mask > 127).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # candidate grid: table points whose cup centre projects into (a dilation of) the mask
    near = cv2.dilate(m, np.ones((15, 15), np.uint8))
    gx, gy = np.meshgrid(np.arange(0.02, 0.62, 0.005), np.arange(-0.35, 0.36, 0.005), indexing='ij')
    cand = np.c_[gx.ravel(), gy.ravel()]
    mid = cam.project(np.c_[cand, np.full(len(cand), M.Z_TABLE + M.CUP_H * 0.5)])
    u, v = mid[:, 0].round().astype(int), mid[:, 1].round().astype(int)
    ok = (u >= 0) & (u < M.W) & (v >= 0) & (v < M.H)
    ok[ok] = near[v[ok], u[ok]] > 0
    cand = cand[ok]
    sils = []
    canvas = np.zeros((M.H, M.W), np.uint8)
    for xy in cand:
        _sil(cam, xy, canvas)
        sils.append(np.flatnonzero(canvas[::2, ::2]))          # half resolution is enough for the search
        _sil(cam, xy, canvas, 0)
    flat = m[::2, ::2].ravel().astype(bool)
    cat = np.concatenate(sils)
    start = np.r_[0, np.cumsum([len(s) for s in sils])[:-1]]

    def best_add(covered, penalty):
        """candidate that gains most: mask pixels newly covered minus `penalty` x pixels outside the mask"""
        w = np.where(flat, 1.0, -penalty) * ~covered
        return int(np.add.reduceat(w[cat], start).argmax())

    def union(chosen):
        u = np.zeros(flat.size, bool)
        for j in chosen:
            u[sils[j]] = True
        return u

    # greedy, then exchange one cup at a time until stable
    pick = []
    for _ in range(n):
        pick.append(best_add(union(pick), 0.9))
    for _ in range(4):
        changed = False
        for i in range(n):
            j = best_add(union(pick[:i] + pick[i + 1:]), 1.0)
            if j != pick[i]:
                pick[i] = j
                changed = True
        if not changed:
            break
    xy = cand[pick].copy()

    # sub-grid refinement by coordinate descent on IoU
    def iou(xy):
        canvas = np.zeros((M.H, M.W), np.uint8)
        for p in xy:
            _sil(cam, p, canvas)
        inter = int((canvas & m).sum())
        return inter / max(1, int((canvas | m).sum()))

    best = iou(xy)
    for step in (0.004, 0.002, 0.001, 0.0005, 0.00025):
        for _ in range(8):
            moved = False
            for i in range(n):
                for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    trial = xy.copy()
                    trial[i] += np.array(d) * step
                    s = iou(trial)
                    if s > best:
                        best, xy, moved = s, trial, True
            if not moved:
                break
    # real cups cannot overlap: separate any pair whose mouths intersect (rims may touch)
    gap = 2 * M.CUP_RB + 0.0006
    for _ in range(20):
        for i in range(n):
            for k in range(i + 1, n):
                d = xy[k] - xy[i]
                L = np.linalg.norm(d)
                if 1e-6 < L < gap:
                    xy[i] -= d / L * (gap - L) / 2
                    xy[k] += d / L * (gap - L) / 2
    return xy, best


# ---------------------------------------------------------------- kinematics of the hand parts
def hand_parts(rob, P, tick=0.002, t_end=None):
    """Poses of the hand parts every `tick` seconds. Parts: finger-, finger+, rail, housing, camera."""
    t = rob['t']
    T_end = t[-1] if t_end is None else t_end
    ts = np.arange(0, max(T_end, tick) + tick, tick)
    q = np.stack([np.interp(ts + M.TAU, t, rob['joints'][:, j]) for j in range(6)], 1)
    g = np.interp(ts + M.TAU, t, rob['gripper']) + P['grip_off']
    T = M.fk_links(q)[-1]
    R, x = T[:, :3, :3], T[:, :3, 3]
    traj = np.zeros((len(ts), 5, 12))
    for j in range(5):
        off = np.zeros((len(ts), 3))
        if j < 2:
            sign = -1 if j == 0 else 1
            off[:, 1] = M.FINGER_YC + sign * np.maximum(g, 0) / 2
        traj[:, j, :3] = x + np.einsum('nij,nj->ni', R, off)
        traj[:, j, 3:] = R.reshape(len(ts), 9)
    return traj


def shapes(P):
    planes, npl, pts, npt, sph = [], [], [], [], []
    parts = [M.finger_shape(-1, P), M.finger_shape(1, P)]
    for lo, hi in (M.RAIL, M.HOUSING, M.CAMBOX):
        parts.append((M.box_planes(lo, hi), M.box_points(lo, hi, 0.014)))
    for pl, pt in parts:
        planes.append(pl); npl.append(len(pl)); pts.append(pt); npt.append(len(pt))
        c = (pt.min(0) + pt.max(0)) / 2
        sph.append(np.r_[c, np.linalg.norm(pt - c, axis=1).max() + 1e-3])
    return np.vstack(planes), np.array(npl), np.vstack(pts), np.array(npt), np.array(sph)


# ---------------------------------------------------------------- run
def simulate(rob, cup_xy, P=None):
    """One run of the engine from the first frame to the last. The cups start upright (mouth down) and at rest at
    cup_xy; after that only the engine's forces move them.
    Returns (len(t), 3, 7): per cup and frame the mouth-centre position and quaternion (wxyz)."""
    P = dict(PARAMS, **(P or {}))
    tout = rob['t']
    traj = hand_parts(rob, P, t_end=float(tout[-1]))
    planes, npl, pts, npt, sph = shapes(P)
    zc, Ixx, Izz = M.cup_shell_inertia(M.CUP_RB, M.CUP_RT, M.CUP_H)
    geo = [M.CUP_RB, M.CUP_RT, M.CUP_H, zc, Ixx * P['mass'], Izz * P['mass'], M.Z_TABLE]
    cpts = M.cup_points()
    init = np.array([[x, y, M.Z_TABLE, 1, 0, 0, 0] for x, y in cup_xy], float)
    out = np.zeros((len(tout), 3, 7))
    par = [P[k] for k in ENGINE_KEYS]
    a_par, p_par = _d(par); a_geo, p_geo = _d(geo); a_c, p_c = _d(cpts)
    a_npl, p_npl = _i(npl); a_pl, p_pl = _d(planes); a_npt, p_npt = _i(npt); a_pts, p_pts = _d(pts)
    a_s, p_s = _d(sph); a_t, p_t = _d(traj); a_in, p_in = _d(init); a_to, p_to = _d(tout)
    lib().simulate(p_par, p_geo, p_c, C.c_int(len(cpts)), C.c_int(len(npl)), p_npl, p_pl, p_npt, p_pts, p_s,
                   p_t, C.c_int(len(traj)), C.c_double(0.002), p_in, p_to, C.c_int(len(tout)),
                   out.ctypes.data_as(C.POINTER(C.c_double)))
    return out
