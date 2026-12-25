#!/usr/bin/env python
"""Rubber band + SO-101 simulator.  python sim.py IN OUT [--render]"""
import os
import sys
import time
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):   # one CPU thread
    os.environ.setdefault(_v, '1')
import numpy as np
import cv2
cv2.setNumThreads(1)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scene as S                                     # noqa: E402
from camera import Cam                                # noqa: E402
from kin import fk_batch                              # noqa: E402
from engine import Band, World, Box, Cylinder, Capsule, HalfSpace, PadBox   # noqa: E402
from bandinit import centerline, backproject, rails   # noqa: E402
import render as R                                    # noqa: E402

if os.environ.get('SIM_OVR'):          # tuning hook: JSON dict of scene overrides
    import json
    for _k, _v in json.loads(os.environ['SIM_OVR']).items():
        if _k in S.BAND:
            S.BAND[_k] = _v
        else:
            setattr(S, _k, _v)

W_IMG, H_IMG = 640, 480


# ----------------------------------------------------------------------------- robot
def interp_joints(t, joints, grip, ts):
    """joint angles (with fitted offsets) and gripper reading at times ts"""
    from scipy.interpolate import PchipInterpolator
    tt = ts + S.JOINT_DT
    q = PchipInterpolator(t, joints, axis=0, extrapolate=True)(tt) + S.JOINT_OFFSETS
    g = PchipInterpolator(t, grip, extrapolate=True)(tt)
    return q, g


def frame_kinematics(rob):
    """link frames FR (F,6,4,4) and moving-jaw frames FJ (F,4,4) at the video frames"""
    t = rob['t']
    q, g = interp_joints(t, rob['joints'], rob['gripper'], t)
    FR = fk_batch(q)
    return FR, jaw_frames(FR[:, 5], g)


def rot_axis(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def jaw_frames(F5, g):
    """moving-jaw frames (n,4,4): fr5 * rotation about +y through JAW_PIVOT by the jaw angle"""
    ang = np.radians(S.JAW_K * (np.asarray(g, float) - S.JAW_G0))
    n = len(ang)
    M = np.zeros((n, 4, 4))
    for i in range(n):
        Rj = rot_axis([0, 1, 0], ang[i])
        L = np.eye(4)
        L[:3, :3] = Rj
        P = jaw_pivot()
        L[:3, 3] = P - Rj @ P
        M[i] = F5[i] @ L
    return M


def part_frame(kind, geom):
    """local offset matrix of a part (box centre / capsule base with z along the segment)"""
    M = np.eye(4)
    if kind == 'box':
        M[:3, 3] = geom[0]
        return M
    p0, p1 = np.array(geom[0], float), np.array(geom[1], float)
    z = p1 - p0
    z /= np.linalg.norm(z)
    a = np.cross(z, [0, 0, 1.0]) if abs(z[2]) < 0.9 else np.cross(z, [1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(z, a)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = a, b, z, p0
    return M


def robot_parts():
    tip = np.asarray(S.TIP, float)
    bot = tip[2] - S.JAW_EXT                   # jaw boxes from just below the tip up to z = JAW_TOP
    hz = (getattr(S, "JAW_TOP", -0.0445) - bot) / 2
    zc = bot + hz
    jaws = [(5, 'box', ((tip[0] + S.FJ_T, tip[1], zc), (S.FJ_T, S.FJ_W, hz)), True, True),
            ('jaw', 'box', ((tip[0] - S.MJ_T, tip[1], zc), (S.MJ_T, S.MJ_W, hz)), True, True)]
    return list(S.ARM_PARTS) + jaws


def jaw_pivot():
    return np.array([S.TIP[0] - 0.005, S.TIP[1], S.JAW_PIVOT_Z])


def link_pose(FR, FJ, link):
    return FJ if link == 'jaw' else FR[link]


def robot_meshes(FR, FJ, which='render'):
    """world triangle meshes [(V, F)] of the robot parts at one instant"""
    out = []
    for link, kind, geom, col, ren in robot_parts():
        if (which == 'render' and not ren) or (which == 'collide' and not col):
            continue
        M = link_pose(FR, FJ, link)
        if kind == 'box':
            out.append(R.box_mesh(M, geom[0], geom[1]))
        else:
            p0 = M[:3, :3] @ np.array(geom[0], float) + M[:3, 3]
            p1 = M[:3, :3] @ np.array(geom[1], float) + M[:3, 3]
            out.append(R.capsule_mesh(p0, p1, geom[2]))
    return out


# ----------------------------------------------------------------------------- scene
def peg_parts():
    """(p0, axis, L, r) for every static cylinder (bodies and caps)"""
    parts = []
    ax = np.array([-1.0, 0, 0])
    for (y, z, r, xc, t, rc) in S.PEGS:
        parts.append((np.array([S.BOARD_X + 0.01, y, z]), ax, S.BOARD_X + 0.01 - xc, r))
        parts.append((np.array([xc, y, z]), ax, t, rc))
    return parts


def cyl_pose(p0, axis):
    z = np.asarray(axis, float)
    a = np.cross(z, [0, 0, 1.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(z, [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(z, a)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = a, b, z, p0
    return M


def make_colliders():
    cols = []
    table = HalfSpace([0, 0, 1], S.TABLE_Z)
    table.mu = S.BAND.get('mu_table', 0.6)
    cols.append(table)
    board = HalfSpace([-1, 0, 0], -S.BOARD_X)
    board.mu = 0.4
    cols.append(board)
    for p0, ax, L, r in peg_parts():
        c = Cylinder(L, r)
        M = cyl_pose(p0, ax)
        c.set_pose(M, M)
        c.mu = S.BAND.get('mu_peg', 0.35)
        cols.append(c)
    nstatic = len(cols)
    for link, kind, geom, col, ren in robot_parts():
        if not col:
            continue
        if kind == 'box' and link in (5, 'jaw') and getattr(S, 'JAW_PAD', False):
            c = PadBox(np.array(geom[1]), -1.0 if link == 5 else 1.0, rounding=min(0.002, min(geom[1]) * 0.5))
            c.face_extent = S.BAND.get('face_extent', 0.0)
            c.legacy = bool(S.BAND.get('pad_legacy', False))
            c.outer_too = bool(S.BAND.get('pad_outer', False))
        elif kind == 'box':
            c = Box(np.array(geom[1]), rounding=min(0.002, min(geom[1]) * 0.5))
        else:
            c = Capsule(float(np.linalg.norm(np.subtract(geom[1], geom[0]))), geom[2])
        c.offset = part_frame(kind, geom)
        c.kinematic = True
        c.link = link
        c.mu = S.BAND.get('mu_robot', 0.5)
        if link in (5, 'jaw') and kind == 'box':
            c.mu = S.BAND.get('mu_jaw', 1.2)
            c.compliance = S.BAND.get('jaw_compliance', 2e-4)
            c.mu_out = S.BAND.get('mu_jaw_out', c.mu)
        cols.append(c)
    return cols, nstatic


# ----------------------------------------------------------------------------- band
def build_band(cam, mask):
    B = S.BAND
    n = B['n']
    P = centerline(mask, n)
    C3 = backproject(cam, P, np.array([0, 0, 1.0]), S.TABLE_Z + B['thickness'] / 2)
    up = np.array([0, 0, 1.0])
    A, Bb = rails(C3, up, B['width'])
    L = np.linalg.norm(np.roll(C3, -1, 0) - C3, axis=1).mean()
    # per-segment spring constants from whole-band properties
    k_st = B['EA'] / 2 / L                   # each rail carries half the section
    band = Band(A, Bb, B['mass'], B['thickness'] / 2,
                k_stretch=k_st, k_width=k_st * 20, k_shear=k_st * 2, k_bend=k_st * B['bend_ratio'],
                rest_scale=B['rest_scale'], damping=B['damping'],
                k_lap=B.get('EI', 0.0) / L ** 3 / 2, width_comp=B.get('width_comp', 1.0),
                lap_strides=tuple(B.get('lap_strides', (1,))), natural=B.get('natural', False))
    return band, P


# ----------------------------------------------------------------------------- simulate
TRACE = [int(v) for v in os.environ['SIM_TRACE'].split(',')] if os.environ.get('SIM_TRACE') else None
TRACE_OUT = []

def simulate(rob, cam, mask, log=False):
    t = rob['t']
    nf = len(t)
    dt = 1.0 / S.BAND['substeps_per_s']
    nsub = int(round((t[1] - t[0]) / dt)) if nf > 1 else 1
    dt = (t[1] - t[0]) / nsub if nf > 1 else dt
    band, P2 = build_band(cam, mask)
    cols, nstatic = make_colliders()
    world = World(band, cols, S.GRAVITY, dt)
    world.iters = int(S.BAND.get("iters", 1))
    world.seg_contacts = bool(S.BAND.get("seg_contacts", False))
    world.vmax = S.BAND.get("vmax", None)
    world.avg_normal = bool(S.BAND.get("avg_normal", False))
    world.pinch_gain = float(S.BAND.get("pinch_gain", 1.0))
    world.fric_weighted = bool(S.BAND.get("fric_weighted", False))
    ts = t[0] + np.arange((nf - 1) * nsub + 1) * dt
    q, g = interp_joints(t, rob['joints'], rob['gripper'], ts)
    FR = fk_batch(q)
    FJ = jaw_frames(FR[:, 5], g)
    states = [band.x.copy()]
    kin = cols[nstatic:]

    def pose(c, i):
        M = FJ[i] if c.link == 'jaw' else FR[i, c.link]
        return M @ c.offset
    # settle on the table first (robot frozen)
    for _ in range(100):
        world.step([None] * nstatic + [(pose(c, 0), pose(c, 0)) for c in kin])
    states[0] = band.x.copy()
    t0 = time.time()
    for f in range(1, nf):
        for s in range(nsub):
            i = (f - 1) * nsub + s + 1
            poses = [None] * nstatic + [(pose(c, i - 1), pose(c, i)) for c in kin]
            world.step(poses)
            if TRACE and TRACE[0] <= f <= TRACE[1] and s % TRACE[2] == 0:
                TRACE_OUT.append((f, s, band.x.copy(), [c.M.copy() for c in kin] if hasattr(kin[0], 'M') else None))
        if not np.all(np.isfinite(band.x)):
            raise RuntimeError('simulation blew up at frame %d' % f)
        states.append(band.x.copy())
        if log and f % 20 == 0:
            st = band.tension()
            print('frame %d  t=%.1fs  wall %.1fs  stretch max %.2f mean %.2f' % (f, t[f], time.time() - t0, st.max(), st.mean()),
                  flush=True)
    # robot frames at video frames
    idx = np.arange(nf) * nsub
    return np.array(states), FR[idx], FJ[idx], band


# ----------------------------------------------------------------------------- masks
_PEG_CACHE = {}


def static_depth(cam):
    key = id(cam)
    if key not in _PEG_CACHE:
        z = np.full((H_IMG, W_IMG), np.inf)
        for p0, ax, L, r in peg_parts():
            V, F = R.cyl_mesh(p0, ax, L, r, 32)
            uv, d = cam.project(V)
            R.raster_tris(uv, d, F, z)
        _PEG_CACHE[key] = z
    return _PEG_CACHE[key]


def ribbon_tris(N):
    i = np.arange(N)
    j = (i + 1) % N
    return np.concatenate([np.c_[i, j, N + j], np.c_[i, N + j, N + i]])


def robot_depth(cam, FR, FJ):
    z = np.full((H_IMG, W_IMG), np.inf)
    for V, F in robot_meshes(FR, FJ):
        uv, d = cam.project(V)
        R.raster_tris(uv, d, F, z)
    return z


def band_mask(cam, x, N, occ, widen=0.0):
    A, B = x[:N], x[N:]
    if widen:
        mid = 0.5 * (A + B)
        A = mid + (A - mid) * (1 + widen)
        B = mid + (B - mid) * (1 + widen)
    V = np.concatenate([A, B])
    uv, d = cam.project(V)
    zb = np.full((H_IMG, W_IMG), np.inf)
    R.raster_tris(uv, d, ribbon_tris(N), zb)
    # also draw the rails as thin lines so an edge-on ribbon stays visible
    lines = np.zeros((H_IMG, W_IMG), np.uint8)
    for P in (uv[:N], uv[N:]):
        cv2.polylines(lines, [np.round(P * 4).astype(np.int32)], True, 1, 1, cv2.LINE_8, 2)
    m = np.isfinite(zb) & (zb < occ - 0.002)
    lz = (lines > 0) & ~np.isfinite(zb)
    if lz.any():
        # approximate depth of line pixels by nearest vertex depth: use mean band depth
        m |= lz & (d.mean() < occ)
    return m


def all_masks(cam, states, FRs, FJs, N):
    pegz = static_depth(cam)
    out = np.zeros((len(states), H_IMG, W_IMG), bool)
    for f in range(len(states)):
        occ = np.minimum(pegz, robot_depth(cam, FRs[f], FJs[f]))
        out[f] = band_mask(cam, states[f], N, occ, S.BAND.get('render_widen', 0.0))
    return out


# ----------------------------------------------------------------------------- main
def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    do_render = '--render' in sys.argv
    IN, OUT = args[0], args[1]
    os.makedirs(OUT, exist_ok=True)
    rob = dict(np.load(os.path.join(IN, 'robot.npz')))
    mask = cv2.imread(os.path.join(IN, 'mask_band.png'), 0)
    cam = Cam(S.CAMERA)
    t0 = time.time()
    states, FRs, FJs, band = simulate(rob, cam, mask, log='--log' in sys.argv)
    t1 = time.time()
    masks = all_masks(cam, states, FRs, FJs, band.N)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), band=masks)
    if '--log' in sys.argv:
        print('sim %.1fs  masks %.1fs' % (t1 - t0, time.time() - t1))
    if '--dump' in sys.argv:
        np.savez_compressed(os.path.join(OUT, 'states.npz'), x=states)
        if TRACE_OUT:
            np.savez_compressed(os.path.join(OUT, 'trace.npz'), f=[a[0] for a in TRACE_OUT], s=[a[1] for a in TRACE_OUT],
                                x=np.array([a[2] for a in TRACE_OUT]))
    if do_render:
        import video
        first = cv2.imread(os.path.join(IN, 'first.png'))
        video.render_all(OUT, cam, first, mask, states, FRs, FJs, band.N)


if __name__ == '__main__':
    main()
