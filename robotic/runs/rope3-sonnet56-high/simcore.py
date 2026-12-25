"""Builds the rope, the finger solids and the pose samples, and runs engine.so."""
import ctypes, json, os, subprocess
import numpy as np
import robot, geom, rope_init

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS = json.load(open(os.path.join(HERE, 'params.json')))


def _load():
    so = os.path.join(HERE, 'engine.so')
    try:
        lib = ctypes.CDLL(so)
    except OSError:
        so = os.path.join('/tmp', 'rope_engine_%d.so' % os.getuid())
        subprocess.check_call(['g++', '-O3', '-ffast-math', '-shared', '-fPIC', '-o', so, os.path.join(HERE, 'engine.cpp')])
        lib = ctypes.CDLL(so)
    lib.rope_sim.restype = ctypes.c_int
    return lib


LIB = _load()


def ptr(a, t=ctypes.c_double): return a.ctypes.data_as(ctypes.POINTER(t))


# ---------------------------------------------------------------- the rope: fixed structure, measured once
def rope_structure(P):
    """particles along the rope: arc positions, radii (contact), masses, bending compliance"""
    L = P['length']; n = int(round(L / P['ds'])) + 1
    s = np.linspace(0, L, n)
    knots = np.array([P['knot_end'], P['knot_in'], L - P['knot_in'], L - P['knot_end']])
    kn = np.clip(1.5 - np.abs(s[:, None] - knots[None]).min(1) / P['knot_half'], 0, 1)     # 1 inside a knot
    tip = np.clip(1 - np.minimum(s, L - s) / 0.008, 0, 1)
    rad = P['r_rope'] + (P['r_knot'] - P['r_rope']) * kn
    rad = np.maximum(rad, P['r_rope'] + (P['r_tip'] - P['r_rope']) * tip)
    seg = L / (n - 1)
    mass = np.full(n, P['mass_per_m'] * seg) + kn * P['knot_mass'] * seg / (2 * P['knot_half'])
    mass[[0, -1]] *= 0.6
    bend = P['bend'] * np.where(kn > 0.5, P['knot_stiff'], 1.0)   # compliance of each joint
    return dict(n=n, s=s, seg=seg, radius=rad, mass=mass, bend=bend, kn=kn, knots=knots)


def knot_alignment(sl, w, l, bead, S, P):
    """arc position on the observed line at which the canonical rope starts: match the knots to the width"""
    if len(sl) != len(w): sl = np.linspace(0, l, len(w))
    s = np.arange(0, l, 0.0025)
    wo = np.clip(np.interp(s, sl, w), 0, 0.008)
    best, start = -1e9, (l - P['length']) / 2
    for st in np.arange(-0.03, max(l - P['length'], 0) + 0.031, 0.0025):
        if bead is not None and not (P['bead_min'] - 0.007 <= bead - st <= P['bead_max'] + 0.007): continue
        q = s - st
        tmpl = np.interp(q, S['s'], S['kn'])
        inside = (q >= 0) & (q <= P['length'])
        if inside.sum() < 10: continue
        a = wo[inside] - wo[inside].mean(); b = tmpl[inside] - tmpl[inside].mean()
        c = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
        c -= P['shift_prior'] * abs(st - (l - P['length']) / 2)
        c += 0.4 * inside.mean()
        if c > best: best, start = c, st
    return float(start)


def initial_state(obs, P):
    """lay the canonical rope onto the observed centre line. -> particle positions, bead arc position, S"""
    S = rope_structure(P)
    L = P['length']
    line = obs['line'][:, :2]
    sl = rope_init.arclen(line); l = sl[-1]
    bead = obs['bead_s']
    # end A of the canonical rope = end of the observed path nearer to the bead
    flipped = bead is not None and bead > l / 2
    if flipped:
        line = line[::-1]; bead = l - bead
    w = obs['width'] if not flipped else obs['width'][::-1]
    start = knot_alignment(sl, w, l, bead, S, P)
    if bead is None:
        bead = start + P['bead_min']
    xy = rope_init.resample(line, start + S['s'])
    # the line was lifted to one height; put every particle on its own viewing ray at its resting height
    uv = robot.project(np.c_[xy, np.full(len(xy), obs['height'])])
    xy = np.stack([robot.pixels_to_plane(q, z)[:2] for q, z in zip(uv, S['radius'])])
    # remove pixel noise, keeping the bends
    for _ in range(int(P['smooth'])):
        xy[1:-1] += 0.3 * (0.5 * (xy[2:] + xy[:-2]) - xy[1:-1])
    # the trace of a segmentation wiggles: rescale steps to the rest length
    new = xy.copy()
    for it in range(60):
        for k in (0, 1):
            i = np.arange(k, S['n'] - 1, 2)
            e = new[i + 1] - new[i]; l_ = np.maximum(np.linalg.norm(e, axis=1), 1e-9)[:, None]
            c = 0.5 * e * (1 - S['seg'] / l_)
            new[i] += c; new[i + 1] -= c
    ub = float(np.clip((bead - start) if bead is not None else P['bead_min'], P['bead_min'], L - P['bead_min']))
    if obs['bead_s'] is not None:
        ub = float(np.clip(ub, P['bead_min'], P['bead_max']))
    z = np.maximum(S['radius'], P['bead_radius'] - np.abs(S['s'] - ub) * P['bead_slope'])
    X = np.c_[new, z]
    return X, ub, S


# ---------------------------------------------------------------- the fingers
def finger_arrays(P):
    info, sph, planes, tris = [], [], [], []
    for body, outline in geom.fingers():
        o = [(x, y, h * P['finger_thick']) for x, y, h in outline]
        V, T, Pl = geom.prism(o)
        if P['finger_grow'] != 0:
            Pl = Pl.copy(); Pl[:, 3] += P['finger_grow']
            c = V.mean(0); V = V + P['finger_grow'] * (V - c) / np.maximum(np.linalg.norm(V - c, axis=1), 1e-9)[:, None]
        c = V.mean(0)
        b = body - 5
        info.append((b, sum(len(p) for p in planes), len(Pl), sum(len(t) for t in tris), len(T)))
        sph.append((*c, np.linalg.norm(V - c, axis=1).max()))
        planes.append(Pl); tris.append(V[T].reshape(-1, 9))
    return (np.array(info, np.int32), np.array(sph, float), np.ascontiguousarray(np.vstack(planes)),
            np.ascontiguousarray(np.vstack(tris)))


# ---------------------------------------------------------------- robot motion
def frame_times(t):
    return t + robot.C['lag'] * np.median(np.diff(t))


def pose_samples(t, joints, gripper, per_frame, P):
    """finger poses at per_frame samples per video frame, from the start of frame 0 to the last frame"""
    ft = frame_times(t)
    k = np.arange((len(t) - 1) * per_frame + 1) / per_frame
    times = np.interp(k, np.arange(len(t)), ft)
    J, G = robot.resample(t, joints, gripper, times)
    G = np.maximum(G + P['grip_offset'], 0)
    R, p = robot.poses(J, G)
    R, p = R[:, 5:7], p[:, 5:7]
    if P['dx'] or P['dy'] or P['dz']:
        p = p + np.array([P['dx'], P['dy'], P['dz']])
    return np.ascontiguousarray(np.concatenate([R.reshape(len(k), 2, 9), p], 2)), np.arange(len(t)) * per_frame


def simulate(obs, t, joints, gripper, P=PARAMS):
    per_frame = 10
    X, ub, S = initial_state(obs, P)
    n = S['n']
    poses, out = pose_samples(t, joints, gripper, per_frame, P)
    dt_frame = float(np.median(np.diff(t)))
    nsub = int(P['substeps'])
    dt = dt_frame / per_frame / nsub
    # the order of enum P_* in engine.cpp
    par = np.array([dt, nsub, P['iters'], 9.81, P['mu_table'], P['mu_jaw'], P['air'], P['internal'],
                    P['self'], P['static'], ub, P['bead_min'], P['bead_max'], P['bead_mass'], P['bead_radius'],
                    P['bead_mu'], P['bead_drag'], P['jaw_soft'], P['table_soft'], P['settle'] * per_frame * nsub,
                    P['twist'], P['plast'], P['creep'], P['spin'], P['taut']], float)
    info, sph, planes, tris = finger_arrays(P)
    ox = np.zeros((len(t), n, 3)); ob = np.zeros(len(t))
    rest = np.full(n - 1, S['seg'])
    outc = np.ascontiguousarray(out, np.int32)
    X = np.ascontiguousarray(X); rad = np.ascontiguousarray(S['radius']); mass = np.ascontiguousarray(S['mass'])
    bend = np.ascontiguousarray(S['bend'])
    LIB.rope_sim(n, ptr(X), ptr(rad), ptr(mass), ptr(rest), ptr(bend), ptr(par), len(poses), ptr(poses), len(info),
                 ptr(info, ctypes.c_int32), ptr(sph), ptr(planes), ptr(tris), len(t), ptr(outc, ctypes.c_int32),
                 ptr(ox), ptr(ob))
    return ox, ob, S
