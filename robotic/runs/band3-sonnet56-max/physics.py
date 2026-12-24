"""The band as a closed XPBD ribbon; contacts with the recorded robot, the pegs, the board and the table."""
import ctypes, os, subprocess, tempfile
import numpy as np
import scene

HERE = os.path.dirname(os.path.abspath(__file__))


def _load():
    so = os.path.join(HERE, 'simcore.so')
    try:
        return ctypes.CDLL(so)
    except OSError:
        out = os.path.join(tempfile.mkdtemp(), 'simcore.so')
        subprocess.check_call(['gcc', '-O3', '-ffast-math', '-shared', '-fPIC', os.path.join(HERE, 'simcore.c'), '-o', out, '-lm'])
        return ctypes.CDLL(out)


LIB = _load()
_d = lambda a: np.ascontiguousarray(a, np.float64)
_i = lambda a: np.ascontiguousarray(a, np.int32)
_p = lambda a: a.ctypes.data_as(ctypes.c_void_p)


def constraints(X, L, P):
    """distance constraints of the ribbon: (i, j, rest length, compliance)"""
    N, R = X.shape[:2]
    idx = np.arange(N * R).reshape(N, R)
    out = []
    seg = L * P['rest_scale'] / N
    off = np.linspace(-0.5, 0.5, R) * P['rowspan']
    nxt = lambda k: np.roll(idx, -k, 0)
    P0 = X.reshape(-1, 3)
    d0 = lambda a, b: np.linalg.norm(P0[a] - P0[b], axis=1)

    mem = P['rest_memory']

    def add(a, b, rest, c, keep=mem):
        rest = np.broadcast_to(np.asarray(rest, float), a.shape).ravel() if np.ndim(rest) == 0 else np.asarray(rest, float).ravel()
        a, b = a.ravel(), b.ravel()
        rest = (1 - keep) * rest + keep * d0(a, b)      # stress-free as first seen
        out.append((a, b, rest, np.full(a.shape, c)))

    # stretch along the loop (EA shared between the rows)
    c_st = seg / (P['EA'] / R)
    add(idx, nxt(1), seg, c_st)
    for r in range(R - 1):
        s = off[r + 1] - off[r]
        add(idx[:, r], idx[:, r + 1], s, P['c_width'])
        diag = np.hypot(seg, s)
        add(idx[:, r], nxt(1)[:, r + 1], diag, P['c_shear'])
        add(idx[:, r + 1], nxt(1)[:, r], diag, P['c_shear'])
    if R > 2:
        add(idx[:, 0], idx[:, R - 1], P['rowspan'], P['c_width'] * 4)
    # bending along the loop: rest shape between "round ring" and "as first seen"
    for k, c in ((2, P['c_bend']), (6, P['c_bend2'])):
        ring = seg * np.sin(np.pi * k / N) / np.sin(np.pi / N)
        add(idx, nxt(k), ring, c, P['shape_memory'])
    ci = _i(np.concatenate([o[0] for o in out])); cj = _i(np.concatenate([o[1] for o in out]))
    return ci, cj, _d(np.concatenate([o[2] for o in out])), _d(np.concatenate([o[3] for o in out]))


def bending(X, L, P):
    """(a, b, c) node triples along every row, rest height of b over the centroid, compliance"""
    N, R = X.shape[:2]
    idx = np.arange(N * R).reshape(N, R)
    P0 = X.reshape(-1, 3)
    seg = L * P['rest_scale'] / N
    tri, rest, comp = [], [], []
    for k, c in ((int(P['bend_span']), P['c_tri']), (int(P['bend_span']) * 3, P['c_tri2'])):
        a, b, d = np.roll(idx, k, 0).ravel(), idx.ravel(), np.roll(idx, -k, 0).ravel()
        seen = np.linalg.norm(P0[b] - (P0[a] + P0[b] + P0[d]) / 3, axis=1)
        ring = 2.0 / 3.0 * L / (2 * np.pi) * (1 - np.cos(2 * np.pi * k / N))
        tri.append(np.stack([a, b, d], 1))
        rest.append((1 - P['shape_memory']) * ring + P['shape_memory'] * seen)
        comp.append(np.full(len(b), c))
    return _i(np.concatenate(tri)), _d(np.concatenate(rest)), _d(np.concatenate(comp))


def torsion(X, L, P):
    """quads (i,first row) (i+k,first row) (i,last row) (i+k,last row), their rest height, base area, compliance"""
    N, R = X.shape[:2]
    idx = np.arange(N * R).reshape(N, R)
    P0 = X.reshape(-1, 3)
    seg = L * P['rest_scale'] / N
    quads, rest, area, comp = [], [], [], []
    for k, c in ((int(P['twist_span']), P['c_twist']), (int(P['twist_span']) * 3, P['c_twist2'])):
        q = np.stack([idx[:, 0], np.roll(idx[:, 0], -k), idx[:, R - 1], np.roll(idx[:, R - 1], -k)], 1)
        A = np.full(N, seg * k * P['rowspan'])
        a, b, d = P0[q[:, 1]] - P0[q[:, 0]], P0[q[:, 2]] - P0[q[:, 0]], P0[q[:, 3]] - P0[q[:, 0]]
        h = np.sum(np.cross(a, b) * d, 1) / A
        quads.append(q); area.append(A); rest.append(P['twist_memory'] * h); comp.append(np.full(N, c))
    return _i(np.concatenate(quads)), _d(np.concatenate(rest)), _d(np.concatenate(area)), _d(np.concatenate(comp))


def motion(joints, gripper, P, rate=10):
    """link transforms at `rate` samples per video frame (times in frames, camera clock)"""
    n = len(joints)
    tau = np.arange((n - 1) * rate + 1) / rate
    j, g = scene.sample_motion(joints, gripper, tau + P['frame_lag'])
    return scene.link_mats(j, g)[:, :, :3, :]


def run(ribbon, L, joints, gripper, P):
    """simulate the whole recording; returns band positions (frames, N, R, 3)"""
    N, R = ribbon.shape[:2]
    X = _d(ribbon.reshape(-1, 3)).copy(); V = np.zeros_like(X)
    n = len(joints)
    rate = 10
    T = _d(motion(joints, gripper, P, rate).reshape(-1, scene.NLINK, 12))
    sub = max(1, int(round(0.1 / rate / P['dt'])))
    dt = 0.1 / rate / sub
    ci, cj, rest, comp = constraints(ribbon, L, P)
    tri, trest, tcomp = bending(ribbon, L, P)
    quad, qrest, qarea, qcomp = torsion(ribbon, L, P)
    planes, bsph, links, finger = scene.colliders(P)
    planes, bsph, links, finger = _d(planes), _d(bsph), _i(links), _i(finger)
    base, board = scene.pegs(P)
    peg = _d(base); axis = _d(scene.AXIS)
    S = scene.S
    par = _d([P['radius'], P['mu_table'], P['mu_peg'], P['mu_robot'], P['damping'], P['mass'] / (N * R), P['gravity'],
              board, P['zt'], S['peg_len'], S['peg_rs'] + P['peg_grow'], S['peg_rc'] + P['cap_grow'], P['peg_tc'],
              P['mu_self'], P['self_radius'], P['iters'], P['internal_damping'], P['radius_finger'], P['mu_finger'],
              P['pinch_force'], P['mu_pinch']])
    out = np.zeros((n, N * R, 3))
    if n == 1:
        out[0] = X
        return out.reshape(n, N, R, 3)
    f = LIB.simulate
    f(ctypes.c_int(N * R), _p(X), _p(V), ctypes.c_int(R),
      ctypes.c_int(len(ci)), _p(ci), _p(cj), _p(rest), _p(comp),
      ctypes.c_int(len(tri)), _p(tri), _p(trest), _p(tcomp),
      ctypes.c_int(len(quad)), _p(quad), _p(qrest), _p(qarea), _p(qcomp),
      ctypes.c_int(len(links)), _p(planes), _p(bsph), _p(links), _p(finger),
      ctypes.c_int(len(T)), _p(T), ctypes.c_int(scene.NLINK), ctypes.c_int(sub), ctypes.c_double(dt),
      ctypes.c_int(len(peg)), _p(peg), _p(axis),
      _p(par), ctypes.c_int(sub * rate), _p(out))
    return out.reshape(n, N, R, 3)
