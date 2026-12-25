"""Turns body poses into world-frame primitives for the ray caster."""
import numpy as np
from model import fk, robot_geoms, hull_planes


def _xf(T, p):
    return T[:3, :3] @ np.asarray(p, float) + T[:3, 3]


def robot_prims(q, qf, G, with_cls=False):
    """q: 6 joint angles, qf: (finger1, finger2) slide positions (half openings)."""
    Ts = fk(q)
    T6 = Ts[5]
    frames = {0: np.eye(4)}
    for i in range(6): frames[i + 1] = Ts[i]
    for b, s, v in ((7, 1, qf[0]), (8, -1, qf[1])):
        T = T6.copy(); T[:3, 3] = _xf(T6, (0, s * v, 0)); frames[b] = T
    out = []; cls = []
    for b, kind, prm, c in robot_geoms(G):
        T = frames[b]
        if kind == 'cap':
            out.append(('cap', _xf(T, prm[0]), _xf(T, prm[1]), prm[2]))
        elif kind == 'poly':
            A, bb = hull_planes(prm)
            Aw = A @ T[:3, :3].T
            out.append(('poly', Aw, bb + Aw @ T[:3, 3], prm @ T[:3, :3].T + T[:3, 3]))
        else:
            out.append(('box', _xf(T, prm[0]), T[:3, :3], np.asarray(prm[1], float)))
        cls.append(c)
    return (out, cls) if with_cls else out


def cup_prims(poses, C):
    """poses: list of (pos(3), R(3x3)) of the cup body frame (origin at rim centre, z along axis to top)."""
    return [('fru', np.asarray(p, float), np.asarray(R)[:, 2], C['r0'], C['r1'], C['h']) for p, R in poses]
