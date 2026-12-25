"""Kinematics and shape of the two dexterous hands (12 recorded finger angles each).

finger order in robot.npz: thumb[0..3] = (opposition, flexion, flexion, flexion), then
index, middle, ring, little as (proximal, distal)."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import params as P

# capsule radii [m]
R_PROX, R_DIST, R_TH_PROX, R_TH_DIST = 0.0100, 0.0118, 0.0140, 0.0122
FINGERS = ('index', 'middle', 'ring', 'little')
MIRROR = np.array([1.0, 1.0, -1.0])


def _unpack(v):
    v = np.asarray(v, float)
    k = dict(b0=v[0:3], Rf=Rot.from_rotvec(v[6:9]).as_matrix(), L1=v[9], L2=v[10], o1=v[11], o2=v[12],
             t0=v[13:16], ua=v[16:18], v=v[18:21], Rt=Rot.from_rotvec(v[21:24]).as_matrix(), l1=v[24], l2=v[25],
             o0=v[26], to1=v[27], to2=v[28])
    k['db'] = v[3] * k['Rf'][:, 2] + v[4] * k['Rf'][:, 0] + v[5] * k['Rf'][:, 1]
    k['u'] = np.array([np.cos(k['ua'][0]) * np.cos(k['ua'][1]), np.sin(k['ua'][0]) * np.cos(k['ua'][1]), np.sin(k['ua'][1])])
    return k


def joint_targets(side, q):
    """recorded finger angles (..., 12) -> hinge angles of the model in the order of `links`"""
    k = _unpack(P.HAND_R if side == 'right' else P.HAND_L)
    q = np.asarray(q, float)
    out = [q[..., 0] + k['o0'], q[..., 1] + k['to1'], q[..., 2] + q[..., 3] + k['to2']]
    for f in range(4):
        out += [q[..., 4 + 2 * f] + k['o1'], q[..., 5 + 2 * f] + k['o2']]
    return np.stack(out, -1)


def flexion_joints():
    """1 for the hinges that close the hand (order of `links`), 0 for the thumb opposition"""
    return np.array([0.0, 1.0, 1.0] + [1.0] * 8)


def register(side, pos, rot):
    """recorded wrist pose(s) -> wrist pose in the camera-calibrated robot frame (positions (..,3), Rotation)"""
    if side != 'right':
        return np.asarray(pos, float) + P.ARM_L_TVEC, Rot.from_rotvec(P.ARM_L_ROTVEC) * rot
    Rd = Rot.from_rotvec(P.ARM_R_ROTVEC)
    c = np.array(P.ARM_R_CENTRE)
    return (np.asarray(pos, float) - c) @ Rd.as_matrix().T + c + P.ARM_R_TVEC, Rd * rot


def wrist_poses(rec, side):
    return register(side, rec['hand_' + side], Rot.from_euler('xyz', rec['hand_rot_' + side]))


def links(side):
    """kinematic tree of one hand in the wrist frame.
    Each link: name, parent (index or -1 = wrist), pos (in parent), axis, capsules [(a, b, radius, colour)]."""
    k = _unpack(P.HAND_R if side == 'right' else P.HAND_L)
    fat = P.FINGER_SCALE_R if side == 'right' else 1.0
    M = MIRROR if side == 'left' else np.ones(3)
    s = -1.0 if side == 'left' else 1.0
    pos = lambda x: M * x
    axis = lambda a: s * M * a          # a rotation axis is a pseudovector
    out = []
    tz, tx = k['Rt'][:, 2], k['Rt'][:, 0]
    # thumb
    out.append(dict(name='th0', parent=-1, pos=pos(k['t0']), axis=axis(k['u']),
                    caps=[(pos(0 * k['v']), pos(k['v']), 0.016, 'dark')]))
    out.append(dict(name='th1', parent=0, pos=pos(k['v']), axis=axis(tz),
                    caps=[(pos(0.12 * k['l1'] * tx), pos(0.82 * k['l1'] * tx), fat * R_TH_PROX, 'white')]))
    out.append(dict(name='th2', parent=1, pos=pos(k['l1'] * tx), axis=axis(tz),
                    caps=[(pos(0 * tx), pos(k['l2'] * tx), fat * R_TH_DIST, 'white')]))
    fx, fz = k['Rf'][:, 0], k['Rf'][:, 2]
    for f, name in enumerate(FINGERS):
        base = k['b0'] + f * k['db']
        n = len(out)
        out.append(dict(name=name + '1', parent=-1, pos=pos(base), axis=axis(fz),
                        caps=[(pos(0.08 * k['L1'] * fx), pos(0.86 * k['L1'] * fx), fat * R_PROX, 'white')]))
        out.append(dict(name=name + '2', parent=n, pos=pos(k['L1'] * fx), axis=axis(fz),
                        caps=[(pos(0 * fx), pos(k['L2'] * fx), fat * R_DIST, 'white')]))
    return out


def palm(side):
    """rigid parts of the hand: capsules [(a, b, radius, colour)] in the wrist frame"""
    k = _unpack(P.HAND_R if side == 'right' else P.HAND_L)
    M = MIRROR if side == 'left' else np.ones(3)
    fx, fy, fz = k['Rf'][:, 0], k['Rf'][:, 1], k['Rf'][:, 2]
    caps = []
    knuck = [k['b0'] + f * k['db'] for f in range(4)]
    back = -0.004 * fy               # palm shell sits slightly behind the flexion axes
    for b in knuck:
        caps.append((b - 0.078 * fx + back, b - 0.016 * fx + back, 0.0135, 'white'))
    caps.append((knuck[0] - 0.080 * fx + back, knuck[3] - 0.080 * fx + back, 0.015, 'white'))
    caps.append((knuck[0] - 0.045 * fx + back, knuck[3] - 0.045 * fx + back, 0.015, 'white'))
    caps.append((knuck[0] - 0.012 * fx, knuck[3] - 0.012 * fx, 0.010, 'dark'))
    # thumb root
    root = 0.5 * (knuck[0] + knuck[1]) - 0.070 * fx
    caps.append((root, k['t0'], 0.019, 'dark'))
    # wrist stub
    mid = 0.5 * (knuck[1] + knuck[2]) - 0.085 * fx
    caps.append((mid, 0.25 * mid, 0.026, 'white'))
    return [(M * a, M * b, r, c) for a, b, r, c in caps]


def fk(side, q):
    """link frames (origin, rotation) in the wrist frame for one set of recorded finger angles"""
    ls, th = links(side), joint_targets(side, q)
    frames = []
    for i, l in enumerate(ls):
        o, R = (np.zeros(3), np.eye(3)) if l['parent'] < 0 else frames[l['parent']]
        o = o + R @ l['pos']
        R = R @ Rot.from_rotvec(l['axis'] * th[i]).as_matrix()
        frames.append((o, R))
    return frames
