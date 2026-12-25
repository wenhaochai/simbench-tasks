import ctypes
from pathlib import Path

import numpy as np

from geometry import A, B, UP, BASE, PEGS, FLOOR, WIDTH, LENGTH, CAP_LEN, CAP_RADIUS, STEM_RADIUS

LIB = ctypes.CDLL(str(Path(__file__).with_name('elastic.so')))
LIB.simulate.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p]*3 + [ctypes.c_int] + [ctypes.c_void_p]*5
LIB.simulate.restype = None


def jaw_motion(hand, rotation, opening):
    # The tip pads, backs of the fingers and palm are oriented box colliders.
    opening = (opening - 1.6)*1.0 + 1.6
    side = np.array([0., .987, -.160])
    back = np.array([0., .160, .987])
    forward = np.array([1., 0., 0.])
    side /= np.linalg.norm(side)
    back /= np.linalg.norm(back)
    pinch = np.array([-.008, .0095, -.0115])
    hinge = pinch - .066*forward - .017*side
    half = np.array([.014, .0048, .009])
    fixed = pinch + side*(half[1] + .00015)
    moving = pinch - side*(half[1] + .00015)
    angle = np.deg2rad((opening - 1.60)*1.50)
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    finger_axis = forward*c - side*s
    finger_side = forward*s + side*c

    def frame(pos, t, w, u):
        def rotate(v):
            return (rotation @ np.broadcast_to(v, hand.shape)[:, :, None]).squeeze(-1)
        return np.stack([hand + rotate(pos), rotate(t), rotate(w), rotate(u)], axis=1)

    def hinged(v):
        d = v - hinge
        return hinge + finger_axis*np.dot(d, forward) + finger_side*np.dot(d, side) + back*np.dot(d, back)

    frames = [frame(fixed, forward, side, back), frame(hinged(moving), finger_axis, finger_side, back)]
    sizes = [half, half]
    for articulated, base, sign in [(False, fixed, 1), (True, moving, -1)]:
        for offset in [.025, .046]:
            v = base - forward*offset + side*(sign*offset*.22)
            if articulated:
                frames.append(frame(hinged(v), finger_axis, finger_side, back))
            else:
                frames.append(frame(v, forward, side, back))
            sizes.append([.011, .007, .010])
    frames.append(frame(pinch - .079*forward, forward, side, back))
    sizes.append([.018, .024, .014])
    solids = np.stack(frames, axis=1)
    sizes = np.array(sizes)
    sizes[:2, 1] += 0.00155
    solids[:, :, 0] += np.einsum('nij,j->ni', rotation, [0.0016, 0.00013, 0.00034])[:, None, :]
    return solids, sizes


def run(times, start, jaws, sizes):
    n = len(start)
    board = np.stack([BASE, A, B, UP])
    posts = np.stack([np.stack([p, A, B, UP]) for p in PEGS])
    # The field order matches the Settings structure in elastic.cpp.
    settings = dict(
        floor=FLOOR, wallWidth=WIDTH, pegLength=LENGTH, capLength=CAP_LEN, radius=CAP_RADIUS, stem=STEM_RADIUS,
        skin=0.0014, muPost=0.4, muFinger=1.95, muFloor=0.8,
        bend=0.016, twist=0.045, air=1.9, axial=1.21,
        step=0.00265, iterations=6, hardAxis=1.0, restTwist=1.0,
        longRange=7, longBend=0.0853, edgeBend=4, roll=0.98,
        capMu=0.29, roundRadius=0.0015, flange=0.003, twistLong=0.15,
        twistFraction=0.54,
    )
    arrays = [np.ascontiguousarray(a, np.float64) for a in
              (times, start, jaws, sizes, board, posts, list(settings.values()))]
    t, start, contacts, sizes, board, posts, params = [a.ctypes.data for a in arrays]
    out = np.empty((len(times), n, 3, 3))
    LIB.simulate(len(times), n, t, start, contacts, jaws.shape[1], sizes, board, posts, params, out.ctypes.data)
    return out
