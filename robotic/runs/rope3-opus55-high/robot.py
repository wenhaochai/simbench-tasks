"""Approximate SO-100 geometry (boxes / capsules) posed from the recorded joints."""
import numpy as np
from scene import chain_points, hand_pose, link_frames, JAW_PIVOT, JAW_AXIS, JAW_V, JAW_K, rotmat

WHITE = (215, 222, 225)
GREEN = (40, 175, 140)   # BGR yellow-green of the finger strips
BLACK = (40, 40, 40)

# fingers in the gripper frame (x towards the tips).  Each finger: a thin distal box and a thicker
# proximal box sharing one flat gripping face.
FIX_TIP_X = 0.007            # fingertip beyond the hand point
INNER_OFF = 0.0072           # gripping face, measured inwards from the fitted strip line
FINGER_HALF_W = 0.009        # half width
T_DIST, T_PROX = 0.007, 0.013
DIST_LEN, FINGER_LEN = 0.025, 0.085
FIXED_Z = 0.0078             # strip line of the fixed finger
_ul = np.linalg.norm(JAW_V)
MOV_U = JAW_V / _ul                       # finger direction at g = 0 (in the gripper frame)
MOV_W = np.cross(JAW_AXIS, MOV_U); MOV_W /= np.linalg.norm(MOV_W)   # points to the fixed finger
MOV_TIP_S = _ul + 0.014                   # pivot -> fingertip distance


def _finger_boxes(tip_s, u, w_in, inner_w, origin):
    """boxes (centre, R, half) for a finger along u whose gripping face is at w = inner_w (w_in points inwards)"""
    y = np.cross(w_in, u); y /= np.linalg.norm(y)
    R = np.stack([u, y, w_in], 1)
    out = []
    for s0, s1, t in [(tip_s - DIST_LEN, tip_s, T_DIST), (tip_s - FINGER_LEN, tip_s - DIST_LEN, T_PROX)]:
        c = origin + u * (s0 + s1) / 2 + w_in * (inner_w - t / 2)
        out.append((c, R, np.array([(s1 - s0) / 2, FINGER_HALF_W, t / 2])))
    return out


TIP_EXTRA = [0.0]   # set by the simulator (fitted finger length correction)


def fixed_finger_boxes():
    return _finger_boxes(FIX_TIP_X + TIP_EXTRA[0], np.array([1.0, 0, 0]), np.array([0, 0, -1.0]), -(FIXED_Z - INNER_OFF), np.zeros(3))


def moving_finger_boxes():
    """in the jaw frame (origin at the pivot, rotation 0 = gripper value 0)"""
    return _finger_boxes(MOV_TIP_S + TIP_EXTRA[0], MOV_U, MOV_W, INNER_OFF, np.zeros(3))


HOUSING = [  # (centre, half) in the gripper frame
    (np.array([-0.105, 0.0, 0.002]), np.array([0.045, 0.021, 0.026])),
]


def jaw_rot(g):
    return rotmat(JAW_AXIS, JAW_K * g)


def robot_parts(J, g):
    """list of primitives in world coordinates for one pose"""
    J = np.atleast_2d(J)
    parts = []
    P = chain_points(J)[0]
    (Ru, Rf), er, el = link_frames(J)
    Ru, Rf = Ru[0], Rf[0]
    # base
    parts.append(('box', np.array([0, -0.02, 0.03]), np.eye(3), np.array([0.04, 0.05, 0.03]), WHITE))
    parts.append(('capsule', P[1] + [0, 0, 0.05], P[2], 0.03, WHITE))
    # upper arm, forearm
    parts.append(('box', (P[2] + P[3]) / 2, Ru, np.array([0.058 + 0.015, 0.018, 0.017]), WHITE))
    parts.append(('box', (P[3] + P[4]) / 2, Rf, np.array([0.0675 + 0.01, 0.017, 0.016]), WHITE))
    parts.append(('capsule', P[2] - 0.022 * el[0], P[2] + 0.022 * el[0], 0.022, BLACK))
    parts.append(('capsule', P[3] - 0.02 * el[0], P[3] + 0.02 * el[0], 0.02, BLACK))
    # gripper
    H, R = hand_pose(J)
    H, R = H[0], R[0]
    for c, h in HOUSING:
        parts.append(('box', H + R @ c, R, h, WHITE))
    for c, Rl, h in fixed_finger_boxes():
        parts.append(('box', H + R @ c, R @ Rl, h, WHITE, {(1, 1): GREEN, (1, -1): GREEN}))
    Rj = jaw_rot(g)
    for c, Rl, h in moving_finger_boxes():
        parts.append(('box', H + R @ (JAW_PIVOT + Rj @ c), R @ Rj @ Rl, h, WHITE, {(1, 1): GREEN, (1, -1): GREEN}))
    return parts


def draw_parts(ras, parts, ident=2):
    for p in parts:
        if p[0] == 'box':
            ras.box(p[1], p[2], p[3], ident, p[4], p[5] if len(p) > 5 else None)
        else:
            ras.capsule(p[1], p[2], p[3], ident, p[4])
