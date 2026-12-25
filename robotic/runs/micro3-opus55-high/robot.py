"""Robot geometry: parts in the canonical hand frame (p = finger opening axis, a = approach, q = plate side)."""
import numpy as np

def _T(R=None, c=(0, 0, 0)):
    T = np.eye(4)
    if R is not None: T[:3, :3] = R
    T[:3, 3] = c
    return T

RZ2A = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # local z -> a
RZ2P = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)  # local z -> p
RZ2Q = np.eye(3)

BLACK = (0.08, 0.08, 0.09); SILVER = (0.72, 0.73, 0.75); WHITE = (0.85, 0.85, 0.86); BROWN = (0.33, 0.16, 0.10); GOLD = (0.70, 0.55, 0.25)

GEO = dict(
    # fitted to the robot silhouettes in the dev videos (door occlusion during closing)
    wr_r=0.036, wr_a0=-0.085, wr_a1=0.0, palm_a1=0.06, palm_hp=0.0207, palm_hq=0.0127, fing_a1=0.1472, fing_hp=0.009, fing_hq=0.016, pl_a=-0.0257, pl_ha=0.022, pl_q0=0.0389, pl_q1=0.1459, pl_hp=0.0106, el_a=-0.202, el_r=0.079, el_hl=0.05, el_q=-0.0157)

def hand_parts(grip, G=GEO):
    g = float(np.clip(grip, 0, 1))
    parts = []
    parts.append(('cyl', _T(RZ2A, (0.0, (G['wr_a0'] + G['wr_a1']) / 2, 0.0)), (G['wr_r'], (G['wr_a1'] - G['wr_a0']) / 2), SILVER, 'wrist'))
    parts.append(('box', _T(None, (0.0, G['palm_a1'] / 2, 0.0)), (G['palm_hp'], G['palm_a1'] / 2, G['palm_hq']), BLACK, 'palm'))
    gap = 0.008 + 0.07 * g
    fl = (G['fing_a1'] - G['palm_a1']) / 2
    for sgn in (-1, 1):
        parts.append(('box', _T(None, (sgn * (gap / 2 + G['fing_hp']), G['palm_a1'] + fl, 0.0)), (G['fing_hp'], fl, G['fing_hq']), BLACK, 'finger'))
    parts.append(('box', _T(None, (0.0, G['pl_a'], (G['pl_q0'] + G['pl_q1']) / 2)), (G['pl_hp'], G['pl_ha'], (G['pl_q1'] - G['pl_q0']) / 2), WHITE, 'plate'))
    parts.append(('cyl', _T(RZ2P, (0.0, G['el_a'], G.get('el_q', 0.0))), (G['el_r'], G['el_hl']), BROWN, 'elbow'))
    return parts
