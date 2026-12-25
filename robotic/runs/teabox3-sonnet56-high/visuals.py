"""Shapes that are only drawn (and hide the door in the masks): gripper, arm, box, handles."""
import numpy as np
from render import Prim, box_mesh

ORANGE = (28, 48, 134)
HOLE = (10, 16, 44)
BLACK = (28, 24, 22)

# cross sections (a: forward, n: sideways, m: jaw opening, half size in m, half size in n)
GRIP0 = {
    'fixed': [[0.020, 0.008, -0.025, 0.018, 0.018], [0.055, 0.010, -0.028, 0.012, 0.014],
              [0.090, 0.009, -0.020, 0.008, 0.010], [0.123, 0.006, -0.012, 0.004, 0.006]],
    'moving': [[0.040, 0.012, 0.028, 0.012, 0.015], [0.062, 0.010, 0.022, 0.010, 0.013],
               [0.092, 0.006, 0.008, 0.008, 0.010], [0.120, 0.003, -0.004, 0.004, 0.006]],
    'hand': [[-0.008, 0.008, -0.008, 0.026, 0.022], [0.028, 0.008, -0.012, 0.028, 0.022],
             [0.055, 0.010, -0.024, 0.012, 0.018]],
}
FACES = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]


def section_mesh(s0, s1):
    V = []
    for s in (s0, s1):
        a, n, m, hm, hn = s
        hm, hn = max(abs(hm), 0.001), max(abs(hn), 0.001)
        V += [(a, n - hn, m - hm), (a, n - hn, m + hm), (a, n + hn, m - hm), (a, n + hn, m + hm)]
    return np.array(V), FACES


def gripper_prims(G, O, H, ang, pivot, pid=1):
    """O, H: hand frame in the world; ang: rotation of the moving jaw about the hand's n axis"""
    out = []
    c, s = np.cos(ang), np.sin(ang)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    Tm, Rm = O + H @ (pivot - Ry @ pivot), H @ Ry
    for name, T, R in (('fixed', O, H), ('hand', O, H), ('back', O, H), ('side', O, H), ('plateM', O, H), ('plateF', O, H), ('moving', Tm, Rm)):
        S = G.get(name, [])
        for i in range(len(S) - 1):
            out.append(Prim(section_mesh(S[i], S[i + 1]), T, R, ORANGE, pid))
    # the row of small holes printed along both fingers
    for name, T, R in (('fixed', O, H), ('moving', Tm, Rm)):
        S = np.array(G.get(name, []), float)
        if len(S) < 2:
            continue
        S = S[np.argsort(S[:, 0])]
        for a in np.linspace(S[0, 0] + 0.012, S[-1, 0] - 0.010, 5):
            n, m, hn = (np.interp(a, S[:, 0], S[:, c]) for c in (1, 2, 4))
            for side in (-1, 1):
                y = n + side * (abs(hn) + 0.0003)
                out.append(Prim(box_mesh((a - 0.0014, y - 0.0004, m - 0.0014), (a + 0.0014, y + 0.0004, m + 0.0014)), T, R, HOLE, pid))
    # black: the gripper servo between the jaws and the wrist-roll servo behind the hand
    out.append(Prim(box_mesh((0.027, -0.030, -0.020), (0.050, 0.008, 0.024)), O, H, BLACK, 9))
    out.append(Prim(box_mesh((-0.034, -0.012, -0.018), (-0.004, 0.024, 0.016)), O, H, BLACK, 9))
    return out
