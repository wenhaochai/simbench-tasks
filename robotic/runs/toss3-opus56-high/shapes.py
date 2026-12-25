"""Visible geometry: convex prisms (link, vertices m, faces, colour BGR), traced from the videos in the plane of each link."""
import numpy as np
from scene import prism, BOX, BOX_FACES

RED, BLUE, BLACK, GREY, SCREW = (0, 0, 130), (78, 29, 3), (7, 10, 11), (34, 38, 40), (95, 110, 150)


def finger_parts(w=8., zc=0.):
    """Finger blades; the same outline is used for the contact boxes in physics.py."""
    a, b = zc - w, zc + w; L = []
    add = lambda ln, poly, z0, z1, c: L.append((ln, *prism(poly, z0, z1), c))
    add('jaw', [(9.5, -41), (9, -49), (9, -69), (8, -69), (8, -89), (7, -89), (7, -99), (5.7, -99), (6, -106.5), (7.6, -108.7), (10, -109.2),
                (12, -107), (15.5, -99), (17, -89), (18.5, -69), (20, -41)], a, b, BLUE)
    a, b = -zc - w, -zc + w
    add('mov', [(-9.5, -26), (-9.5, -83.5), (-7.5, -84.5), (-2.5, -76.5), (4.5, -63.5), (7.5, -37.5), (11.5, -26)], a, b, RED)
    add('mov', [(-9.5, -65), (-11, -65), (-11, -76), (-13, -76), (-13, -80), (-12, -84), (-9.5, -84.5)], a, b, BLUE)
    return L


def _yz(poly, x0, x1, swap):
    """Prism along x from an outline in (y, z) (swap False) or (z, y) (swap True)."""
    q = [(b, a) for a, b in poly] if swap else poly
    V, F = prism(q, x0, x1); return V[:, [2, 0, 1]], F


def _disc(cx, cy, r, n=10):
    a = 2 * np.pi * np.arange(n) / n; return [(cx + r * np.cos(t), cy + r * np.sin(t)) for t in a]


def robot_parts(w=8., zc=0.):
    L = finger_parts(w, zc)
    def add(ln, poly, a, b, c): L.append((ln, *prism(poly, a, b), c))
    def yz(ln, poly, a, b, c, swap=False): L.append((ln, *_yz(poly, a, b, swap), c))
    # gripper body (link jaw, x-y outlines, near side z = -20)
    add('jaw', [(-2, -8), (15, -8), (15, -38), (6, -40), (0, -34)], -20, 18, BLUE)
    add('jaw', [(-9, -9), (0, -9), (4, -38), (-9, -38)], -19, 17, BLACK)
    add('jaw', [(-9, -5), (-6, -4), (4, -4), (10, -8), (-9, -8)], -17, 17, (30, 14, 6))
    add('jaw', [(15, -8), (30, -8), (31.5, -10), (31.5, -41), (29, -49), (15, -49)], -20, 14, RED)
    add('jaw', [(17, -41), (13, -80), (12.5, -91), (13.3, -88), (31.3, -50), (32.5, -44), (32.5, -41)], -16, 3, RED)   # outer shell of the fixed finger
    add('jaw', [(6, -38), (15, -38), (15, -49), (8, -49)], -14, 8, BLUE)
    add('jaw', [(-39, -8.5), (-37, -7.5), (-5, -7.5), (-5, -12), (-36, -12), (-39, -11)], -22, 6, BLUE)
    add('jaw', [(-38, -13), (-10, -13), (-10, -32), (-33, -32), (-37, -26)], -14, 2, GREY)
    # moving finger (link mov, near side z = +20)
    add('mov', _disc(2, -3, 11, 14), 15.5, 21, RED)
    add('mov', [(-9, -4), (-9, -24), (13, -26), (13, -4)], 12, 21, RED)
    add('mov', [(-9, -18), (-9.5, -26), (11.5, -26), (13, -18)], -9, 21, RED)
    add('mov', _disc(0, 0, 11, 12), -20, -15, RED)
    for x, y in ((-4, 3), (7, 3), (-4, -9), (7, -9)): add('mov', _disc(x, y, 1.7, 6), 21, 21.6, SCREW)
    # wrist (link wrist, outline (z, y), near side x = -20)
    yz('wrist', [(-20, -24), (-14, -20), (10, -20), (16, -24), (16, -63), (-19, -63)], -20, 14, RED, True)
    yz('wrist', [(-15, -27), (-12, -23.5), (7, -23.5), (9.5, -27), (9.5, -56), (7, -59.5), (-11, -59.5), (-15, -55)], -20.6, -19, BLACK, True)
    yz('wrist', [(-12, -12), (9, -12), (12, -21), (-15, -21)], -15, 13, RED, True)
    yz('wrist', [(12, -20), (19, -24), (24, -36), (25, -47), (22, -56), (14, -61)], -15, 15, BLUE, True)
    yz('wrist', [(-7, -63), (13, -63), (18, -67), (-12, -67)], -14, 14, (30, 14, 6), True)
    yz('wrist', _disc(0, 0, 13, 12), -13, 13, GREY, True)
    # forearm (link lower, outline (y, z))
    yz('lower', [(-11, 5), (7, 5), (7, 90), (-11, 90)], -18, 16, (12, 8, 126))
    yz('lower', [(7, 5), (15, 5), (12, 90), (7, 90)], -18, 16, BLUE)
    yz('lower', [(-14, 90), (-13, 89), (17, 89), (19, 91), (19, 99), (-14.5, 99)], -20, 18, BLUE)
    yz('lower', [(-15.5, 99), (19, 99), (19, 120), (17, 132), (14.5, 143), (6, 148), (-8, 148), (-14, 138)], -20, 18, RED)
    yz('lower', [(-10, 146), (14, 146), (14.5, 150), (9, 157), (2, 159.5), (-6, 158), (-12, 152)], -14, 14, GREY)
    yz('lower', [(-6, 158), (9, 155), (8, 158.5), (2, 161.5), (-6, 159.5)], -13, 13, BLUE)
    yz('lower', [(-13, 118), (-6, 120), (-9, 129), (-13, 127)], -20.4, -19, (4, 4, 40))
    for y, z in ((-7, 141), (6, 141), (-8, 104), (13, 104)): yz('lower', _disc(y, z, 1.6, 6), -20.5, -19.5, (4, 3, 60))
    # upper arm, shoulder and base: seldom seen by the recorded camera, simplified
    yz('upper', [(-13, -13), (-13, 8), (98, 27), (112, 30), (113, 14), (108, 8), (20, -14)], -18, 16, RED)
    yz('upper', [(20, -14), (108, 8), (108, 4), (20, -19)], -18, 16, BLUE)
    yz('upper', _disc(112.57, 26, 8, 12), -20, 18, BLACK)
    yz('upper', _disc(0, 0, 15, 12), -21, 19, BLACK)
    yz('rot', [(20, -4), (20, 14), (88, 14), (88, -26), (32, -26)], -19, 19, BLUE)
    yz('rot', [(88, 14), (118, 46), (118, 16), (88, -26)], -19, 19, BLUE)
    yz('rot', [(62, -24), (112, -14), (112, 40), (84, 44), (62, 20)], -24, -19, RED)
    yz('base', [(-85, 0), (-85, 40), (-60, 52), (-15, 52), (-6, 34), (-6, 0)], -28, 28, RED)
    yz('base', [(-100, 0), (-100, 8), (-2, 8), (-2, 0)], -38, 38, BLUE)
    yz('base', [(-72, 52), (-72, 58), (-20, 58), (-20, 52)], -20, 20, BLACK)
    for off, col in ((-.5, (26, 16, 62)), (.9, (78, 70, 106))):   # servo cable (link wrist)
        P = [(14, -20), (21, -17.5), (29, -18), (37, -22), (43, -29), (46.5, -38), (46.5, -45), (42, -50), (33, -55), (25, -58.5), (18, -65), (12, -74), (9, -84)]
        for (a0, b0), (a1, b1) in zip(P[:-1], P[1:]):
            d = np.array([a1 - a0, b1 - b0], float); d /= np.linalg.norm(d); nrm = np.array([-d[1], d[0]])
            q = [np.array(p) + nrm * (off + s) + d * e for p, s, e in (((a0, b0), -.8, -.4), ((a1, b1), -.8, .4), ((a1, b1), .8, .4), ((a0, b0), .8, -.4))]
            yz('wrist', [tuple(v) for v in q], -22, -20, col, True)
    P = [(-9, -8), (-25, -3), (-42, 2), (-60, 6), (-78, 7), (-95, 4), (-115, -4)]                             # cable of the forearm, hanging down
    for (a0, b0), (a1, b1) in zip(P[:-1], P[1:]): yz('lower', [(a0, b0 - .9), (a1, b1 - .9), (a1, b1 + .9), (a0, b0 + .9)], -3, -1, (26, 16, 58))
    return L


def box_parts(size):
    return BOX * np.asarray(size) / 2, BOX_FACES
