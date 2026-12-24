"""Visual shapes of the arm: outlines traced in each link's own plane (mm), extruded across it."""
import numpy as np

RED, BLUE, BLACK, METAL, WIRE = (.47, .010, .012), (.055, .105, .29), (.045, .045, .045), (.55, .5, .4), (.22, .05, .06)
YZ, XY = (1, 2, 0), (0, 1, 2)          # polygon axes (first, second) and extrusion axis


def circ(c, r, n=20, a0=0.0): t = a0 + np.arange(n) * 2 * np.pi / n; return [(c[0] + r * np.cos(x), c[1] + r * np.sin(x)) for x in t]


def box(a, b, c, d): return [(a, c), (b, c), (b, d), (a, d)]


# (link, colour, plane, outline, low, high, scale of the outline-depth at the low-y end or None)
PARTS = [
    # base and upper arm: outside the camera image, simple forms for other viewpoints
    ('base', BLUE, XY, box(-55, 55, -30, 65), 0, 12), ('base', RED, XY, box(-32, 32, -75, 0), 0, 62), ('base', BLACK, XY, box(-20, 20, 5, 45), 12, 50),
    ('shoulder', BLUE, XY, box(-28, 28, 20, 112), -14, 34), ('shoulder', RED, YZ, circ((102.5, 30.6), 18), -34, 34),
    ('upper', RED, XY, box(-14, 14, -12, 116), 4, 30), ('upper', BLUE, XY, box(-24, 24, -10, 70), -8, 6), ('upper', BLACK, XY, box(-18, 18, 34, 72), 6, 24),
    # forearm
    ('lower', BLUE, YZ, circ((0, 0), 12), -26, 26), ('lower', RED, YZ, box(-12, 12, 0, 20), -17, 17),
    ('lower', RED, YZ, box(-12, 7, 14, 92), -15, 15), ('lower', BLUE, YZ, box(7, 12, 14, 92), -15, 15),
    ('lower', WIRE, YZ, box(-14.5, -12, 28, 92), -4, 2),
    ('lower', BLUE, YZ, [(-13, 91), (15, 90.5), (19.5, 94), (19.5, 101), (-14.5, 101), (-14.5, 95)], -25, 25),
    ('lower', RED, YZ, [(-14.5, 101), (19.5, 101), (20, 130), (17, 131), (14, 122), (-9, 122), (-11, 131), (-15, 128), (-16, 115)], -25, 25),
    ('lower', BLACK, YZ, [(-10, 118), (14, 118), (17.5, 145), (13, 155), (5, 160), (-3, 160), (-9, 152), (-11, 130)], -21, 21),
    # wrist
    ('wrist', RED, YZ, circ((0, 0), 15.8, 28), -29, -25), ('wrist', RED, YZ, [(-26, -13), (-19, -11), (-15, -8), (-4, -9), (-4, 13), (-14, 13), (-20, 11.5), (-26, 14)], -28.5, -25),
    ('wrist', RED, YZ, [(-63, -8), (-60, -17.5), (-23, -17), (-19, -11), (-18, 12), (-26, 14), (-27, 19), (-62, 19)], -28.5, -23),
    ('wrist', BLACK, YZ, [(-57, -13), (-55, -15), (-26, -14.5), (-23, -8), (-23, 6), (-26, 10), (-55, 10), (-57.5, 6)], -29.5, -28),
    ('wrist', BLUE, YZ, [(-63, -0.8), (-24, -0.8), (-17, -2.4), (0, -20.0), (10, -12.0), (6, 2.4), (-8, 11.6), (-17, 12.8), (-33, 8.4), (-45, 11.2), (-54, 11.6), (-60, 9.6)], 20, 27),
    ('wrist', BLUE, YZ, [(-62, -12), (-26, -12), (-20, -8), (-19, 10), (-26, 17), (-36, 16), (-45, 18), (-54, 18), (-61, 16)], -23, 6),
    ('wrist', BLACK, YZ, box(-74, -60, -12, 12), -12, 12),
    # gripper body and fixed jaw
    ('fixed', BLUE, XY, [(-12, -4), (15, -4), (17, -5), (27, -5), (27, -37), (24.5, -42), (12.5, -42), (12.5, -38), (3, -36), (3, -13), (-12, -13)], -8, 11),
    ('fixed', BLUE, XY, [(-12, -4), (-31, -7.5), (-33, -9.5), (-32.5, -12), (-30, -13), (-10, -13)], -17, 17),
    ('fixed', RED, XY, [(27, -5), (35.4, -4.5), (36.8, -6), (38.2, -35), (37.2, -42), (31.9, -62), (23.4, -91), (23, -60), (24.5, -42), (27, -37)], -5, 11),
    ('fixed', BLUE, XY, [(12.6, -40), (24.5, -42), (23.2, -62), (23.6, -88), (13, -86), (12.4, -85.5), (13.2, -67.5), (12.4, -66.5), (13, -48)], -5, 5),
    ('fixed', BLUE, XY, [(12.4, -85.5), (23.8, -88), (21.5, -98), (18.5, -103.5), (15, -105.3), (12.4, -103.5), (11.4, -99), (11.2, -95), (12.8, -94.5)], -4, 4),
    ('fixed', BLACK, XY, box(-33, -5, -38, -13), -14.5, 14.5), ('fixed', BLACK, XY, box(-14, -5, -38, -14), -17, 17), ('fixed', BLUE, XY, box(-5, 13, -38, -12), -8, 11),
    # moving jaw: horn plate towards the camera (+z), back plate, finger
    ('moving', RED, XY, [(-19, -14), (-20.5, -7), (-17, 5), (-10, 14.5), (-3, 16.5), (4, 14.5), (8, 9), (8, 2), (4, -4), (0, -14), (2, -25), (-8, -30), (-19, -26)], 17.5, 22),
    ('moving', RED, XY, [(-19, -14), (-17, 5), (-10, 14.5), (-3, 16.5), (4, 14.5), (12, 2), (15, -4), (9, -18), (2, -26), (-19, -26)], -22, -17.5),
    ('moving', RED, XY, [(-19.3, -17), (0, -17), (3, -25), (-1, -30), (-14, -56.5), (-22, -65), (-32, -63), (-30.5, -54.5), (-28, -54)], -5, 5),
    ('moving', RED, XY, [(-27, -54), (-15, -57), (-27, -70.5), (-34, -73.4), (-35.4, -72.5), (-33.5, -63), (-29.5, -56)], -4, 4),
    ('moving', BLUE, XY, [(-28.5, -54.5), (-31, -54.5), (-33.5, -62.5), (-36.2, -62.5), (-37.7, -70.5), (-35.4, -73.4), (-33.8, -73), (-31.5, -63.5)], -3.8, 3.8),
]
for _c in [(-4, 7), (4, 2.5), (.5, -4), (-6.5, 0.5)]: PARTS.append(('moving', METAL, XY, circ((_c[0] - .7, _c[1]), 1.5, 8), 21.5, 22.6))
for _c in [(4.8, -4.8), (-4.8, 4.8), (-4.8, -4.8), (4.8, 4.8)]: PARTS.append(('wrist', (.2, .01, .01), YZ, circ(_c, 1.4, 8), -29.3, -28.5))
for _c in [(-5, 105.5), (16, 105.5)]: PARTS.append(('lower', (.2, .01, .01), YZ, circ(_c, 1.4, 8), -25.4, -24.9))
CABLE = [(-16.6, 17.3), (-15.6, 23.4), (-15.7, 28.7), (-16.9, 33.2), (-18.9, 37), (-21.6, 40), (-24.9, 42.2), (-28.5, 43.7), (-32.4, 44.4), (-36.3, 44.3), (-40.2, 43.4), (-43.8, 41.7), (-47, 39.3), (-49.7, 36.1), (-52, 32.3), (-54, 28.1), (-55.9, 23.7), (-57.8, 19.3), (-59.8, 15.1), (-62.1, 11.2), (-64.7, 7.9), (-67.9, 5.3), (-71.7, 3.6), (-76, 2.8), (-81, 2.9), (-86.7, 4.2)]   # in the wrist plane


def triangulate(p):
    """Ear clipping of a simple polygon -> index triples, counter-clockwise."""
    p = np.asarray(p, float); n = len(p); idx = list(range(n)); cr = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    if sum(p[i][0] * p[(i + 1) % n][1] - p[(i + 1) % n][0] * p[i][1] for i in range(n)) < 0: idx.reverse()
    out = []; guard = 0
    while len(idx) > 3 and guard < 2000:
        guard += 1
        for k in range(len(idx)):
            i, j, l = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if cr(p[i], p[j], p[l]) <= 1e-9: continue
            if any(cr(p[i], p[j], p[q]) >= 0 and cr(p[j], p[l], p[q]) >= 0 and cr(p[l], p[i], p[q]) >= 0 for q in idx if q not in (i, j, l)): continue
            out.append((i, j, l)); idx.pop(k); break
        else: break
    out.append(tuple(idx[:3])); return out


def extrude(poly, plane, lo, hi):
    """Closed prism: vertices in link coordinates (m) and outward triangles."""
    n = len(poly); P = np.asarray(poly, float); tri = triangulate(P); area = sum(P[i][0] * P[(i + 1) % n][1] - P[(i + 1) % n][0] * P[i][1] for i in range(n))
    V = np.zeros((2 * n, 3)); V[:n, plane[0]] = V[n:, plane[0]] = P[:, 0]; V[:n, plane[1]] = V[n:, plane[1]] = P[:, 1]; V[:n, plane[2]] = lo; V[n:, plane[2]] = hi
    F = [(c, b, a) for a, b, c in tri] + [(a + n, b + n, c + n) for a, b, c in tri]
    o = range(n) if area > 0 else range(n - 1, -1, -1); o = list(o)
    for k in range(n): i, j = o[k], o[(k + 1) % n]; F += [(i, j, j + n), (i, j + n, i + n)]
    F = np.array(F)
    return V / 1000, F                # both planes (y,z,x) and (x,y,z) are right-handed, so the winding is outward


def meshes(): return [(p[0], p[1]) + extrude(p[3], p[2], p[4], p[5]) for p in PARTS]
