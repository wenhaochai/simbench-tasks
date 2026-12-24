"""Articulated model for the two seven-axis arms and parallel grippers."""
import numpy as np
from geometry import fingers, rx, ry, rz
from mesh import Build, X, Y, Z, I, combine, orient

# BGR diffuse, highlight strength, gloss exponent
RUBBER = (14, 13, 10, 5, 14)
BLACK = (18, 17, 13, 10, 26)
LINK = (22, 21, 18, 19, 43)
PIN = (50, 48, 46, 48, 75)
STEEL = (126, 120, 112, 57, 62)
SILVER = (170, 164, 156, 29, 55)
EDGE = (102, 100, 99, 53, 70)
SCREW = (73, 72, 70, 47, 48)
CAP = (48, 83, 117, 37, 110)
BRONZE = (12, 15, 34, 56, 70)
JOINT = (12, 14, 30, 42, 58)


def housing(s, detail):
    b = Build()
    # Flat-sided black gearbox flaring out to the two knuckle bearings.
    outline = [(-22, 5), (-22, 62), (-25, 70), (-32, 76), (-38, 79),
               (-41, 86), (-37, 93), (-27, 99), (-14, 103), (0, 105)]
    b.chamfer(outline + [(-x, z) for x, z in reversed(outline[:-1])], -10., 18.,
              BLACK, axes=np.array([X, Z, Y]).T)
    for sign in (-1, 1):
        for x in (25, 35):
            q = [sign*x, 4, 86]
            b.rod(q-16*Y, q+16*Y, 6.3, LINK, 12, 1.4)
            if detail:
                b.rod(q+16*Y, q+17*Y, 3.2, PIN, 10, .6)
    # Wrist motor, collar and adapter disk.
    b.lathe([0., 0., 0.], Z, [(0, -71), (26, -71), (28, -69), (28, -57),
            (29.6, -56), (29.6, -3), (30, -2), (30, 3), (28, 5), (0, 5)],
            STEEL, 28)
    b.rod([0, 0, 5], [0, 0, 11], 27., LINK, 20, 1.5)
    if detail:
        for z, radius, color in ((-58, 28.2, EDGE), (-54, 29.8, STEEL),
                                 (-10, 29.8, EDGE), (-1, 30., SILVER)):
            b.rod([0, 0, z], [0, 0, z+.9], radius, color, 28)
        for theta in np.arange(0, 2*np.pi, np.pi/4):
            a = [np.cos(theta), np.sin(theta), 0.]
            v = np.array(a)
            for z in (-48, -20):
                b.rod(29.2*v+z*Z, 30.2*v+z*Z, 1.7, SCREW, 7)
        # Light ring, side cable gland and the short black cable loop.
        led = (210, 253, 31, 0, -1.) if s == 1 else (255, 193, 78, 0, -1.)
        q = np.array([-29.2, -4.5, -27.])
        a = np.array([-.99, -.14, 0.])
        b.rod(q-2*a, q+1.5*a, 8.6, EDGE, 20, .8)
        b.rod(q+a, q+2*a, 7.5, led, 20)
        b.rod(q+2*a, q+2.3*a, 5.4, (70, 80, 66), 20)
        jack = 1 if s == 1 else -1
        b.rod([-18, -14*jack, -42], [-38, -19*jack, -42], 5., STEEL, 12, 1.)
        b.rod([-33, -17*jack, -42], [-33, -17*jack, -19], 3.2, EDGE, 12, .7)
        b.rod([-33, -17*jack, -20], [-33, -17*jack, 6], 3.2, LINK, 10)
        b.pipe(np.array([[-33, -17, 6], [-33, -17, 11], [-32, -16, 18], [-30, -15, 24],
                         [-26, -13, 27], [-20, -9, 28]]) * [1, jack, 1], 1.45, BLACK)
    # Raised metal arm carrying the off-axis camera. The mounting screws
    # and top screw were useful rigid markers for the calibration.
    b.box([1, 31, -50], [26, 20, 25], STEEL, 3)
    b.rod([-15, 39, -48], [17, 39, -48], 9, STEEL, 20, 1.)
    b.box([1, 49, -36], [30, 17, 35], SILVER, 1.2, rx(-.71))
    b.box([.5, 78, -18], [29, 55, 21], SILVER, 1.5, rx(.30))
    b.box([.2, 103, -8], [36, 14, 22], SILVER, 3.)
    b.box([0, 127., 4.], [42, 45, 22.], SILVER, 4., steps=2 if detail else 1)
    b.box([0, 124, -8], [17, 46, 7], SILVER, 2.)
    if detail:
        b.box([0, 127., 15.], [38, 41, 4.], EDGE, 1.9)
        b.box([0, 127., 17.2], [34, 37, 2.], LINK, .85)
        for u in (-1, 1):
            b.rod([0, 127.+u*10., 18.], [0, 127.+u*10., 20.], 7, SCREW, 16)
            b.rod([0, 127.+u*10., 20.], [0, 127.+u*10., 20.7], 5., (41, 29, 22, 64, 38), 16)
            b.rod([1+u*15, 39, -48], [1+u*17, 39, -48], 5, SCREW, 12)
            b.rod([1+u*17, 39, -48], [1+u*18, 39, -48], 2., LINK, 8)
        for x, y, z in [(0, 139, -12), (0, 117, -12), (-13, 103, -19),
                        (13, 103, -19), (-9, 55, -37), (10, 55, -37)]:
            q = np.array([x, y, z])
            b.rod(q+2*Z, q-Z, 2.9, EDGE, 10, .6)
            b.rod(q-Z, q-1.1*Z, 1.45, SCREW, 6)
    return b.done()


def fingertip(detail):
    b = Build()
    b.box([0, 3, 0], [10., 20., 19.], RUBBER, 2.3)
    b.box([0, 2, -11], [9., 15., 13.], BLACK, 1.8)
    b.rod([0, -13, -17], [0, 14., -17], 5.5, LINK, 12, 1.)
    if detail:
        b.rod([0, 14., -17], [0, 14.6, -17], 2.5, PIN, 10)
        for j in range(-6, 8, 3):
            b.box([0, 3.+j, 9.6], [7.8, 1.1, 1.3], BLACK, .4)
    return b.done()


def finger_link():
    b = Build()
    b.box([0., 0., .5], [7., 7., 1.], LINK, .48)
    return b.done()


def bearing(detail):
    b = Build()
    b.rod([0, 0, -12], [0, 0, 44], 26, JOINT, 24, 2.)
    b.rod([0, -38, 0], [0, 38, 0], 31.5, BRONZE, 32, 3.)
    b.rod([0, 36.5, 0], [0, 40.6, 0], 30.5, CAP, 36, 1.6)
    if detail:
        for t in (0., 2.0944, 4.1888):
            a = np.array([np.sin(t)*25., 40.6, np.cos(t)*25.])
            b.rod(a-.8*Y, a+.1*Y, 1.55, (25, 53, 76), 8)
        b.rod([0, -38.2, 0], [0, -37, 0], 27., JOINT, 28)
    return b.done()


def lower_link(detail):
    b = Build()
    b.rod([0, 0, -20], [0, 0, -90], 21., JOINT, 18, 2.)
    b.rod([32, -32, -15], [32, -32, 19], 16., BRONZE, 18, 3.)
    b.box([34, -7, -28], [25, 38, 84], BRONZE, 8.)
    b.lathe([0, 0, 0], Z, [(0, -320), (33, -320), (41, -310), (42, -288),
            (39, -216), (39, -153), (41, -140), (41, -99), (38, -83),
            (33, -76), (28, -73), (0, -73)], BRONZE, 24)
    if detail:
        b.rod([0., 0., -245.], [0., 0., -242.], 40.5, CAP, 24)
        b.rod([0., 0., -239.], [0., 0., -235.], 40., JOINT, 24)
    b.rod([-45, 0, -320], [45, 0, -320], 40., JOINT, 24, 5.)
    b.rod([44, 0, -320], [46, 0, -320], 34., CAP, 24)
    return b.done()


def upper_link():
    b = Build()
    b.rod([0, 0, -7], [0, 0, -290], 45., BRONZE, 20, 6.)
    b.rod([0, 0, -61], [0, 0, -63], 45.3, CAP, 20)
    b.rod([-53, 0, -290], [53, 0, -290], 51., JOINT, 20, 8.)
    b.rod([52, 0, -290], [55, 0, -290], 39., CAP, 20, 1.)
    return b.done()


class RobotModel:
    def __init__(self, arms, detail=True):
        self.arms = arms
        self.tools = [housing(a.s, detail) for a in arms]
        self.motor = bearing(detail)
        self.lower = lower_link(detail)
        self.upper = upper_link()
        self.tip = fingertip(detail)
        self.link = finger_link()
        self.cache = {}

    def gripper(self, index, gap):
        key = (index, round(gap, 3))
        if key in self.cache:
            return self.cache[key]
        parts = [self.tools[index]]
        half, reach = fingers(gap)
        for sgn in (-1, 1):
            parts.append(self.tip.at(I, [sgn*half, 0., reach]))
            for x, y, loc in ((35, -7., 4.), (35, 8., 4.), (24, 6., -3.)):
                a = np.array([x*sgn, y, 86.])
                v = np.array([(half+loc)*sgn, y, reach-17.]) - a
                parts.append(self.link.at(orient(v, Y), a, [1., 1., np.linalg.norm(v)]))
        mesh = combine(parts)
        if gap == 0 or gap == 1:
            self.cache[key] = mesh
        return mesh

    def instance(self, i, index, full=True):
        a = self.arms[index]
        wrist, lower = a.forearm(i)
        motor = a.r[i] @ ry(-a.s*a.j[i, 6])
        parts = [self.gripper(index, a.g[i]).at(a.r[i], a.p[i]),
                 self.motor.at(motor, wrist), self.lower.at(lower, wrist)]
        if full:
            upper = lower @ rz(-a.s*a.j[i, 4]) @ rx(-a.j[i, 3])
            parts.append(self.upper.at(upper, wrist-320.*lower[:, 2]))
        return combine(parts)

    def frame(self, i, full=True):
        return combine([self.instance(i, k, full) for k in range(2)])
