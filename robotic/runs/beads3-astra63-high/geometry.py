"""Procedural robot, paintbrush and work surface meshes, in millimeters."""
import numpy as np
from scene import rotation, camera, mounts, rotvec

shell = (19, 22, 32, 105)
coal = (9, 11, 17, 70)
rim = (33, 38, 48, 78)
silver = (174, 181, 192, 85)
bolt = (81, 87, 98, 94)
label = (248, 184, 53, 17)
cream = (291, 276, 247, 46)

def unit(x):
    return x/np.maximum(1e-10, np.linalg.norm(x, axis=-1, keepdims=True))

class Mesh:
    def __init__(self):
        self.v = []
        self.f = []
        self.n = 0

    def add(self, p, n, c, tri):
        p = np.array(p).reshape(-1, 3)
        self.v.append(np.column_stack((p, np.broadcast_to(n, p.shape), np.broadcast_to(c, (len(p), 4)))))
        self.f.append(np.asarray(tri).reshape(-1, 3) + self.n)
        self.n += len(p)

    def quad(self, a, b, c, d, color):
        normal = unit(np.cross(np.subtract(b, a), np.subtract(d, a)))
        self.add([a, b, c, d], normal, color, [0, 1, 2, 2, 3, 0])

    def box(self, center, size, color):
        v = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])*np.array(size)*.5 + center
        for q in [[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [3, 0, 4, 7]]:
            self.quad(*v[q], color)

    def lathe(self, center, axis, profile, color, n=24):
        axis = unit(np.array(axis, dtype=float))
        side = unit(np.cross(axis, [1, 0, 0] if abs(axis[0]) < .7 else [0, 1, 0]))
        front = np.cross(axis, side)
        t = np.arange(n)*2*np.pi/n
        rays = np.cos(t[:, None])*side + np.sin(t[:, None])*front
        tri = np.array([[i, (i + 1)%n, i + n, (i + 1)%n, (i + 1)%n + n, i + n] for i in range(n)])
        for (a, r), (b, s) in zip(profile, profile[1:]):
            v = np.vstack((center + a*axis + r*rays, center + b*axis + s*rays))
            normal = unit(rays*(b - a) + axis*(r - s))
            self.add(v, np.tile(normal, (2, 1)), color, tri)

    def rod(self, start, end, r, color, n=18, chamfer=0):
        axis = np.subtract(end, start)
        h = np.linalg.norm(axis)
        b = min(r*.8, h*.43, chamfer)
        profile = [(0, 0), (0, r - b), (b, r), (h - b, r), (h, r - b), (h, 0)] if b else [(0, 0), (0, r), (h, r), (h, 0)]
        self.lathe(start, axis, profile, color, n)

    def shaft(self, z0, z1, r, c, n=24, b=0):
        self.rod([0, 0, z0], [0, 0, z1], r, c, n, b)

    def collar(self, center, axis, r, length):
        L = length*.5
        self.lathe(center, axis, [(-L, 0), (-L, r - 5), (-L + 5, r), (L - 5, r), (L, r - 5), (L, 0)], shell)
        for sign in [-1, 1]:
            self.lathe(center, np.multiply(axis, sign), [(L - 4, r + 1), (L - 1, r - 2), (L, r - 2), (L, r - 5), (L + 1, r - 6), (L + 1, 0)], coal)
            self.lathe(center, np.multiply(axis, sign), [(L + 1, r*.8), (L + 2, r*.73), (L + 2, r*.54), (L + 1, r*.51)], rim)
            for a in np.arange(6)*np.pi/3:
                d = np.array([np.cos(a), 0, np.sin(a)])*(r - 9) + center
                self.lathe(d, np.multiply(axis, sign), [(L + 2, 1.9), (L + 2.4, 1.9), (L + 2.4, 0)], bolt, 6)

    def cable(self, ctrl, r):
        a, b, c, d = np.asarray(ctrl)
        t = np.linspace(0, 1, 13)[:, None]
        p = (1 - t)**3*a + 3*t*(1 - t)**2*b + 3*t*t*(1 - t)*c + t**3*d
        for v, w in zip(p, p[1:]):self.rod(v, w + (w - v)*.10, r, coal, 7)

def deck():
    m = Mesh()
    m.box([289, 0, -24], [852, 1110, 38], (62, 82, 89, 26))
    for y in (-556, 556):
        m.box([289, y, -23], [854, 7, 34], bolt)
    for x in [-136, 714]:
        m.box([x, 0, -20], [8, 1110, 34], silver)
    for x in [-75, 645]:
        for y in (-456, 456):
            m.box([x, y, -397], [46, 46, 720], bolt)
    # Measured ink border and reference tape on the mat
    xy = np.array([[75.5, 43.2], [146.3, 41.1], [158.5, 133.4], [62.2, 136.]])
    X = camera.unproject(xy, .18)
    for a, b in zip(X, np.roll(X, -1, axis=0)):
        s = unit(np.cross(a - b, [0, 0, 1]))*1.37
        m.quad(a + s, b + s, b - s, a - s, (9, 34, 53, -1))
    for u, v in [(50.6, 17.0), (166.6, 14.8), (6.2, 181.3), (202.3, 178.4)]:
        a, b, _ = camera.unproject(np.array([u, v]))
        m.box([a, b, .2], [21, 23, .2], (255, 253, 157, -1))
    return m

def pedestal(side):
    m = Mesh()
    s = 1 if side else - 1
    m.box([-32, -s*35, 2], [150, 190, 9], (52, 61, 77, 90))
    for i in range(4):
        for x in [36, -97]:
            y = -s*(118 - i*39)
            m.rod([x, y, 6.5], [x, y, 9], 5, coal, 12)
            m.rod([x, y, 9], [x, y, 10.1], 2.6, bolt, 6)
    m.box([-1, -s*97, 7], [7, 45, 2], coal)
    m.shaft(6, 17, 59, coal, 36, 3)
    m.shaft(15, 52, 52, shell, 36, 3)
    m.shaft(47, 52, 52.3, rim)
    return m

def turret():
    m = Mesh()
    m.shaft(52, 59, 48, coal)
    m.shaft(58, 95, 46, shell, 28, 4)
    m.box([0, 0, 98], [66, 80, 56], shell)
    m.collar([0, 0, 124], [0, 1, 0], 46, 100)
    return m

def upper():
    m = Mesh()
    m.rod([-14, 0, 0], [-282, 0, 39], 35, shell, 24, 9)
    m.rod([-25, 0, 0], [-90, 0, 10], 39, coal, 24, 6)
    m.rod([-42, 0, 4], [-47, 0, 5], 39.5, rim)
    m.collar([-282.5, 0, 39], [0, 1, 0], 43, 86)
    m.cable([[-59, -16, 34], [-78, -17, 76], [-233, -7, 55], [-270, 0, 68]], 3)
    return m

def lower():
    m = Mesh()
    m.rod([0, 0, 0], [149, 0, 27], 29, shell, 24, 6)
    m.rod([5, 0, 1], [56, 0, 10], 33, coal, 24, 3)
    m.rod([117, 0, 32], [175, 0, 39], 29, shell, 24, 4)
    m.rod([152, 0, 36], [159, 0, 37], 30, rim)
    m.cable([[0, 4, 30], [58, 18, 62], [56, 12, 59], [134, 9, 54]], 3)
    return m

def swivel():
    m = Mesh()
    m.shaft(-112, -14, 28, coal, 24, 4)
    m.shaft(-103, -84, 29, shell, 24, 3)
    m.collar([0, 0, 0], [0, 1, 0], 30, 64)
    return m

def wrist():
    m = Mesh()
    m.shaft(-6, 53, 30, shell, 28, 3)
    m.shaft(51, 54, 29, coal)
    m.shaft(54, 91, 26, shell, 28, 2)
    m.shaft(73, 79, 26.3, rim)
    m.box([-30, 0, 37], [1, 24, 19], label)
    for z in range(31, 46, 4):
        m.box([-30.7, 0, z], [.4, 18, 1], coal)
    return m

def hand(side):
    m = Mesh()
    m.shaft(-1, 6, 29, coal, 28)
    m.shaft(6, 57, 28, shell, 32, 4)
    m.shaft(9, 12, 26.4, rim)
    m.shaft(52, 54, 26.5, coal)
    # Locate the tape on the shaft in the wrist frame so the jaws straddle it.
    _, _, offset, twist = mounts[side]
    axis = rotvec(twist)
    m.box([0, 0, 63], [57, 67, 20], coal)
    m.box([0, 0, 73], [43, 128, 9], shell)
    for i in [-1, 1]:
        m.box([0, i*61, 76], [41, 6, 22], coal)
        m.box([0, i*25, 81], [29, 32, 14], shell)
        a = offset + axis @ [0, i*12, -158]
        b = offset + axis @ [0, i*12, -128]
        m.rod([0, i*25, 84], a, 7.7, shell, 8, 1)
        m.rod(a, b, 6.5, coal, 8, 1)
        for t in [-1, 1]:
            m.rod([17*t, 12*i, 84], [17*t, 51*i, 76], 2.2, rim, 8)
            for z in [30, 59, 78]:
                m.rod([23*t, i*8, z], [26*t, i*8, z], 1.95, bolt, 6)
    # Side sensor, clamp and lead
    m.box([-33, 0, 13], [18, 28, 40], rim)
    m.box([-51, 0, 29], [24, 31, 52], (240, 246, 255, 24))
    m.box([-51, 0, 11], [-25, 33, 5], coal)
    for y in [-7, 7]:
        m.rod([-51, y, 55], [-51, y, 58], 4, coal, 10)
    m.cable([[-58, 0, 11], [-66, 0, -62], [-31, 0, -70], [-25, 0, -33]], 2.7)
    for z in [4, 42]:
        for y in [-10, 10]:
            m.rod([-63, y, z], [-64, y, z], 1.8, bolt, 8)
    for y in range(-6, 7, 3):
        m.box([-63.1, y, 35], [.5, 1.25, 12], bolt)
    m.rod([-63, 0, 12], [-67, 0, 12], 4, rim, 10)
    m.box([-63.8, 0, 23], [.5, 13, 3], (78, 94, 110, 20))
    return m

def brush(side):
    m = Mesh()
    # Painted handle, transitioning smoothly from ferrule to stem
    profile = [(59, 49, 7), (69, 49, 7), (74, 40, 7), (80, 32, 7), (87, 25, 7), (96, 20, 7), (105, 16, 7), (115, 14, 7), (188, 13, 7)]
    for (a, w, h), (b, v, g) in zip(profile, profile[1:]):
        for s in (1, -1):
            m.quad([-s*w, s*h, -a], [s*w, s*h, -a], [s*v, s*g, -b], [-s*v, s*g, -b], cream)
            m.quad([s*w, s*h, -a], [s*w, -s*h, -a], [s*v, -s*g, -b], [s*v, s*g, -b], cream)
    m.box([0, 0, -56], [99, 15.8, 24], (177, 190, 204, 146))
    for d in (45, 47, 62, 66):
        m.box([0, 0, -d], [99.6, 16.4, 1.9], (229, 240, 250, 60))
    for x in range(-43, 46, 10):
        m.rod([x, -8.3, -54], [x, 8.3, -54], 1.3, bolt, 7)
    # Binding tape around fingers
    for i in range(7):
        m.rod([0, 0, -123 - 7*i], [0, 0, -131 - 7*i], min(22, 16 + i*2), [(284, 211, 17, 28), (276, 202, 9, 26)][i%2], 18, 1)
    return m

def geometry(arm):
    # Joint centers from a fit to forward kinematics. The recorded hand is
    # authoritative at the working end, avoiding accumulated encoder error.
    q = arm.q
    def rot(i):
        return np.array([rotation(*a) for a in q[:, i, None]*np.eye(3)[[2, 1, 1, 2, 1, 2][i]]])
    yaw = arm.R @ rot(0)
    u = yaw @ rot(1)
    v = u @ rot(2)
    s = v @ rotation(0, 1.484, 0) @ rot(3)
    w = s @ rot(4)
    shoulder = np.asarray(arm.base) + [0, 0, 124]
    elbow = shoulder + u @ [-282.5, 0, 39]
    joint = arm.hand - 92*arm.wrist[:, :, 2]
    return [(pedestal(arm.side), arm.R, arm.base), (turret(), yaw, arm.base), (upper(), u, shoulder), (lower(), v, elbow),
            (swivel(), s, joint), (wrist(), w, joint), (hand(arm.side), arm.wrist, arm.hand), (brush(arm.side), arm.brush, arm.tip)]
