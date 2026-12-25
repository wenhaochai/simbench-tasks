"""Triangle meshes of the arm (approximate, built from boxes and prisms) for occlusion and rendering.
Colours are BGR. Only the fingers take part in the simulation (geom.py); everything here is visual."""
import numpy as np
import geom, robot

WHITE = (205, 210, 212)
SHADE = (185, 192, 196)
BLACK = (28, 26, 26)
GREEN = (38, 118, 98)
PCBGREEN = (90, 130, 60)
METAL = (150, 150, 150)
WOOD = (110, 160, 195)


def box(lo, hi, colour):
    lo, hi = np.array(lo, float), np.array(hi, float)
    V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    T = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    return V[np.array(T)], colour


def extrude(outline, z0, z1, colour):
    """polygon in x-y (counter-clockwise), extruded from z0 to z1"""
    o = np.array(outline, float); n = len(o)
    a = np.c_[o, np.full(n, z0)]; b = np.c_[o, np.full(n, z1)]
    T = []
    for k in range(1, n - 1):
        T.append((a[0], a[k + 1], a[k])); T.append((b[0], b[k], b[k + 1]))
    for i in range(n):
        j = (i + 1) % n
        T.append((a[i], a[j], b[j])); T.append((a[i], b[j], b[i]))
    return np.array(T), colour


def cylinder(c0, c1, r, colour, n=12):
    c0, c1 = np.array(c0, float), np.array(c1, float)
    d = c1 - c0; d /= np.linalg.norm(d)
    u = np.cross(d, [1, 0, 0] if abs(d[0]) < 0.9 else [0, 1, 0]); u /= np.linalg.norm(u)
    v = np.cross(d, u)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = r * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
    T = []
    for i in range(n):
        j = (i + 1) % n
        T += [(c0 + ring[i], c0 + ring[j], c1 + ring[j]), (c0 + ring[i], c1 + ring[j], c1 + ring[i]),
              (c0, c0 + ring[j], c0 + ring[i]), (c1, c1 + ring[i], c1 + ring[j])]
    return np.array(T), colour


def stripe(pts, outward, colour):
    """flat triangle painted just outside a finger face"""
    p = np.array(pts, float) + np.array(outward, float)
    return p[None], colour


def finger_parts(body):
    out = []
    pieces = [o for b, o in geom.fingers() if b == body]
    for o in pieces:
        V, T, _ = geom.prism(o)
        out.append((V[T], WHITE))
    return out


def cable(points, r, colour):
    T = [cylinder(a, b, r, colour, 5)[0] for a, b in zip(points[:-1], points[1:])]
    return np.concatenate(T), colour


def body_meshes():
    """list per body of (triangles (n,3,3) in the body frame, colour)"""
    B = [[] for _ in robot.BODIES]
    # 0: the stand, fixed to the table (arm base frame: -y is forward, z up)
    B[0] += [box((-0.055, -0.085, -0.012), (0.055, 0.030, 0.006), WHITE),
             box((-0.033, -0.078, 0.006), (0.033, -0.020, 0.052), WHITE),
             box((-0.040, -0.030, 0.006), (0.040, 0.020, 0.040), SHADE),
             box((-0.043, -0.062, 0.024), (-0.033, -0.022, 0.044), WOOD),
             box((-0.050, -0.098, -0.012), (-0.020, -0.085, 0.008), PCBGREEN),
             box((-0.058, -0.078, 0.012), (-0.043, -0.050, 0.048), BLACK)]
    # 1: turret (y is up here); shoulder motor holder
    B[1] += [box((-0.028, 0.040, -0.022), (0.028, 0.078, 0.030), WHITE),
             box((-0.020, 0.075, 0.008), (0.020, 0.108, 0.052), BLACK),
             box((-0.030, 0.082, 0.014), (-0.020, 0.122, 0.048), WHITE),
             box((0.020, 0.082, 0.014), (0.030, 0.122, 0.048), WHITE)]
    # rows of screw holes on the white bracket of the shoulder motor
    for y in (0.050, 0.066):
        for x in (-0.018, -0.006, 0.006, 0.018):
            for z in (-0.0226, 0.0306):
                B[1] += [cylinder((x, y, z - 0.0006), (x, y, z + 0.0006), 0.0022, (90, 90, 95), 6)]
    # 2: upper arm, shoulder axis -> elbow axis
    B[2] += [box((-0.022, -0.012, -0.014), (0.022, 0.034, 0.016), WHITE),
             box((-0.018, 0.020, 0.012), (0.018, 0.100, 0.038), WHITE),
             box((-0.021, 0.090, 0.008), (0.021, 0.128, 0.048), BLACK),
             box((-0.028, 0.100, 0.016), (0.028, 0.124, 0.040), WHITE)]
    # 3: forearm, elbow -> wrist
    B[3] += [box((-0.022, -0.016, -0.012), (0.022, 0.022, 0.028), WHITE),
             box((-0.018, -0.012, 0.022), (0.018, 0.018, 0.110), WHITE),
             box((-0.021, -0.012, 0.098), (0.021, 0.026, 0.140), BLACK),
             box((-0.028, -0.008, 0.122), (0.028, 0.018, 0.148), WHITE)]
    # 4: wrist, pitch axis -> roll motor
    B[4] += [box((-0.018, -0.052, -0.016), (0.018, 0.010, 0.016), BLACK),
             box((-0.025, -0.020, -0.012), (-0.018, 0.012, 0.012), WHITE),
             box((0.018, -0.020, -0.012), (0.025, 0.012, 0.012), WHITE)]
    # 5: gripper body and fixed finger.  The motor of the moving jaw sits on the -x side.
    outline = [(0.0340, -0.0400), (0.0345, -0.0180), (0.0270, 0.0020), (0.0050, 0.0020), (0.0050, -0.0400)]
    B[5] += [extrude(outline, -0.0185, 0.0185, WHITE),
             box((-0.0330, -0.0360, -0.0170), (0.0060, -0.0070, 0.0170), BLACK),
             box((0.0050, -0.0440, -0.0100), (0.0340, -0.0360, 0.0100), WHITE)]
    B[5] += finger_parts(5)
    # the servo cable along the wrist and the screws of the motor mount
    B[5] += [cable([(-0.012, 0.012, -0.017), (-0.016, -0.004, -0.021), (-0.010, -0.014, -0.022)], 0.0011, (40, 40, 150)),
             cable([(-0.008, 0.012, -0.017), (-0.011, -0.004, -0.022), (-0.005, -0.014, -0.022)], 0.0011, BLACK)]
    for x, y in ((0.026, -0.010), (0.026, -0.030), (0.010, -0.010)):
        for z in (-0.0188, 0.0188):
            B[5] += [cylinder((x, y, z - 0.0005), (x, y, z + 0.0005), 0.0024, METAL, 8)]
    # 6: moving jaw: the forked horn around its axis, then the finger
    theta = robot.C['jaw'][0] + robot.C['jaw'][1] * geom.CLOSED_GRIP / 100
    R, p = robot.jaw_R(theta), robot.PIVOT
    def m(q): return (np.array(q) - p) @ R                        # closed-position coordinates -> moving frame
    horn = [m((x, y, 0))[:2] for x, y in [(-0.0280, -0.0140), (-0.0140, -0.0130), (-0.0060, -0.0400),
                                          (0.0030, -0.0480), (-0.0210, -0.0480), (-0.0290, -0.0310)]]
    for z0, z1 in ((-0.0215, -0.0170), (0.0170, 0.0215)):
        B[6] += [extrude(horn, z0, z1, WHITE)]
    cross = [m((x, y, 0))[:2] for x, y in [(-0.0250, -0.0400), (0.0000, -0.0400), (0.0030, -0.0480), (-0.0230, -0.0480)]]
    B[6] += [extrude(cross, -0.0170, 0.0170, WHITE)]
    for dz in (-0.0218, 0.0218):
        B[6] += [cylinder((0, 0, dz - 0.0006), (0, 0, dz + 0.0006), 0.0090, SHADE)]
        for k in range(4):
            a = k * np.pi / 2 + np.pi / 4
            c = (0.005 * np.cos(a), 0.005 * np.sin(a), dz * 1.03)
            B[6] += [cylinder((c[0], c[1], c[2] - 0.0006), (c[0], c[1], c[2] + 0.0006), 0.0017, METAL, 8)]
    B[6] += finger_parts(6)
    # green stripes on the camera side of the fingers
    for body, key in ((5, 'stripe_fixed'), (6, 'stripe_moving')):
        P = np.array(robot.C[key])
        sign = -1 if body == 5 else 1
        q = P.copy()
        q[:, 2] = sign * np.abs(q[:, 2])
        # lift each corner onto the finger face
        h = np.array([0.0044, 0.0083, 0.0083]) * sign
        q[:, 2] = h
        B[body].append(stripe(q, (0, 0, sign * 0.0006), GREEN))
    return B


MESHES = body_meshes()
