"""From the states of a rollout to shapes in the world (only for drawing and for the masks)."""
import numpy as np
from render import Prim, box_mesh, prism_mesh
from core import cord_rest_angle
from kin import rod
from visuals import gripper_prims, BLACK

# part ids
DOOR, ROBOT, BOXF, CORD, PLATE, ARM = 2, 1, 4, 5, 3, 9
WOOD = (108, 140, 172)
INNER = (58, 84, 122)
PLY = (52, 76, 112)
WHITE = (200, 205, 208)


def tube(points, r, color, pid, sides=6, tag=None):
    out = []
    for a, b in zip(points[:-1], points[1:]):
        out.append(cylinder(a, b, r, color, pid, sides, tag))
    return out


def cylinder(a, b, r, color, pid, sides=6, tag=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = np.linalg.norm(d) + 1e-9
    d = d / L
    e = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(d, e)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    ang = np.arange(sides) * 2 * np.pi / sides
    ring = r * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
    V = np.concatenate([a + ring - d * r * 0.4, b + ring + d * r * 0.4])
    n = sides
    F = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))] + [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)]
    return Prim((V, F), color=color, pid=pid, tag=tag)


def frame_mat(x, y):
    x = x / np.linalg.norm(x)
    y = y - x * (x @ y)
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], 1)


def block(lo, hi, T, R, color, pid=ARM, tag=None):
    return Prim(box_mesh(lo, hi), T, R, color, pid, tag)


def disc(center, axis, r, th, color, pid=ARM):
    return cylinder(center, center + axis * th, r, color, pid, sides=10)


def box_frame(geo, T, R):
    W, H, Dp, t = geo['W'], geo['H'], geo['Dp'], geo['tw']
    zb, zs0, zs1, zt = geo['zb'], geo['zs0'], geo['zs1'], geo['zt']
    parts = [((-Dp, 0, 0), (0, t, H), WOOD, 'side0'), ((-Dp, W - t, 0), (0, W, H), WOOD, 'side1'),
             ((-Dp, t, 0), (0, W - t, zb), WOOD, 'bottom'), ((-Dp, t, zs0), (0, W - t, zs1), WOOD, 'shelf'),
             ((-Dp, t, zt), (0, W - t, H), WOOD, 'top'), ((-Dp, t, zb), (-Dp + 0.005, W - t, zt), INNER, 'back'),
             ((-0.012, t, zb), (-0.001, W - t, zs0), (180, 150, 80), 'drawer')]
    return [Prim(box_mesh(lo, hi), T, R, c, BOXF, tag) for lo, hi, c, tag in parts]


def door_frame(geo, box_p, box_R, theta):
    """rotation and origin of the door in the world: X = R X_closed + T"""
    h = np.array([geo['hx'], 0, geo['hz']])
    c, s = np.cos(theta), np.sin(theta)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return box_p + box_R @ (h - Ry @ h), box_R @ Ry


def door_shapes(geo, box_p, box_R, theta, plates=True):
    T, R = door_frame(geo, box_p, box_R, theta)
    y0, y1, z0, z1 = geo['y0'], geo['y1'], geo['z0'], geo['z1']
    # 0.2 mm recessed: shut, its front is flush with the side boards and the ray caster needs a winner
    xf = geo['xf'] - 0.0002
    out = [Prim(box_mesh((xf - geo['td'], y0, z0), (xf, y1, z1)), T, R, (120, 140, 160), DOOR, 'door')]
    if plates:
        hx, hz, r = geo['hx'], geo['hz'], geo['pr']
        phi = np.linspace(0, np.pi / 2, 8)
        poly = [(hx - 0.004, hz)] + [(hx - 0.004 - r * np.sin(a), hz + r * np.cos(a)) for a in phi]
        for y in (y0 + 0.001, y0 + 0.62 * (y1 - y0), y1 - 0.005):
            out.append(Prim(prism_mesh(poly, y, y + 0.004), T, R, PLY, PLATE, 'plate'))
    return out


# the two cord loops as seen from the side in the first frame, (x, z) in the box frame
LOOP_UP = [(-.001, .207), (.006, .204), (.015, .198), (.021, .193), (.025, .188), (.025, .184), (.021, .185),
           (.015, .188), (.008, .195), (.003, .200), (-.001, .203)]
LOOP_LOW = [(.001, .103), (.007, .1065), (.0155, .1085), (.025, .1085), (.031, .1055), (.032, .1015),
            (.027, .099), (.0185, .098), (.0085, .0995), (.0015, .100)]
LOOP_Y = 0.095
CORD_COLOUR = (172, 180, 186)


def loop_points(shape):
    """give the flat outline some width sideways: one strand on each side"""
    n = len(shape)
    f = np.arange(n) / (n - 1)
    y = LOOP_Y + 0.007 * np.sin(2 * np.pi * f)
    return [np.array([x, yy, z]) for (x, z), yy in zip(shape, y)]


def handle_shapes(P, geo, box_p, box_R, theta, cord_R):
    """the two cord loops: the upper one moves with the door and swings (with the simulated cord),
    the lower one is part of the box"""
    T, R = door_frame(geo, box_p, box_R, theta)
    up = loop_points(LOOP_UP)
    A = (up[0] + up[-1]) / 2
    # the outline was traced on the cord hanging at rest, so it turns with the cord relative to that rest
    turn = cord_R @ rod(np.array([0.0, cord_rest_angle(P), 0.0])).T
    pts = [T + R @ (A + turn @ (q - A)) for q in up]
    out = tube(pts, 0.0022, CORD_COLOUR, CORD, tag='cord')
    pts = [box_p + box_R @ q for q in loop_points(LOOP_LOW)]
    out += tube(pts, 0.0022, CORD_COLOUR, CORD, tag='cord2')
    return out


def base_shapes(calib):
    """static part of the robot, standing on the table around the pan axis"""
    out = []
    z = np.array([0, 0, 1.0])
    # orientation of the base plate: towards the two feet seen on the table
    b1 = np.r_[calib['B1'], 0.0]
    b2 = np.r_[calib['B2'], 0.0]
    fwd = np.array([np.cos(calib['base_yaw']), np.sin(calib['base_yaw']), 0])
    R = frame_mat(fwd, np.cross(z, fwd))
    O = np.zeros(3)
    out.append(block((-0.022, -0.016, 0.004), (0.022, 0.016, 0.055), O, R, BLACK))
    for s in (-1, 1):
        out.append(block((-0.014, s * 0.027 - 0.002, 0.000), (0.020, s * 0.027 + 0.002, 0.058), O, R, BLACK))
    out.append(block((-0.022, -0.029, 0.054), (0.022, 0.029, 0.061), O, R, BLACK))
    for b in (b1, b2):
        d = b / np.linalg.norm(b)
        Rb = frame_mat(d, np.cross(z, d))
        out.append(block((0.012, -0.015, 0.000), (np.linalg.norm(b) + 0.008, 0.015, 0.006), O, Rb, BLACK))
        out.append(block((np.linalg.norm(b) - 0.006, -0.013, 0.0), (np.linalg.norm(b) + 0.006, 0.013, 0.030), O, Rb, BLACK))
    out.append(disc(R @ np.array([0.005, 0.030, 0.030]), R[:, 1], 0.0075, 0.002, (60, 58, 55)))
    return out


def arm_shapes(calib, K, k, hand_p, hand_R, jaw, grip):
    """K: forward kinematics of all frames; k: frame.  hand_p, hand_R, jaw: state of the simulated hand"""
    S, E, W = K['S'][k], K['E'][k], K['W'][k]
    n, d1, d2, a, u = K['n'][k], K['d1'][k], K['d2'][k], K['a'][k], K['u'][k]
    z = np.array([0, 0, 1.0])
    out = []
    Rp = frame_mat(u, n)
    # turret with the shoulder servo
    O = np.zeros(3)
    out.append(block((-0.019, -0.021, 0.062), (0.019, 0.019, S[2] + 0.014), O, Rp, BLACK))
    out.append(block((-0.023, -0.024, 0.060), (0.023, 0.022, 0.068), O, Rp, BLACK))

    def link(A, d, L, lat_off):
        R = frame_mat(d, n)   # x along the link, y sideways
        for s in (-1, 1):
            y = s * 0.0195
            out.append(block((-0.008, y - 0.0028, -0.0115), (L * 0.56, y + 0.0028, 0.0115), A, R, BLACK))
            out.append(block((L * 0.46, y - 0.0028, -0.0130), (L + 0.008, y + 0.0028, 0.0130), A, R, (34, 30, 28)))
            for x in (L * 0.47,):
                out.append(disc(A + R @ np.array([x, y + 0.0028, 0.0]), R[:, 1], 0.0042, 0.001, (170, 170, 172)))
        # the hole and screw pattern in the middle of the link
        c0 = A + R @ np.array([L * 0.52, 0.0230, 0.0])
        out.append(disc(c0, R[:, 1], 0.0034, 0.0006, (190, 192, 195)))
        for q in range(4):
            off = np.array([np.cos(q * np.pi / 2), 0, np.sin(q * np.pi / 2)]) * 0.0072
            out.append(disc(c0 + R @ off, R[:, 1], 0.0015, 0.001, (165, 165, 170)))
        for x in (0.016, L - 0.028):
            for zz in (-0.007, 0.007):
                out.append(disc(A + R @ np.array([x, 0.0223, zz]), R[:, 1], 0.0014, 0.001, (110, 110, 112)))
        # cable
        out.extend(tube([A + R @ np.array([L * f, -0.024, -0.010 - 0.006 * np.sin(np.pi * f)]) for f in (0.05, 0.35, 0.65, 0.95)],
                        0.0016, (40, 40, 80), ARM, 4))
        # servo at the far joint
        out.append(block((L - 0.036, -0.0165, -0.0118), (L + 0.010, 0.0165, 0.0118), A, R, (18, 16, 15)))
        out.append(block((L - 0.030, 0.0165, -0.0050), (L - 0.012, 0.0170, 0.0060), A, R, (60, 90, 120)))
        out.append(block((L * 0.50 - 0.004, -0.0195, -0.010), (L * 0.50 + 0.004, 0.0195, 0.010), A, R, BLACK))

    link(S, d1, calib['L1'], 0)
    link(E, d2, calib['L2'], 0)
    for J in (S, E, W):
        out.append(disc(J + n * 0.0225, n, 0.0095, 0.0025, (48, 44, 42)))
        out.append(disc(J + n * 0.025, n, 0.0034, 0.0015, (175, 175, 178)))
        for da in (0, 1, 2, 3):
            v = np.array([np.cos(da * np.pi / 2), 0, np.sin(da * np.pi / 2)])
            out.append(disc(J + n * 0.025 + frame_mat(u, n) @ v * 0.0068, n, 0.0019, 0.0016, (165, 165, 170)))
    # wrist: bracket on the pitch axis and the roll servo up to the hand
    R = frame_mat(a, n)
    for s in (-1, 1):
        y = s * 0.0195
        out.append(block((-0.008, y - 0.0028, -0.012), (0.022, y + 0.0028, 0.012), W, R, BLACK))
    out.append(block((0.012, -0.021, -0.012), (0.020, 0.021, 0.026), W, R, BLACK))
    out.append(cylinder(W + a * 0.004 + R[:, 2] * 0.026, hand_p + hand_R @ np.array([-0.022, 0.006, 0.0]), 0.014, BLACK, ARM, 8))
    pv = np.asarray(calib['P'])
    out += gripper_prims(grip, hand_p, hand_R, jaw, pv, ROBOT)
    # horn of the gripper servo at the pivot, seen on the camera side
    c0 = hand_p + hand_R @ (pv + np.array([0.0, 0.012, 0.0]))
    ny = hand_R[:, 1]
    for q in range(4):
        off = np.array([np.cos(q * np.pi / 2 + 0.6), 0, np.sin(q * np.pi / 2 + 0.6)]) * 0.0065
        out.append(disc(c0 + hand_R @ off, ny, 0.0020, 0.0015, (175, 178, 185), ROBOT))
    return out
