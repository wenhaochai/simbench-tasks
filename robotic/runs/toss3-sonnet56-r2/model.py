"""Arm kinematics, camera and robot shapes. All constants were fitted to the dev data (see NOTES.md)."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial import ConvexHull

# camera: rotation vector, translation, focal length (px); world = base frame of the arm
CAM_RV = np.array([1.27731, -1.18141, 1.07252])
CAM_T = np.array([-0.36300, 0.11160, 0.51769])
FOCAL = 643.88
W, H = 640, 480
TABLE_Z = 0.0002
CUBE = 0.0297
BLACK = 0.019
# gripper frame: origin = hand point, the finger direction is -y, the jaws open along z
ROLL = -0.0183                   # offset of the wrist roll (rad)
PIVOT = np.array([0.0, 0.07684, 0.01187])   # axis of the moving jaw (along x)
RAD_PER_UNIT = -0.01864           # moving jaw angle per unit of recorded gripper

# arm chain, fitted to (joints, hand) with a residual below 1e-7 m
_SIGN = np.array([-1.0, -1.0, 1.0, 1.0, -1.0])
_OFF = np.array([0.0, -1.4188, 1.7716, -0.406, ROLL])
BASE = np.array([0.0, -0.0452, 0.119])


def _fk_exact(joints_deg):
    q = np.radians(joints_deg) * _SIGN + _OFF
    Rz = R.from_euler('z', q[0]).as_matrix()
    T1 = Rz @ R.from_euler('x', q[1]).as_matrix()
    T2 = T1 @ R.from_euler('x', q[2]).as_matrix()
    T3 = T2 @ R.from_euler('x', q[3]).as_matrix()
    T4 = T3 @ R.from_euler('y', q[4]).as_matrix()
    s = BASE + Rz @ [0, -0.0306, 0]                 # shoulder lift axis
    e = s + T1 @ [0, 0.0106, -0.1155]               # elbow axis
    w = e + T2 @ [0, -0.1248, 0.0515]               # wrist flex axis
    r = w + T3 @ [0, 0.0212, -0.0085]               # wrist roll
    h = r + T4 @ [0, -0.1811, 0]                    # hand
    return (Rz, T1, T2, T3, T4), (s, e, w, r, h)


class Arm:
    """Poses of the arm for a recorded motion, computed from the joints. robot['hand'] only removes
    the rounding error of the fitted chain (< 0.05 mm); it is ignored if it disagrees with the joints."""
    def __init__(self, joints, hand=None):
        self.frames = [_fk_exact(j) for j in joints]
        self.R = np.array([f[0][4] for f in self.frames])
        self.P = np.array([f[1][4] for f in self.frames])
        if hand is not None:
            d = np.asarray(hand) - self.P
            if np.abs(d).max() < 0.0002:
                self.P = self.P + d


def project(X):
    Y = X @ R.from_rotvec(CAM_RV).as_matrix().T + CAM_T
    return FOCAL * Y[:, :2] / Y[:, 2:] + [W / 2, H / 2]


class Hull:
    """Convex solid: vertices and outward planes n.x <= d."""
    def __init__(self, v, color=(0, 0, 0), name=''):
        self.v = np.asarray(v, float)
        h = ConvexHull(self.v)
        eq = np.unique(np.round(h.equations, 7), axis=0)
        self.n, self.d = eq[:, :3], -eq[:, 3]
        self.color = color
        self.name = name

    def posed(self, Rm, p):
        o = object.__new__(Hull)
        o.v = self.v @ Rm.T + p
        o.n = self.n @ Rm.T
        o.d = self.d + o.n @ p
        o.color, o.name = self.color, self.name
        return o


def prism(yz, x0, x1, color, name=''):
    return Hull([[x, y, z] for x in (x0, x1) for y, z in yz], color, name)


def box(c, half, color=(0, 0, 0), name='', Rm=np.eye(3)):
    s = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)]) * half
    return Hull(s @ Rm.T + c, color, name)


RED, BLUE, DARK = (8, 8, 140), (90, 35, 12), (22, 20, 20)    # BGR
# outlines traced from the video, in the (y, z) plane of the gripper
FIXED = [
    prism([(0.0919, -0.0463), (0.0889, -0.0068), (0.0557, -0.0100), (0.0542, -0.0358), (0.0583, -0.0505)], -.014, .014, BLUE, 'fbase'),
    prism([(0.0583, -0.0505), (0.0542, -0.0358), (0.0531, -0.0176), (0.0139, -0.0214), (0.0066, -0.0337), (0.0350, -0.0444)], -.009, .009, BLUE, 'fmid'),
    prism([(0.0066, -0.0337), (0.0139, -0.0214), (-0.0035, -0.0214), (-0.0098, -0.0220), (-0.0112, -0.0263), (-0.0062, -0.0308)], -.007, .007, BLUE, 'ftip'),
    # red outer plate, seen by the camera (no contact)
    prism([(.0919, -.0463), (.090, -.030), (.0557, -.037), (.0090, -.037), (.0090, -.0340), (.0350, -.0445), (.0583, -.0507)], -.0145, -.009, RED, 'vplate'),
]
MOVING = [   # at gripper = 0
    prism([(0.0797, 0.0007), (0.0811, 0.0096), (0.0732, 0.0169), (0.0570, 0.0202), (0.0442, 0.0199), (0.0462, -0.0025), (0.0526, -0.0078), (0.0711, -0.0046)], -.014, .014, RED, 'mhub'),
    prism([(0.0462, -0.0025), (0.0442, 0.0199), (0.0277, 0.0111), (0.0093, 0.0038), (0.0081, -0.0128), (0.0304, -0.0068)], -.009, .009, RED, 'mmid'),
    prism([(0.0081, -0.0128), (0.0093, 0.0038), (0.0038, 0.0009), (-0.0108, -0.0124), (-0.0105, -0.0172), (-0.0038, -0.0174)], -.007, .007, RED, 'mtip'),
]


def gripper_solids(Rm, p, angle):
    """World solids of the gripper for a pose and a moving jaw angle (rad)."""
    J = R.from_euler('x', angle).as_matrix()
    out = [h.posed(Rm, p) for h in FIXED]
    out += [h.posed(Rm @ J, p + Rm @ (PIVOT - J @ PIVOT)) for h in MOVING]
    return out


def _beam(a, b, hx, hz, color, name=''):
    d = b - a
    L = np.linalg.norm(d)
    u = d / L
    x = np.cross(u, [0, 0, 1.0])
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    z = np.cross(x, u)
    return box((a + b) / 2, [hx, L / 2 + .006, hz], color, name, np.column_stack([x, u, z]))


def _disc(c, axis_R, radius, half, color):
    """Cylinder along the local x axis."""
    t = np.linspace(0, 2 * np.pi, 14, endpoint=False)
    v = [[x, radius * np.cos(a), radius * np.sin(a)] for x in (-half, half) for a in t]
    return Hull(np.array(v) @ axis_R.T + c, color)


def arm_solids(frame, base=True):
    """Links of the arm, for drawing only."""
    (Rz, T1, T2, T3, T4), (s, e, w, r, h) = frame
    out = []
    if base:
        out += [box(BASE + [0, 0, -.085], [.04, .05, .032], RED), box(BASE + [0, 0, -.035], [.022, .022, .03], BLUE)]
    u = T4 @ [0, -1.0, 0]
    top = h - u * .092                   # where the gripper body starts
    for a, b, hz in ((s, e, .015), (e, w, .014)):
        side = Rz @ [1.0, 0, 0]          # the two-colour links: red in front, blue behind
        out.append(_beam(a - side * .008, b - side * .008, .011, hz, RED))
        out.append(_beam(a + side * .009, b + side * .009, .008, hz * .92, BLUE))
    out.append(_disc(s, T1, .022, .022, RED))
    out.append(_disc(e, T2, .019, .022, RED))
    out.append(_disc(e, T2, .007, .0235, DARK))
    out.append(_disc(w, T3, .0155, .022, RED))
    # wrist roll servo: red housing with its black face towards the camera
    a, b = w + (top - w) * .12, top - u * .006
    out.append(_beam(a, b, .017, .0185, RED))
    out.append(box((a + b) / 2 + T4 @ [-.018, 0, 0], [.0012, np.linalg.norm(b - a) * .36, .0135], DARK, '', T4))
    out.append(box(top + u * .002, [.012, .007, .012], DARK, '', T4))
    return out


def gripper_details(Rm, p, angle):
    """Screws and servo of the gripper (drawing only) and the two ends of the cable."""
    out = [box(p + Rm @ [0, .066, .019], [.0145, .013, .0055], DARK, '', Rm),
           box(p + Rm @ [0, .088, .012], [.012, .004, .012], BLUE, '', Rm)]
    J = R.from_euler('x', angle).as_matrix()
    for dy, dz in ((.008, .006), (.008, -.006), (-.006, .006), (-.006, -.006)):
        q = PIVOT + J @ [0, dy, dz]
        out.append(_disc(p + Rm @ (q + [-.0145, 0, 0]), Rm, .0022, .001, (120, 130, 140)))
    return out
