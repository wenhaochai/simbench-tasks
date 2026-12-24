"""The robot's hands as geometry, driven only by robot.npz.

Every part is defined in the gripper frame G = (a: towards the finger tips,
s: sideways, away from the body for the left arm, n: up, towards the wrist
camera).  The right arm is the mirror image in s.
"""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from scene import C
from render import Mesh, hull, box, cylinder, capsule, circle

TAU = float(C['tau'])                       # video lags the robot log by TAU frames
RIGHT_SCALE = 0.915                         # depth correction of the right arm (NOTES.md)
CONTACT_BACK = 0.004
MIRROR = np.diag([1., -1, 1])

BLACK = (28, 28, 26)
SILVER = (172, 168, 162)
WHITE = (205, 203, 200)
BROWN = (30, 36, 80)
GOLD = (70, 125, 165)
CYAN = (230, 225, 60)


class Arm:
    def __init__(self, robot, side):
        self.side = side
        name = 'left' if side == 'L' else 'right'
        self.scale = 1.0 if side == 'L' else RIGHT_SCALE
        t = np.asarray(robot['t'], float)
        self.n = len(t)
        self.pos = np.asarray(robot[f'hand_{name}'], float)
        self.eul = np.unwrap(np.asarray(robot[f'hand_rot_{name}'], float), axis=0)
        self.grip = np.asarray(robot[f'gripper_{name}'], float)
        self.M, self.c = C[f'M_{side}'], C[f'c_{side}']
        self.GR, self.Gt = C[f'GR_{side}'], C[f'Gt_{side}']

    def _interp(self, v, i):
        j = np.arange(self.n)
        return np.stack([np.interp(i, j, v[:, k]) for k in range(v.shape[1])], -1)

    def poses(self, idx):
        """G -> world at (fractional) video frame indices: R (N,3,3), t (N,3)"""
        i = np.clip(np.atleast_1d(idx) - TAU, 0, self.n - 1)
        pos = self._interp(self.pos, i)
        Rm = Rot.from_euler('xyz', self._interp(self.eul, i)).as_matrix()
        R = self.M @ Rm @ self.GR
        t = (pos + Rm @ self.Gt - self.c) @ self.M.T
        return R, t * self.scale

    def opening(self, frame):
        return float(np.clip(np.interp(frame - TAU, np.arange(self.n), self.grip) / 1000.0, 0, 1))

    def local(self, p):
        """left-arm description of a point -> this arm's G frame (mirrored, scaled)"""
        p = np.asarray(p, float)
        if self.side == 'R':
            p = p * [1, -1, 1]
        return p * self.scale

    # ------------------------------------------------------------ finger geometry
    def fingers(self, o):
        """[(pivot, elbow, tip)] of the two fingers for opening o in [0,1] (left-arm coords)"""
        out = []
        for sgn, open_tip in ((1, (0.138, 0.040, 0.006)), (-1, (0.139, -0.043, 0.008))):
            pivot = np.array((0.087, sgn * 0.034, 0.006))
            closed_tip = np.array((0.146, sgn * 0.008, -0.008))
            tip = closed_tip + o * (np.array(open_tip) - closed_tip)
            elbow = pivot + 0.5 * (tip - pivot) + [0, sgn * 0.006, 0]
            out.append((pivot, elbow, tip))
        return out

    def spheres(self, o):
        """collision spheres of the hand: centres (K,3) in G, radii (K,)"""
        pts, rad = [], []

        def chain(p, q, r, m):
            for s in np.linspace(0, 1, m):
                pts.append(np.asarray(p) * (1 - s) + np.asarray(q) * s)
                rad.append(r)

        for pivot, elbow, tip in self.fingers(o):
            chain(pivot, elbow, 0.008, 4)
            chain(elbow, tip, 0.008, 5)
        for s in (-0.02, 0.02):                                   # palm
            chain((0.02, s, 0), (0.082, 1.4 * s, 0), 0.020, 4)
        chain((-0.07, 0, 0), (-0.005, 0, 0), 0.033, 4)            # wrist cylinder
        chain((0.015, 0.035, 0.118), (0.052, 0.050, 0.118), 0.022, 3)   # wrist camera
        chain((-0.01, 0.040, 0.055), (0.022, 0.042, 0.100), 0.010, 3)   # its bracket
        pts = np.array([self.local(p) for p in pts])
        if self.side == 'L':
            pts[:, 0] -= CONTACT_BACK       # contact depth of the left hand (NOTES.md)
        return pts, np.array(rad) * self.scale

    # ------------------------------------------------------------ visual geometry
    def mesh(self, o):
        L = self.local
        sc = self.scale
        parts = []
        # gripper body and palm
        ring0 = circle((0.0, 0, 0), (1, 0, 0), 0.027, 12)
        mid = [(0.045, s, n) for s in (-0.024, 0.024) for n in (-0.020, 0.020)]
        parts.append(hull([L(p) for p in np.r_[ring0, mid]], BLACK))
        palm = [(0.091, s, n) for s in (-0.040, 0.040) for n in (-0.008, 0.012)]
        parts.append(hull([L(p) for p in mid + palm], BLACK))
        for pivot, elbow, tip in self.fingers(o):
            for p, q in ((pivot, elbow), (elbow, tip)):
                parts.append(capsule(L(p), L(q), 0.0068 * sc, BLACK, 6))
            d = tip - elbow
            d = d / np.linalg.norm(d)
            pad = [tip + u * 0.009 * d + np.array((0, s, n)) for u in (-1, 1)
                   for s in (-0.005, 0.005) for n in (-0.010, 0.010)]
            parts.append(hull([L(p) for p in pad], BLACK))
            for dy in (-0.005, 0.007):          # pivot screws
                parts.append(box(L(pivot) - 0.0026, L(pivot) + 0.0026, (95, 95, 95)).moved(
                    np.eye(3), L((0, dy, 0.011))))
        # silver wrist cylinder with its status light
        parts.append(cylinder(L((-0.062, 0.013, 0)), L((0.010, 0.006, 0)), 0.030 * sc, SILVER))
        parts.append(cylinder(L((0.004, 0.006, 0)), L((0.013, 0.005, 0)), 0.032 * sc, (205, 200, 195)))
        led = np.array((-0.022, -0.019, 0.017) if self.side == 'L' else (-0.020, -0.009, 0.0))
        parts.append(hull(circle(L(led), L((0, -0.75, 0.66)), 0.009 * sc, 8).tolist()
                          + [L(led + (0, -0.002, 0.002))], CYAN))
        # cable
        parts.append(capsule(L((-0.037, -0.022, -0.026)), L((0.012, -0.034, -0.004)), 0.004 * sc, BLACK, 5))
        # bracket of the wrist camera and the camera
        for p, q, w in (((-0.020, 0.030, 0.024), (-0.003, 0.036, 0.066), 0.017),
                        ((-0.003, 0.036, 0.066), (0.032, 0.042, 0.106), 0.014)):
            pts = [np.array(r) + (da, ds, 0) for r in (p, q) for da in (-0.005, 0.005) for ds in (-w, w)]
            parts.append(hull([L(r) for r in pts], SILVER))
        cam = [(a, s, n) for a in (0.026, 0.072) for s in (0.027, 0.063) for n in (0.106, 0.133)]
        parts.append(hull([L(p) for p in cam], SILVER))
        for p in ((0.047, 0.048, 0.135), (0.035, 0.044, 0.135), (0.027, 0.058, 0.120), (0.027, 0.028, 0.120)):
            parts.append(box(L(p) - 0.003, L(p) + 0.003, (90, 90, 90)))
        # wrist motor with gold cap, then the forearm
        top = np.array((-0.090, 0.036, 0.057))
        axis = np.array((-0.20, 0.34, 0.92))
        axis /= np.linalg.norm(axis)
        parts.append(cylinder(L(top - 0.092 * axis), L(top), 0.035 * sc, BROWN))
        parts.append(cylinder(L(top), L(top + 0.004 * axis), 0.029 * sc, GOLD))
        parts.append(capsule(L((-0.11, 0.048, -0.015)), L((-0.21, 0.078, -0.035)), 0.038 * sc, BROWN))
        parts.append(capsule(L((-0.21, 0.078, -0.035)), L((-0.44, 0.16, -0.07)), 0.050 * sc, BROWN))
        return Mesh.join(parts)
