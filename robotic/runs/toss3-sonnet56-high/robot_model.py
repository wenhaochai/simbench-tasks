"""Visual model of the arm and gripper (used for occlusion and for rendering), traced from the dev videos."""
import numpy as np
import scene as S
from raycast import Solid, box, prism

RED = (175, 8, 10)           # RGB
BLUE = (10, 45, 135)
BLACK = (18, 18, 20)
METAL = (150, 150, 145)
mm = 0.001


def _p(pts):
    return [(y * mm, z * mm) for y, z in pts]


def gripper_fixed():
    """Parts rigid with the roll link; origin at the hand point."""
    return [
        # fixed finger: blue inner strip, red outer shell
        prism(_p([(-52, -22), (9, -21.3), (20, -22.3), (19, -25.5), (13.5, -28.5), (7, -30.8), (-52, -32.5)]), -7 * mm, 8 * mm, BLUE),
        prism(_p([(-16, -22), (-12, -22), (-12, -20.3), (-16, -20.3)]), -6 * mm, 7 * mm, BLUE),
        prism(_p([(8, -22), (15, -22), (12, -19.7), (10, -19.7)]), -6 * mm, 7 * mm, BLUE),
        prism(_p([(-82, -32.5), (-55, -32), (7, -30.8), (-40.6, -50.4), (-60, -52.1), (-79, -51.9), (-82, -43.5)]), -9 * mm, 11 * mm, RED),
        prism(_p([(-52, -32.5), (7, -30.8), (-20, -41.5), (-52, -41.5)]), -9 * mm, 11 * mm, RED),
        # housing of the jaw servo
        prism(_p([(-84, -32.5), (-84, -8), (-52, -8), (-49, -22), (-52, -32.5)]), -15 * mm, 15 * mm, BLUE),
        box((0, -66 * mm, -2 * mm), (16 * mm, 14 * mm, 10 * mm), BLACK),
        box((0, -82 * mm, -2 * mm), (18 * mm, 4.5 * mm, 22 * mm), BLUE),
        box((-16 * mm, -66 * mm, 6 * mm), (3 * mm, 14 * mm, 16 * mm), BLUE),
    ]


def gripper_moving():
    """Moving jaw, in the frame of its pivot at jaw angle 0."""
    parts = [
        prism(_p([(-10, -6), (-9.4, 3), (-6, 10), (2, 14), (18, 15.3), (26, 14.7), (26, -4), (22, -8.4), (9, -9.7), (0, -10.5)]), -20 * mm, 26 * mm, RED),
        prism(_p([(22, -2.5), (84, -2.5), (83, -0.8), (76.6, 2.2), (67, 6.9), (59.6, 10.3), (26, 14.7), (22, 14.7)]), -8 * mm, 8 * mm, RED),
        prism(_p([(24, -5), (72, -5), (84, -4), (83, -2.5), (24, -2.5)]), -6 * mm, 6 * mm, BLUE),
        prism(_p([(73, -4.5), (75, -7), (81, -6), (84, -4)]), -6 * mm, 6 * mm, BLUE),
    ]
    for y, z in [(-4.5, -3), (3, 7), (10, -4.5), (11.5, 5.5)]:
        parts.append(box((27.0 * mm, y * mm, z * mm), (1.0 * mm, 1.9 * mm, 1.9 * mm), METAL))
    return parts


def links():
    """Arm links, each in the frame of the joint that carries it (chain index 0..3)."""
    def beam(a, b, wx, wz, color, x=0.0):
        a, b = np.asarray(a, float), np.asarray(b, float)
        u = (b - a) / np.linalg.norm(b - a)
        v = np.cross([1.0, 0, 0], u)
        V = [p + np.array([x + i * wx, 0, 0]) + j * wz * v for p in (a, b) for i in (-1, 1) for j in (-1, 1)]
        return Solid(V, color)

    def disc(c, r, wx, color, x=0.0):
        ang = np.linspace(0, 2 * np.pi, 11)[:-1]
        V = [[x + i * wx, c[1] + r * np.cos(a), c[2] + r * np.sin(a)] for i in (-1, 1) for a in ang]
        return Solid(V, color)

    elbow = S.ELBOW - S.PITCH
    wrist = S.WRIST - S.ELBOW
    roll = S.ROLL - S.WRIST
    horn = np.array([0, 0.012, 0.006])         # wrist-flex servo horn as seen in the videos
    wrist_link = [
        # wrist-roll servo
        box((0, 0.050, 0.0095), (0.0175, 0.022, 0.0155), RED),
        box((0.004, 0.038, -0.0095), (0.011, 0.022, 0.0045), BLUE),
        box((-0.0185, 0.0515, 0.0070), (0.0015, 0.0165, 0.0125), BLACK),
        box((0.0185, 0.0515, 0.0070), (0.0015, 0.0165, 0.0125), BLACK),
        disc(horn, 0.0150, 0.022, RED),
        beam((0, 0.012, 0.012), (0, 0.068, 0.016), 0.015, 0.007, BLUE, x=0.006),
    ] + [box(horn + (-0.0225, dy, dz), (0.0006, 0.0018, 0.0018), BLACK)
         for dy, dz in ((0.006, 0.003), (-0.006, -0.003), (0.003, -0.006), (-0.003, 0.006))]
    end = wrist + np.array([0, -0.003, 0.012])     # the forearm's side plates end a little off the axis
    forearm = [
        beam((0, 0, 0), end, 0.016, 0.0125, RED),
        beam((0, 0, 0), end, 0.005, 0.0150, BLUE, x=0.017),
        beam(end * 0.70, end * 0.80, 0.022, 0.0165, BLUE),
        disc(end, 0.015, 0.021, RED),
        disc((0, 0, 0), 0.015, 0.021, RED),
    ]
    across = np.cross([1.0, 0, 0], elbow) / np.linalg.norm(elbow)
    far = elbow - 0.014 * across               # drawn where the videos put it: just off the left edge
    upper = [
        beam((0, 0, 0), far, 0.015, 0.011, RED),
        disc(far, 0.015, 0.022, BLUE),
        disc((0, 0, 0), 0.022, 0.026, RED),
    ]
    shoulder = [
        beam((0, -0.005, 0.045), (0, -0.031, 0.119), 0.022, 0.022, RED),
        box((0, 0, 0.055), (0.026, 0.026, 0.022), BLUE),
    ]
    return [shoulder, upper, forearm, wrist_link]


BASE = [box((0, -0.035, 0.012), (0.055, 0.05, 0.022), RED), box((0, -0.0452, 0.045), (0.03, 0.03, 0.012), BLUE)]


class Arm:
    def __init__(self):
        self.links = links()
        self.fixed = gripper_fixed()
        self.moving = gripper_moving()

    def posed(self, q_deg, jaw, offset=(0, 0, 0), roll=0.0, gripper_only=False):
        """(solid, R, t) for the arm at joint angles q_deg (5,) and jaw angle jaw (rad)."""
        frames, hand = S.chain(q_deg, S.ROLL0 + roll)
        return self.posed_from(frames, hand, 0, jaw, offset, gripper_only)

    def posed_from(self, frames, hand, i, jaw, offset=(0, 0, 0), gripper_only=False):
        """Like posed(), for entry i of an already computed kinematic chain."""
        out = []
        if not gripper_only:
            out += [(s, np.eye(3), np.zeros(3)) for s in BASE]
            for j, group in enumerate(self.links):
                Rm, p = frames[j][0][i], frames[j][1][i]
                out += [(s, Rm, p) for s in group]
        Rm = frames[4][0][i]
        g = hand[i] + Rm @ np.asarray(offset, float)
        out += [(s, Rm, g) for s in self.fixed]
        c, s_ = np.cos(jaw), np.sin(jaw)
        Rj = Rm @ np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
        out += [(s, Rj, g + Rm @ S.PIVOT) for s in self.moving]
        return out
