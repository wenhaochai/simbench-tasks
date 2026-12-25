"""Meshes shared by both cameras in the hand and block coordinate frames."""
import numpy as np
from raster import loft, box, rings, norm
from dynamics import PAD_WIDTH, PAD_HEIGHT, PAD_DEPTH
from geometry import prism

WHITE = [245, 251, 250]
SILVER = [192, 185, 177]
DARK = [32, 34, 32]


def profile(sections, colors, exponent=1.0, n=32):
    return loft([(0, 0, z, rx, ry) for z, rx, ry in sections], colors, n, exponent)

def basis(axis):
    z = norm(axis)
    b = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = norm(np.cross(b, z))
    return np.stack([x, np.cross(z, x), z], axis=1)

def along(sections, colors=None):
    if colors is None:
        colors = [WHITE] * (len(sections) - 1)
    return profile([(z, r, r) for z, r in sections], colors)

class Assembly:
    def __init__(self, p):
        radius, height = p[-2:]
        v = prism(radius, height).reshape(2, 6, 3)
        self.block = rings(v, [[44, 68, 251]])
        self.pad = box(PAD_WIDTH / 2, PAD_DEPTH / 2, PAD_HEIGHT / 2, [35, 36, 35])
        self.strip = box(0.013, 0.004, 0.192, [167, 171, 172])
        self.knuckle = profile([(0, 0.07, 0.1), (0.04, 0.099, 0.12), (0.22, 0.109, 0.13), (0.27, 0.085, 0.11)], [DARK] * 3, 0.5, 16)
        self.bolt = along([(0, 0.032), (0.013, 0.032), (0.023, 0.026)], [[80, 82, 80], [170, 173, 171]])

        self.sole = profile([(0.57, 0.38, 0.18), (0.63, 0.46, 0.21), (0.72, 0.48, 0.21)], [[31, 34, 33], [44, 45, 43]], 0.5)
        sections = [(0.672, 0.39, 0.16), (0.694, 0.453, 0.2), (0.76, 0.487, 0.218), (0.91, 0.509, 0.23), (1.2, 0.513, 0.233), (1.43, 0.49, 0.225), (1.61, 0.448, 0.21), (1.65, 0.422, 0.2)]
        self.casing = profile(sections, [WHITE] * (len(sections) - 1), 0.38)
        self.wrist = along([(1.61, 0.31), (1.69, 0.347), (1.72, 0.35), (1.97, 0.35), (1.984, 0.361), (2.007, 0.356), (2.022, 0.348), (2.315, 0.35), (2.34, 0.347)], [[46, 47, 45], [116, 118, 113], SILVER, [173, 168, 160], [222, 218, 207], [162, 161, 154], SILVER, SILVER])
        self.cap = along([(2.3, 0.337), (2.33, 0.369), (2.38, 0.375), (2.88, 0.375), (3.01, 0.35), (3.075, 0.28), (3.1, 0.17)], [WHITE] * 6)
        self.coupler = along([(0, 0.065), (0.11, 0.062), (0.13, 0.056), (0.18, 0.054)], [[225, 230, 225], [117, 119, 112], [240, 243, 238]])
        self.hinge = along([(-0.04, 0.18), (0.04, 0.28), (0.16, 0.36), (0.34, 0.39), (0.61, 0.39), (0.65, 0.365), (0.675, 0.365), (0.69, 0.382), (0.87, 0.38), (0.98, 0.3), (1.04, 0.18)], [WHITE] * 5 + [[150, 153, 148]] + [WHITE] * 4)
        self.hinge.v[:, :2] *= 0.875
        self.hinge.v[:, 2] *= 1.11
        self.cable = along([(0, 0.016), (1, 0.016)], [[75, 79, 74]])
        self.forearm = along([(-0.34, 0.08), (-0.3, 0.19), (-0.22, 0.296), (-0.12, 0.35), (0.02, 0.37), (0.28, 0.362), (0.62, 0.32), (1.1, 0.3), (1.9, 0.31), (2.9, 0.35)], [WHITE] * 9)

        self.forearm.v[:, :2] *= 0.842
        self.forearm.v[:, 0] -= 0.176 * (1 - np.exp(-np.maximum(0.0, self.forearm.v[:, 2]) / 0.45))

    def components(self, block, hand, row):
        centers, rotation = hand
        items = [(self.block, *block, 1)]
        for i, sgn in enumerate([-1, 1]):
            ctr = centers[i]
            r = rotation[i]
            items.append((self.pad, ctr, r, 2 + i))
            items.append((self.strip, ctr + r @ [sgn * 0.002, -PAD_DEPTH / 2 - 0.004, -0.012], r, 4 + i))
            loc = ctr + r @ [sgn * 0.034, 0, PAD_HEIGHT / 2 - 0.015]
            items.append((self.knuckle, loc, r, 6 + i))
            items.append((self.bolt, loc + r @ [sgn * 0.062, -0.128, 0.086], r @ basis([0, -1, 0]), 8 + i))
        r = rotation[2]
        tool = centers[2] - r @ [0, 0, 0.86]
        base = tool + r @ [0.018, 0.05, 0]
        items.append((self.casing, base, r, 10))
        for j, sign in enumerate([-1, 1]):
            pin = base + r @ [sign * 0.418, -0.197, 0.6]
            items.append((self.bolt, pin, r @ basis([0, -1, 0]), 27 + j))
        items.append((self.sole, base, r, 11))
        wbase = tool + r @ [0.006, 0.1, 0]
        items.extend([(self.wrist, wbase, r, 12), (self.cap, wbase, r, 13)])
        items.append((self.coupler, wbase + r @ [-0.333, -0.07, 1.91], r @ basis([-0.995, -0.08, 0.02]), 26))
        # Short transverse wrist link. Its horizontal swivel follows the
        # bearing to the robot base, with a small lateral wrist offset.
        az = -0.767 + 1.276 * np.arctan2(-row[1], row[0])
        axis = norm(r @ np.array([-np.cos(az), np.sin(az), -0.099]))
        joint = wbase + r @ [0.035, 0, 2.888]
        items.append((self.hinge, joint, basis(axis), 14))
        end = joint + axis * 1.066 + [0, 0.3, -0.193]
        up = norm(np.array([-0.796 + 0.138 * (row[0] - 3.5), 1.0, 1.0]))
        items.append((self.forearm, end, basis(up), 15))
        # Cable behind the hand, visible at the outside of the white shell.
        a = base + r @ [-0.39, 0.06, 1.19]
        b = base + r @ [-0.65, 0.08, 0.99]
        axis = b - a
        items.append((self.cable, a, basis(axis) @ np.diag([1, 1, np.linalg.norm(axis)]), 16))
        return items
