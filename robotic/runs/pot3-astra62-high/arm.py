import numpy as np
from scipy.spatial.transform import Rotation
from graphics import lathe, tube, Mesh, photograph
from geometry import CAM, unit
from dynamics import JAW_YAW, JAW_WIDTH, TIP_Z, PAD_LEAN

class Arm:

    def __init__(self, first, q):
        self.align = Rotation.from_euler('z', JAW_YAW).as_matrix()
        initial_rotation = Rotation.from_quat(q[10:14], scalar_first=True).as_matrix() @ self.align.T
        ivory = np.array([234, 228, 221])
        steel = np.array([146, 147, 144])
        black = np.array([49, 47, 44])
        # The shell is wider at the finger slides. Its shaft leans back along the wrist axis.

        def profile(z, rx, ry, power):
            return [0.08 * z, -0.4 * z, z, rx, ry, power]

        def shell(rows, cols):
            m = lathe([profile(*r) for r in rows], cols, n=64)
            x, y, z = np.moveaxis(m.xyz, -1, 0)
            z += 0.38 * (y + 0.4 * z) - 0.075 * (x - 0.08 * z)
            return m
        # Front plane measured from the six case fasteners. The rounded corners
        # transition into the narrow rear of the housing.
        case_rows = [
            (0.66, 0.416, 0.215),
            (0.7, 0.505, 0.25),
            (0.755, 0.53, 0.278),
            (0.8, 0.538, 0.285),
            (0.92, 0.535, 0.288),
            (1.1, 0.52, 0.295),
            (1.3, 0.499, 0.303),
            (1.51, 0.469, 0.309),
            (1.65, 0.426, 0.311),
            (1.735, 0.354, 0.308),
        ]
        case_profile = [[0.024 + 0.015 * z, 0, z, rx, ry, 0.54] for z, rx, ry in case_rows]
        body = lathe(case_profile, [black, black, ivory * 0.83] + [ivory] * 6, n=64)
        x, y, z = np.moveaxis(body.xyz, -1, 0)
        depth = np.interp(z, [a[0] for a in case_rows], [a[2] for a in case_rows])
        z += 0.33 * y - 0.048 * x
        y += depth - 0.1055 - 0.4525 * z - 0.1508 * x
        body = photograph(body, q[7:10], np.min(first, axis=2) > 130, first, initial_rotation)
        # Small fasteners in the front of the jaw housing.
        bolts = []
        for pt in [
            [-0.295, -0.676, 1.386],
            [0.423, -0.807, 1.413],
            [-0.376, -0.605, 1.203],
            [0.502, -0.75, 1.236],
            [-0.407, -0.434, 0.862],
            [0.462, -0.57, 0.888],
        ]:
            c = np.array(pt) - [0, 0.026, 0]
            a = np.arange(12) * np.pi / 6
            points = c + np.stack([0.024 * np.cos(a), np.zeros(12), 0.024 * np.sin(a)], 1)
            bolts.append(Mesh(np.stack([points, np.roll(points, 1, axis=0), np.tile(c, (12, 1))], 1), [101, 102, 99], 2))
        collar = shell(
            [
                (1.585, 0.335, 0.31, 1),
                (1.613, 0.355, 0.328, 1),
                (1.64, 0.357, 0.333, 1),
                (1.65, 0.355, 0.331, 1),
                (1.91, 0.355, 0.329, 1),
                (1.93, 0.357, 0.33, 1),
                (1.95, 0.355, 0.33, 1),
                (2.14, 0.34, 0.32, 1),
                (2.18, 0.334, 0.32, 1),
            ],
            [black, black, steel * 0.8, steel, steel * 0.91, steel * 1.14, steel, steel * 1.08],
        )
        cap = shell(
            [
                (2.155, 0.34, 0.32, 1),
                (2.2, 0.363, 0.344, 1),
                (2.34, 0.381, 0.363, 1),
                (2.8, 0.386, 0.37, 1),
                (2.93, 0.35, 0.345, 1),
                (3.04, 0.24, 0.24, 1),
                (3.085, 0.04, 0.04, 1),
            ],
            [ivory * 0.83, ivory, ivory, ivory, ivory, ivory * 0.95],
        )
        collar.xyz[:, :, 2] += 0.13
        collar.xyz[:, :, 0] -= 0.042
        collar.xyz[:, :, 1] -= 0.048
        cap.xyz[:, :, 2] += 0.17
        cap.xyz[:, :, 0] -= 0.05
        cap.xyz[:, :, 1] -= 0.063
        # Workshop lighting leaves a narrow highlight and two machining lines on the silver collar.
        mid = collar.xyz.mean(1)
        az = np.arctan2(mid[:, 1] + 0.4 * mid[:, 2], mid[:, 0] - 0.08 * mid[:, 2])
        spec = 47 * np.maximum(0, np.cos(az + 1.64)) ** 3 + 10 * np.sin(az * 2 + 0.6)
        collar.color[:] = np.clip(collar.color.astype(float) * 0.93 + spec[:, None], 0, 255)
        mount = tube(
            [[-0.18, -0.78, 2.0], [-0.28, -0.78, 2.0], [-0.34, -0.78, 2.0]],
            [0.077, 0.079, 0.06],
            [[127, 129, 128], [145, 147, 145]],
            2,
        )
        cartridge = lathe(
            [
                [0.0, -0.15, 0.53, 0.3, 0.13, 0.32],
                [0.0, -0.16, 0.56, 0.34, 0.15, 0.32],
                [0.0, -0.18, 0.66, 0.34, 0.15, 0.32],
                [0.0, -0.18, 0.7, 0.29, 0.145, 0.32],
            ],
            [black * 1.16, black * 1.24, black * 0.92],
        )
        self.palm = Mesh.merge(body, collar, cap, mount, cartridge, *bolts)
        self.fingers = []
        for side in [-1, 1]:
            rows = []
            for z, rx, ry in [
                (0, 0.018, 0.043),
                (0.038, 0.048, 0.079),
                (0.095, 0.063, JAW_WIDTH),
                (0.31, 0.062, JAW_WIDTH),
                (0.37, 0.047, 0.08),
                (0.54, 0.045, 0.082),
                (0.67, 0.059, 0.09),
            ]:
                rows.append([side * 0.009, PAD_LEAN * z, z, rx, ry, 0.62])
            self.fingers.append(lathe(rows, [[48, 45, 41], [50, 49, 45], [53, 50, 46], [52, 50, 46], [55, 52, 48], [56, 53, 49]]))

    def meshes(self, q):
        pos = q[7:10]
        frot = Rotation.from_quat(q[10:14], scalar_first=True).as_matrix()
        rot = frot @ self.align.T
        fingers = [m.at(pos + frot @ np.array([side * sep, 0, 0]), frot) for m, side, sep in zip(self.fingers, [-1, 1], q[14:])]
        # Draw the proximal links in a shoulder-elbow-wrist plane; the base lies to the left of the kitchen.
        wrist = pos + rot @ np.array([0.21, -1.12, 2.84])
        shoulder = np.array([-3.1, -0.65, 6.05])
        toward = unit((shoulder - wrist) * [1, 1, 0])
        up = np.array([0.0, 0.0, 1.0])
        elbow = wrist + toward * (0.79 + 0.048 * pos[0]) - 0.33 * up
        direction = unit(shoulder - elbow + 3.8 * up)
        # A domed elbow at the end of the long white link and an offset wrist yoke.
        axial = np.array([-0.4, -0.386, -0.35, -0.29, -0.22, -0.13, 0.0, 0.24, 0.57, 1.2, 2.2, 3.6, 6.1])
        r = [0.025, 0.12, 0.22, 0.29, 0.35, 0.393, 0.416, 0.421, 0.435, 0.441, 0.423, 0.4, 0.39]
        link = tube(elbow + axial[:, None] * direction, r, [[239, 235, 231]] * (len(r) - 1), 2, 48)
        n = np.cross(link.xyz[:, 2] - link.xyz[:, 0], link.xyz[:, 1] - link.xyz[:, 0])
        n /= np.maximum(1e-09, np.linalg.norm(n, axis=1, keepdims=True))
        shadow = np.maximum(0, -n[:, 2]) ** 1.15
        link.color[:] = np.clip(link.color.astype(float) + 8 - shadow[:, None] * [22, 34, 46], 0, 255)
        yoke = tube(
            [
                elbow,
                elbow - toward * 0.13 + up * 0.16,
                elbow - toward * 0.31 + up * 0.34,
                wrist + toward * 0.28 + up * 0.32,
                wrist + 0.2 * up,
                wrist,
            ],
            [0.24, 0.27, 0.28, 0.275, 0.26, 0.24],
            [[224, 224, 216]] * 5,
            2,
            40,
        )
        return Mesh.merge(self.palm.at(pos, rot), *fingers, link, yoke)
