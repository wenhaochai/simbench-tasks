"""Rigid link meshes in their joint frames."""
import numpy as np
from scene import axis, TABLE


def normalized(vector):
    return vector / np.linalg.norm(vector)


def spar(mesh, a, b, width, height, color):
    """Octagonal aluminum extrusion between two bearings."""
    a, b = np.asarray(a), np.asarray(b)
    direction = normalized(b - a)
    side = np.array([0., 1., 0.])
    up = np.cross(direction, side)
    section = np.array([[1, .67], [.74, 1], [-.74, 1], [-1, .67],
                        [-1, -.67], [-.74, -1], [.74, -1], [1, -.67]])
    ring = section[:, :1] * side * width + section[:, 1:] * up * height
    mesh.prism(a + ring, b + ring, color)
    mesh.face((a + ring)[::-1], color)
    for sign in (-1, 1):
        offset = sign * side * (width + .0001)
        mesh.face([a + offset, b + offset, b + offset + .003 * up,
                   a + offset + .003 * up], (66, 66, 65))


def motor(mesh, point, radius, width, direction=(0, 1, 0)):
    center = np.asarray(point)
    direction = np.asarray(direction, float)
    side = np.array([1., 0., 0.])
    up = np.cross(direction, side)
    lo, hi = center - width * direction, center + width * direction
    mesh.tube(lo, hi, radius, (58, 58, 57), n=24)
    for end, sign in ((lo, -1), (hi, 1)):
        tip = end + sign * direction * .003
        mesh.tube(end, tip, radius * .97, (76, 76, 74), n=24)
        mesh.tube(tip, tip + sign * direction * .0012, radius * .70,
                  (51, 53, 52), n=16)
        for phi in np.arange(6) * np.pi / 3:
            pos = tip + radius * .84 * (np.sin(phi) * side + np.cos(phi) * up)
            mesh.tube(pos, pos + sign * direction * .001, .0021,
                      (162, 160, 154), n=6)


class Arm:
    def __init__(self, mesh_type, scene, novel):
        self.scene = scene
        self.parts = []
        identity = np.eye(3)
        def mesh():
            part = mesh_type()
            part.local_lighting = True
            return part
        joints = scene.joints
        yaw = axis(joints[:, 0], 2)
        frames = [yaw @ axis(p, 1) for p in (joints[:, 1], joints[:, 1] - joints[:, 2],
                                              joints[:, 1] - joints[:, 2] - joints[:, 3])]
        shoulder, elbow, wrist, _ = scene.links
        base = mesh()
        if novel:
            base.cube(np.array([0, 0, TABLE + .015]), identity, [.131, .128, .030], (74, 76, 76))
            motor(base, [0, 0, .007], .048, .019, (0, 0, 1))
            base.tube([0, 0, .025], [.012, 0, .089], .032, (73, 73, 70), .029)
        if base.tr:
            self.add(base, np.broadcast_to(identity, yaw.shape), np.zeros_like(shoulder))
        upper = mesh()
        motor(upper, [0, 0, 0], .043, .030)
        spar(upper, [-.027, 0, 0], [-.237, 0, 0], .022, .021, (174, 173, 169))
        self.add(upper, frames[0], shoulder)
        fore = mesh()
        motor(fore, [0, 0, 0], .039, .031)
        spar(fore, [.012, 0, .005], [.225, 0, .055], .0185, .020, (179, 177, 170))
        self.add(fore, frames[1], elbow)
        wrist_part = mesh()
        motor(wrist_part, [0, 0, 0], .032, .025)
        spar(wrist_part, [.016, 0, 0], [.066, 0, 0], .021, .020, (140, 139, 137))
        motor(wrist_part, [.074, 0, 0], .030, .022, (0, 0, 1))
        self.add(wrist_part, frames[2], wrist)
        tool = mesh()
        tool.tube([-.169, 0, 0], [-.100, 0, 0], .028, (54, 55, 52), .026, n=20)
        tool.cube([-.107, 0, .004], identity, [.05, .080, .035], (56, 56, 53))
        for sign in (-1, 1):
            tool.cube([-.093, sign*.041, -.014], identity, [.053, .018, .030], (46, 47, 46))
        tool.cube([-.066, .003, -.031], identity, [.094, .020, .013], (206, 203, 197))
        tool.cube([-.033, .003, -.034], identity, [.029, .027, .012], (204, 202, 197))
        for y in (-.003, .009):
            tool.tube([-.033, y, -.028], [-.033, y, -.025], .0038, (103, 101, 97), n=8)
        self.add(tool, scene.rot, scene.hand)

    def add(self, mesh, rotations, origins):
        vertices, color, _ = mesh.data()
        normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-10)
        self.parts.append((vertices, normals, color, rotations, origins))

    def frame(self, i, light):
        triangles, colors = [], []
        for vertices, normals, base, rotations, origins in self.parts:
            rotation = rotations[i]
            triangles.append(vertices @ rotation.T + origins[i])
            incidence = normals @ (rotation.T @ light)
            value = .54 + .45*np.maximum(-.1, incidence)
            colors.append(np.uint8(base * value[:, None]))
        return np.float32(np.concatenate(triangles)), np.concatenate(colors)
