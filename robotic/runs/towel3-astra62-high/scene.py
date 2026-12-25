"""Articulated robot meshes, the harness and fitted surface reflectance."""
from pathlib import Path

import numpy as np
from geometry import TOOL_Y

ROOT = Path(__file__).resolve().parent
LIGHT = np.array([.77, -.615, 1.23])



def norm(vector):
    return vector / np.maximum(1e-12, np.linalg.norm(vector, axis=-1, keepdims=True))


def box(center, half, radius, color):
    center, half = np.asarray(center), np.asarray(half)
    vertices, triangles, colors = [], [], []
    for axis in range(3):
        a, b = (axis + 1) % 3, (axis + 2) % 3
        for sign in (-1, 1):
            us = [-half[a], -half[a] + radius, half[a] - radius, half[a]]
            vs = [-half[b], -half[b] + radius, half[b] - radius, half[b]]
            for j, v in enumerate(vs):
                for i, u in enumerate(us):
                    point = np.zeros(3)
                    point[axis], point[a], point[b] = sign * half[axis], u, v
                    core = np.clip(point, -half + radius, half - radius)
                    normal = norm(point - core)
                    vertices.append(center + core + radius * normal)
                    colors.append(np.asarray(color) * (.83 + normal @ [.055, -.045, .17]))
                    if i and j:
                        k = len(vertices) - 1
                        triangles.extend([[k, k-1, k-5], [k, k-5, k-4]])
    return np.asarray(vertices), np.int32(triangles), np.float32(colors)


def tube(points, radii, color, sides=9):
    line = np.asarray(points)
    tangent = norm(np.gradient(line, axis=0))
    up = np.broadcast_to([0., 0., 1.], tangent.shape).copy()
    up[np.abs(tangent[:, 2]) > .93] = [0, 1, 0]
    u = norm(np.cross(tangent, up))
    v = np.cross(tangent, u)
    angle = np.linspace(0, 2*np.pi, sides, endpoint=False)[:, None]
    normals = u[:, None] * np.cos(angle) + v[:, None] * np.sin(angle)
    vertices = line[:, None] + np.broadcast_to(radii, len(line))[:, None, None] * normals
    rings = np.arange(len(line) * sides).reshape(-1, sides)
    a, b = rings[:-1], np.roll(rings[:-1], -1, axis=1)
    sides_tri = np.stack([a, b, a+sides, b, b+sides, a+sides], axis=-1).reshape(-1, 3)
    cap_tri = [np.column_stack([np.full(sides-2, ring[0]), ring[1:-1], ring[2:]])
               for ring in (rings[0], rings[-1])]
    brightness = .85 + .20 * normals[:, :, 2:3] - .10 * normals[:, :, 1:2]
    return vertices.reshape(-1, 3), np.int32(np.vstack([sides_tri, *cap_tri])), np.float32((color * brightness).reshape(-1, 3))


def join(meshes):
    vertices, triangles, colors = [], [], []
    offset = 0
    for xyz, indices, paint in meshes:
        vertices.append(xyz)
        colors.append(paint)
        triangles.append(indices + offset)
        offset += len(xyz)
    return (np.ascontiguousarray(np.vstack(vertices)),
            np.ascontiguousarray(np.vstack(triangles), np.int32),
            np.ascontiguousarray(np.vstack(colors), np.float32))


class Robot:
    def __init__(self, chains):
        self.chains = chains
        with np.load(ROOT / 'appearance.npz') as material:
            self.cable = material['wrist_cable']
            self.slack = material['slack']
            self.wire = material['arm_cable']
            self.tie = material['retainer']
            self.reflectance = material['reflectance']
        self.parts = [[], []]
        with np.load(ROOT / 'robot_mesh.npz') as mesh:
            for b, parts in enumerate(self.parts):
                for link in range(2, 9):
                    key = f'{b}_{link}_'
                    parts.append((link, mesh[key+'v'], mesh[key+'t'], mesh[key+'c'], mesh[key+'n']))
                bases = [(0, box([-.016, 0, -.014], [.042, .040, .011], .004, [22, 21, 20])),
                         (0, tube([[.013, 0, -.007], [.016, 0, .056]], [.035, .037], [32, 31, 29], 24)),
                         (1, box([.003, 0, -.020], [.035, .040, .042], .008, [32, 31, 29]))]
                parts.extend((l, v, t, c, None) for l, (v, t, c) in bases)
        t = np.linspace(0, 1, 32)
        self.sag = 16 * (t * (1-t))**2
        self.bezier = np.column_stack([(1-t)**3, 3*t*(1-t)**2, 3*t*t*(1-t), t**3])

    def meshes(self, index, shaded=False):
        groups, normals = [], []
        for b, (positions, rotations, openings) in enumerate(self.chains):
            p, r = positions[index], rotations[index]
            for link, v, tri, paint, n in self.parts[b]:
                k = min(link, 6)
                center = p[k]
                if link >= 7:
                    sign = 1 if link == 8 else -1
                    center = center + r[k, :, 1] * (TOOL_Y + sign * .049 * openings[index])
                groups.append((v @ r[k].T + center, tri, paint))
                if shaded:
                    normals.append(np.zeros_like(v) if n is None else n @ r[k].T)
            indices = [6, 6, 3, 3]
            controls = p[indices] + (r[indices] @ self.cable[b, :, :, None])[:, :, 0]
            neutral_length, stiffness, sag = self.slack[b]
            arc_length = np.linalg.norm(np.diff(self.bezier @ controls, axis=0), axis=1).sum()
            ratio = np.clip(1 + stiffness * (neutral_length - arc_length), .55, 1.65)
            controls[1] = controls[0] + ratio * (controls[1] - controls[0])
            controls[2] = controls[3] + ratio * (controls[2] - controls[3])
            curve = self.bezier @ controls
            curve[:, 2] -= sag * self.sag
            endpoint = p[3] + r[3] @ [-.078, 0, .044]
            harness = [tube(np.vstack([curve, endpoint]), .0032, [27, 25, 24])]
            if b == 1:
                indices = [3, 3, 2, 2]
                controls = p[indices] + (r[indices] @ self.wire[:, :, None])[:, :, 0]
                wire = self.bezier @ controls
                wire[:, 2] = np.maximum(wire[:, 2], -.032)
                harness.append(tube(wire, .00235, [32, 30, 29], 8))
                harness.append(tube(self.tie @ r[3].T + p[3], [.0028, .0016], [206, 197, 187], 6))
            groups.extend(harness)
            if shaded:
                normals.extend(np.zeros_like(v) for v, _, _ in harness)
        mesh = join(groups)
        return (*mesh, np.vstack(normals)) if shaded else mesh

    def colors(self, xyz, paint, normals, camera):
        view = norm(camera - xyz)
        key = norm(LIGHT - xyz)
        second = norm(np.array([2.9, -.60, 1.54]) - xyz)
        def cosine(direction):
            return np.maximum(np.sum(normals * direction, axis=1), 0)
        env = np.column_stack([np.ones(len(xyz)), np.maximum(normals[:, 2], 0),
                               np.maximum(-normals[:, 2], 0), cosine(key), cosine(second)])
        gloss = [cosine(norm(view + light)) for light in (key, second)]
        spec = np.column_stack([gloss[0]**9, gloss[0]**58, gloss[1]**9, gloss[1]**58,
                                (1 - np.clip(cosine(view), 0, 1))**3])
        white = paint.mean(axis=1) > 80
        result = paint.copy()
        lit = np.any(normals != 0, axis=1)
        for category, coeff in enumerate(self.reflectance):
            select = (white == category) & lit
            result[select] = paint[select] * (env[select] @ coeff[:5]) / 200 + spec[select] @ coeff[5:]
        # Indicator lights contain a small emissive component.
        led = paint[:, 1] > 1.7 * paint[:, 0]
        result[led] = paint[led] * 1.18
        return np.ascontiguousarray(result.clip(0, 255), np.float32)
