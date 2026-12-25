import ctypes
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from scene import mounting

ROOT = Path(__file__).resolve().parent
native = ctypes.CDLL(str(ROOT / 'native.so'))
native.dynamics.restype = None
native.draw.restype = None


def address(array):
    return ctypes.c_void_p(array.ctypes.data)


class Arm:
    def __init__(self, robot, name):
        with np.load(ROOT / (name + '.npz')) as fit:
            self.pt = fit['point']
            self.scale = float(fit['scale'])
            basis = fit['s']
            wrist = Rotation.from_rotvec(robot['hand_rot_' + name]).as_matrix()
            self.R = basis @ wrist
            self.T = self.scale * (robot['hand_' + name] @ basis.T + self.R @ fit['offset']) + fit['tr']
        self.side = 1 if name == 'left' else -1
        self.g = np.clip(robot['gripper_' + name] / 1000., 0, 1)
        self.q = robot['joints_' + name]
        with np.load(ROOT / (name + '_links.npz')) as data:
            self.links = dict(data)
        with np.load(ROOT / (name + '_axis.npz')) as kin:
            axes, centers, neutral = kin['axis'], kin['center'], kin['q0']
        # Undo each downstream wrist joint to place the adjacent rigid links.
        r = np.broadcast_to(np.eye(3), self.R.shape)
        t = np.zeros_like(self.T)
        self.link_transforms = {}
        for j in (6, 5):
            rot = Rotation.from_rotvec((neutral[j] - self.q[:, j:j+1]) * axes[j]).as_matrix()
            shift = centers[j] - rot @ centers[j]
            t = t + np.einsum('nij,nj->ni', r, shift)
            r = r @ rot
            self.link_transforms[j] = (r, t)

    def world(self, points, i):
        return (points @ self.R[i].T) * self.scale + self.T[i]

    def hand_asset(self):
        with np.load(ROOT / 'hand.npz') as data:
            v = data['v'].astype('float64')
            faces, groups = data['f'], data['g']
            normal, color = data['n'], data['c'].astype('float32')
            sign = np.sign(v[:, 0] - float(data['mid']))
        weight = np.where(groups == 1, np.clip((v[:, 2] - .084) / .046, 0, 1), groups == 2)
        if self.side < 0:
            v[:, 1] *= -1
            normal[:, 1] *= -1
            mix = np.clip((-v[:, 1] - .025) / .065, 0, 1)[:, None]
            v += mix * [.006, .009, .008] + (1-mix) * [.001, 0, -.002]
            color = np.minimum(color * [.99, 1., 1.045], 255)
        led = (color[:, 1] > 180) & (color[:, 1] - color[:, 2] > 80)
        color[led] = [172, 253, 70] if self.side > 0 else [249, 205, 47]
        normal[led] = 0
        return v, faces, color, normal, weight, sign, groups

    def colliders(self):
        # Surface samples on the two fingertip pads and inscribed spheres in
        # the palm, sensor bracket, wrist cuff, rotary joint and forearm.
        v, _, _, _, _, sign, group = self.hand_asset()
        rows, radii, weights, signs = [], [], [], []
        directions = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1)
                               for z in (-1, 0, 1) if x or y or z])
        for side in (-1, 1):
            pad = v[(group == 2) & (sign == side)]
            center = (pad.max(0) + pad.min(0)) * .5
            samples = pad[np.unique((pad @ directions.T).argmax(0))]
            delta = center - samples
            samples += .0012 * delta / np.linalg.norm(delta, axis=1, keepdims=True).clip(.0012)
            rows.extend(samples)
            radii.extend([.001] * len(samples))
            weights.extend([1] * len(samples))
            signs.extend([side] * len(samples))
        for x, y, z, r in [(0, 0, .09, .017), (0, 0, .052, .021), (0, 0, -.033, .024),
                           (.001, self.side*.115, -.012, .012), (.001, self.side*.072, -.035, .014)]:
            rows.append([x, y, z])
            radii.append(r)
            weights.append(0)
            signs.append(0)
        local = np.broadcast_to(rows, (len(self.g), len(rows), 3)).copy()
        closing = (1-self.g[:, None]) * weights
        local[:, :, 0] -= .0338 * closing * signs
        local[:, :, 2] += -.005 * closing + .0025 * np.sin(np.pi*self.g[:, None]) * weights
        bodies = [local]
        for j, (rot, shift) in self.link_transforms.items():
            mask = self.links['level'] == j
            bodies.append(self.links['collider'][mask] @ rot.transpose(0, 2, 1) + shift[:, None, :])
            radii.extend(self.links['radius'][mask])
        local = np.concatenate(bodies, axis=1)
        positions = local @ self.R.transpose(0, 2, 1) * self.scale + self.T[:, None, :]
        return positions, np.array(radii) * self.scale


def physics_data(arms, t, p, pose):
    parts = [arm.colliders() for arm in arms]
    rotation, shift = mounting(pose)
    positions = (np.concatenate([x for x, _ in parts], axis=1) - shift) @ rotation
    radii = np.concatenate([r for _, r in parts])
    with np.load(ROOT / 'panel.npz') as asset:
        v, f, planes, pivot = asset['v'], asset['f'], asset['plane'], asset['pivot']
    pairs = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edge = np.unique(np.sort(pairs, axis=1), axis=0)
    start = v[edge[:, 0]]
    direction = v[edge[:, 1]] - start
    edges = np.c_[start, direction, 1 / np.sum(direction**2, axis=1)]
    gravity = np.array([0., 0., -9.81 * 2.91]) @ rotation
    geometry = np.r_[p[:3], pivot[:2], 1.207, gravity[:2]]
    return [np.ascontiguousarray(a, dtype='float64') for a in (t, positions, radii, geometry, planes, edges)]


DEFAULT = np.array([741., .0504, 1.206, .178, .019, .822, .001])


def solve(data, params=DEFAULT):
    t, x, r, geometry, planes, edges = data
    out = np.zeros((len(t), 2))
    params = np.ascontiguousarray(params, dtype='float64')
    native.dynamics(len(t), len(r), address(t), address(x), address(r), address(geometry),
                    len(planes), address(planes), len(edges), address(edges), address(params), address(out))
    return out


def integrate(arms, t, p, pose):
    return solve(physics_data(arms, t, p, pose))


class Raster:
    def __init__(self, cam, im=None):
        self.cam = cam
        self.im = im if im is not None else np.empty((480, 640, 3), 'uint8')
        self.color = im is not None
        self.z = np.zeros(self.im.shape[:2], 'float32')
        self.ids = np.zeros(self.im.shape[:2], 'uint8')

    def mesh(self, pos, faces, attr, label, tex=None):
        v = np.c_[self.cam.proj(pos), pos @ self.cam.R[2] + self.cam.T[2]].astype('float32')
        faces = np.ascontiguousarray(faces, 'int32')
        attr = np.ascontiguousarray(attr, 'float32')
        mode = (2 if tex is not None else 1) if self.color else 0
        tex = self.im if tex is None else tex
        native.draw(*self.im.shape[:2], address(self.im), address(self.z), address(self.ids), address(v),
                    address(faces), len(faces), address(attr), address(tex), *tex.shape[:2], mode, label)
