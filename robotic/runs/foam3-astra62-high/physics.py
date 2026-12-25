"""Robot forward kinematics and the continuous pose drive supplied to MuJoCo."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from scene import ROOT, CAL, RIGHT


FLOOR_REF = -.035
DIM_REF = np.array([.3262, .3171, .12372])


def dimensions(floor):
    # The photo fixes angular size. Set metric scale at the common table height.
    return DIM_REF * ((CAL[7] - floor) / (CAL[7] - FLOOR_REF))


def arm_frames(data):
    with np.load(ROOT / 'kinematics.npz') as model:
        coords, reference, axes = (model[k] for k in ('coords', 'ref', 'a'))
    frames = []
    for side in ('left', 'right'):
        joints = data['joints_' + side]
        count = len(joints)
        rotation = np.broadcast_to(np.eye(3), (count, 3, 3))
        origin = np.broadcast_to(coords[0], (count, 3))
        origins = [origin]
        rotations = []
        for i, offset in enumerate(np.diff(coords, axis=0)):
            relative = (joints[:, i:i+1] - reference[i]) * axes[i]
            rotation = rotation @ Rotation.from_rotvec(relative).as_matrix()
            origin = origin + rotation @ offset
            origins.append(origin)
            rotations.append(rotation)
        links = [(data['hand_' + side], data['hand_rot_' + side]),
                 (origins[2], rotations[2]), (origins[1], rotations[1]),
                 (origins[3], rotations[3])]
        if side == 'right':
            links = [(p @ RIGHT.T + CAL[11:14], RIGHT @ r) for p, r in links]
        frames.append(links)
    return frames


def sample_frame(times, sample, p, r):
    if len(times) == 1:
        return (np.broadcast_to(p[0], (len(sample), 3)),
                Rotation.from_matrix(np.repeat(r[:1], len(sample), axis=0)))
    positions = np.stack([np.interp(sample, times, column) for column in p.T], axis=1)
    rotations = Slerp(times, Rotation.from_matrix(r))(np.clip(sample, times[0], times[-1]))
    return positions, rotations


def drives(data, frames, config):
    times = np.asarray(data['t']) - data['t'][0]
    step = config['step']
    frame_indices = np.rint(times / step).astype(int)
    ticks = np.arange(frame_indices[-1] + 2) * step - config['delay']
    positions, velocities = [], []
    for j, side in enumerate(('left', 'right')):
        for link, (p, r) in enumerate(frames[j]):
            position, rotation = sample_frame(times, ticks, p, r)
            positions.extend([position, rotation.as_quat()[:, [3, 0, 1, 2]]])
            angular = (rotation[:-1].inv() * rotation[1:]).as_rotvec() / step
            velocities.extend([np.diff(position, axis=0) / step, angular])
            if link == 0:
                gap = np.maximum(0, np.interp(ticks, times, data['gripper_' + side]))[:, None] * .5
                for sign in (-1, 1):
                    positions.append(sign * gap)
                    velocities.append(sign * np.diff(gap, axis=0) / step)
    return (frame_indices, np.ascontiguousarray(np.hstack(positions)),
            np.ascontiguousarray(np.hstack(velocities)))
