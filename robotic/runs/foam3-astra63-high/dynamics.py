"""Build the two kinematic arms and integrate a single free body."""
import ctypes
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation
from scene import kinematics, SIZE

lib = ctypes.CDLL(str(Path(__file__).with_name('physics.so')))
array = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
lib.run.argtypes = [ctypes.c_int, ctypes.c_int] + [array] * 6
lib.run.restype = None

# Contact law and mass properties. See Material in physics.cpp. Forces are
# divided by the foam mass so stiffness has units of inverse seconds squared.
MATERIAL = np.array([
    17159.04, 34.39516, 1.139497, 0.8733379,  # stiffness, damping, pad and table friction
    1.819924, 3.652285,                     # tangential stiffness ratio and damping
    -0.008651482, 1.391612,                 # centre of mass height offset, inertia factor
    1/600, 21800, 135,                      # maximum timestep, table stiffness and damping
    0.9110774, 0.3491167, 2.355181,         # deflection, longitudinal and right friction ratios
    128.5712, 0.007077814, 0.03894153,      # yield, edge rounding, depth for shear limiting
    0.968499, 0.786013, 0.2384129, 0.7155913,  # damping slope, compression set, recovery, sliding
])
BASE_SEPARATION = np.array([.8906651, .005907572, -.002954794])
BASE_YAW = [-.07105687, np.pi + .04688894]
TIME_OFFSET = -.036


def contact_pads(side, tips, orientation, gap):
    """Positions, radii and load weights of the spheres on one arm."""
    count = len(tips)
    rotation = orientation.transpose(0, 2, 1)
    stiffness = [1., .3145579][side]
    radius = .01658522
    # A row of contact patches on each tapered finger. The two rows carry
    # equal fractions of the load, including when the jaws are closed.
    pads = np.array([
        [.005613118 - radius, 0, 0, radius, 1.],
        [-.029, 0, 0, radius * 1.25, .65 * 1.075524],
        [-.050, 0, 0, .022, .7 * 2.113858],
    ])
    pads[:, 0] -= side * .01477792
    for sign in [-1, 1]:
        local = np.broadcast_to(pads[:, :3], (count, 3, 3)).copy()
        local[:, :, 1] += gap[:, None] * (sign * .5)
        spheres = np.empty((count, 3, 5))
        spheres[:, :, :3] = tips[:, None] + local @ rotation
        spheres[:, :, 3:] = pads[:, 3:]
        spheres[:, :, 4] *= .5 * stiffness
        yield spheres

    # Gripper carrier, camera housings and wrist.
    carrier, camera = .1998712, .1926908
    mount = np.array([
        [-.08, 0, 0, .02624, carrier],
        [-.08, .072, 0, .01804, camera],
        [-.08, -.072, 0, .01804, camera],
        [-.126, 0, 0, .031, .8 * carrier],
    ])
    points = np.empty((count, 4, 5))
    points[:, :, :3] = tips[:, None] + mount[:, :3] @ rotation
    points[:, :, 3:] = mount[:, 3:]
    points[:, :, 4] *= stiffness
    yield points


def run(data, init):
    t = np.ascontiguousarray(data['t'], dtype=np.float64)
    count = len(t)
    bodies, arms = [], []
    for i, side in enumerate(('left', 'right')):
        base = (i - .5) * BASE_SEPARATION + [0., 0., -.004036074]
        angles = data['joints_' + side]
        gap = np.maximum(0, data['gripper_' + side])
        if count > 1:
            ts = np.clip(t + TIME_OFFSET, t[0], t[-1])
            angles = CubicSpline(t, angles)(ts)
            gap = np.interp(ts, t, gap)
        chain = kinematics(angles, base, BASE_YAW[i])
        arms.append((base, gap, chain))
        bodies.extend(contact_pads(i, chain[4], chain[-1], gap))

    hand = np.ascontiguousarray(np.concatenate(bodies, axis=1))
    out = np.empty((count, 7))
    lib.run(count, hand.shape[1], t, hand, MATERIAL, SIZE,
            np.ascontiguousarray(init, dtype=float), out)
    rotations = Rotation.from_quat(out[:, [4, 5, 6, 3]]).as_matrix()
    return out[:, :3], rotations, arms
