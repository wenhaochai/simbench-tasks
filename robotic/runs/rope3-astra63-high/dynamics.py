"""Prescribed gripper frames and interface to the CPU contact solver."""
import ctypes
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from scene import fk, motion

lib = ctypes.CDLL(str(Path(__file__).with_name('physics.so')))
array = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
lib.run.argtypes = [ctypes.c_int] * 3 + [array] * 4 + [ctypes.c_int]
lib.run.restype = None

# Fields of the parameter vector in physics.cpp, in order.
material_fields = (
    'ds', 'mk', 'mb', 'bend', 'damping', 'stretch', 'fric', 'beadmu',
    'slide_mu', 'drag', 'gripmu', 'pad', 'width', 'radius', 'roll',
    'kflex', 'preload', 'kinetic',
)
# Remaining calibrated values are in constants.json.
defaults = dict(ds=7.7, stretch=900000., pivot=85., ys=17.,
                offset=(0., 0., 0., 0., 0.), dt=-.53)


def fingers(q, params):
    """Compute the origins and orthonormal axes of the two finger pads."""
    h, O, *_ = fk(q, params['offset'])
    length = params['tip']
    fixed = params['fixed']
    angle = params['angle']
    Y, P = params['ys'], params['pivot']
    alpha = np.deg2rad(params['gain'] * (q[:, 5] - params['zero']))
    frames = np.zeros((len(h), 2, 4, 3))
    for j in (0, 1):
        # Only the second finger rotates about the gripper servo shaft.
        c, s = np.cos(alpha * j), np.sin(alpha * j)
        sign = 1 - 2*j
        u = np.stack([P + c*(length-P) - s*(fixed-Y),
                      Y + s*(length-P) + c*(fixed-Y),
                      np.full_like(c, params['zcenter'])], axis=1)
        frames[:, j, 0] = h + np.einsum('ij,ijk->ik', u, O)
        theta = alpha*j + sign*angle
        c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
        frames[:, j, 1] = c*O[:, 0] + s*O[:, 1]
        frames[:, j, 2] = sign*(c*O[:, 1] - s*O[:, 0])
        frames[:, j, 3] = O[:, 2]
    return frames


def simulate(d, X, s, steps, iters, subframes=False, **kwargs):
    params = {**defaults, **kwargs}
    q = motion(d, params['dt'])
    n = len(q)
    f = fingers(q, params)
    times = np.arange((n-1)*steps+1) / steps
    finger = CubicSpline(np.arange(n), f)(times) if n > 1 else f.copy()

    # Restore orthonormal bases after cubic interpolation of robot samples.
    x, y, z = finger[:, :, 1], finger[:, :, 2], finger[:, :, 3]
    x /= np.linalg.norm(x, axis=2, keepdims=True)
    y -= x * np.sum(y*x, axis=2, keepdims=True)
    y /= np.linalg.norm(y, axis=2, keepdims=True)
    z[:] = np.cross(x, y) * np.array([1, -1])[None, :, None]

    # Store the world-space positions of 27 rope particles and one bead.
    stride = 1 if subframes else steps
    count = (n-1)*steps//stride + 1
    p = np.zeros((count, 28, 3))
    p[0] = X
    slide = np.zeros(count)
    slide[0] = s
    a = np.array([params[k] for k in material_fields], dtype=float)
    lib.run(n, steps, iters, a, np.ascontiguousarray(finger), p, slide, stride)
    if subframes:
        qq = CubicSpline(np.arange(n), q)(times) if n > 1 else q
        return p, slide, finger, qq
    return p, slide, f, q
