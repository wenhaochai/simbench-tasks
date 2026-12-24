"""Interface to the one-body contact integrator in physics.cpp."""
import ctypes as c
from pathlib import Path
import numpy as np
from scene import Z, rot
from calibration import DIM, FLOOR, PAD, TABLE, INERTIA, STEPS

lib = c.CDLL(str(Path(__file__).resolve().with_name('physics.so')))
lib.simulate.argtypes = [c.c_int, c.c_int, c.c_int, c.c_double] + [c.c_void_p] * 4
lib.simulate.restype = None


def simulate(initial, contact, report=False):
    """Integrate exactly once. The optional diagnostic is contact load per node,
    averaged over a frame in multiples of the weight of the carton.
    """
    param = np.r_[DIM, FLOOR, INERTIA, PAD, TABLE].astype('f8')
    contact = np.require(contact, dtype='f8', requirements=['C'])
    frames, count, fields = contact.shape
    assert fields == 8 and param.size == 23 and frames > 0
    # One row is center, three column vectors of body orientation, linear
    # velocity and angular velocity. The initial velocities are both zero.
    state = np.zeros((frames, 18), np.float64)
    state[0, :3] = initial[0]
    state[0, 3:12] = rot(Z, initial[1]).T.ravel()
    forces = np.zeros((frames, count)) if report else None
    lib.simulate(frames, count, STEPS, .1, contact.ctypes.data, state.ctypes.data,
                 param.ctypes.data, forces.ctypes.data if report else None)
    orientation = state[:, 3:12].reshape(-1, 3, 3).transpose(0, 2, 1)
    return state[:, :3], orientation, state[:, 12:], forces
