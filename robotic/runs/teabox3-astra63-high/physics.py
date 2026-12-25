"""Rigid-body solver interface. All length units are mm."""
import ctypes
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

core = ctypes.CDLL(str(Path(__file__).with_name('dynamics.so'))).simulate
core.restype = None
core.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double] + [ctypes.c_void_p] * 4

# One shared calibration for all inputs. Order matches dynamics.cpp.
params = np.array([
    0.44792, 0.1805,                              # cabinet and bin mass in kg
    61.406876, 46.955401, 38.383431,              # center of mass offsets
    0.295035, 15.793783, 2.791461, 60.86587,      # table friction, hinge damping, drag, stop
    0.902138, 329.501445, 10.0,                   # tab friction, contact stiffness, radius
    25.627218, 851.879325,                        # tab bending and tension
    6.430711, 0.044542, 604.402096,               # pad radius, taper, stiffness on wood
    27.362261, 13.91944,                          # tab extension and drop at rest
    -4.717428, -1.974953, 2.488268,               # tool offset
    66.926631, 7.219512, 45.0,                    # rubbing torque, support inset, half span
    41.52583, 0.067597,                           # axial sensitivity, creep speed
])


def drive(arm, sub=100):
    """Sample the tip, tangent and outward normal of each pad at solver rate."""
    _, _, _, _, _, D, V, _, J, _, K, D2, V2 = arm
    q = np.stack([J - 5*V, D, -V, K - 5*V2, D2, V2], axis=1)
    if len(q) < 2:
        return q
    times = np.arange((len(q)-1)*sub+1) / sub
    return CubicSpline(np.arange(len(q)), q)(times)


def run(pose, arm, par=params):
    """Return one Sample (math3.h) per video frame, including the initial state."""
    a = np.ascontiguousarray(pose, dtype=np.float64)
    par = np.ascontiguousarray(par, dtype=np.float64)
    if a.shape != (3,) or par.shape != (27,):
        raise ValueError('Expected a table pose and 27 physical parameters')
    n = len(arm[0])
    sub = 100
    g = np.ascontiguousarray(drive(arm, sub), dtype=np.float64)
    out = np.empty((n, 23))
    core(n, sub, .1/sub, a.ctypes.data, g.ctypes.data, par.ctypes.data, out.ctypes.data)
    return out
