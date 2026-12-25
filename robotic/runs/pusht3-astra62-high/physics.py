import ctypes
from pathlib import Path

import numpy as np

_double_array = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
_solve = ctypes.CDLL(str(Path(__file__).with_name('contact.so'))).simulate
_solve.argtypes = [ctypes.c_int, _double_array, _double_array, _double_array, _double_array,
                   ctypes.c_int, _double_array]
_solve.restype = None


def simulate(start, tip, time, dimensions, material, steps=24):
    poses = np.empty((len(time), 3))
    poses[0] = start
    inputs = [np.ascontiguousarray(a, dtype=np.float64) for a in (tip, time, dimensions, material)]
    _solve(len(time), *inputs, steps, poses)
    return poses
