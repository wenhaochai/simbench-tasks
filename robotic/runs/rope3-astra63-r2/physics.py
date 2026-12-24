"""Interface to the discrete cord and contact dynamics solver."""
import ctypes as ct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

# Fitted properties. In g, mm, s, spring constants have units g/s^2.
PROPS = dict(spacing=6.4, stretch=2488220., stretch_time=.00172688, bend=147137.,
             bend_time=.0022665, knot_bend=.559778, nut_mass=2.03656,
             knot_mass=.503417, link_mass=.147825, friction=.626148,
             nut_friction=.240046, jaw_mu=.618874, pad=179140., pad_time=.0028,
             width=9.09043, pad_radius=.63727, bore_mu=.575488, stop=11.6,
             nut_radius=11.35, knot_radius=7.15782, cord_radius=3.27375,
             tail_radius=5.8)
N = 30
KNOTS = (2,7,23,28)
_solver = None


def library():
    global _solver
    if _solver is None:
        src = Path(__file__).resolve().with_name('cord.cpp')
        with TemporaryDirectory() as tmp:
            obj = Path(tmp)/'cord.so'
            subprocess.run(['g++','-std=c++17','-fPIC','-shared','-O3','-ffp-contract=off',
                            str(src),str(src.with_name('paint.cpp')),'-o',str(obj)],check=True)
            _solver = ct.CDLL(str(obj))
        ptr = np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
        _solver.run.argtypes = [ct.c_int]*3 + [ptr]*3 + [ct.c_double] + [ptr]*3
        _solver.run.restype = None
    return _solver


def integrate(t, poses, start, s, props=PROPS, steps=115, iters=9):
    pos = np.empty((len(t), N+2, 3))
    sliding = np.empty(len(t))
    def buf(a):
        return np.ascontiguousarray(a, dtype=np.float64)
    assert poses.shape==(len(t), 8, 3) and start.shape==(N+2, 3)
    library().run(len(t),steps,iters,buf(t),buf(poses),buf(start),s,
              buf([props[key] for key in PROPS]),pos,sliding)
    return pos, sliding
