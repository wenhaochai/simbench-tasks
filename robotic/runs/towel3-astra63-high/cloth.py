"""Set the mesh resolution, finger dimensions and uniform material parameters."""
import ctypes as ct
from pathlib import Path
import numpy as np
from scene import camera, initial, fingers


def simulate(mask, arms, spacing=10.5, height=6., tip=14, width=51, pad=24,
             thick=13, sub=32, iters=9, diam=.92, stretch=.035, shear=.6,
             bend=.045, drag=5., mu=.45, selfmu=.56, rubber=2.35, radius=6.,
             soft=.25, tilt=.3, offset=-10., stop=.5):
    boxes = np.ascontiguousarray(fingers(arms, tip, width, thick, pad, tilt, offset, stop), 'f')
    p = initial(mask, camera, spacing, height)
    ny, nx = p.shape[:2]
    out = np.empty((len(boxes), ny, nx, 3), 'f')
    out[0] = p
    params = np.array([sub, iters, height, spacing*diam, stretch, shear, bend,
                       drag, mu, selfmu, rubber, radius, soft], 'f')
    lib = ct.CDLL(str(Path(__file__).with_name('physics.so').absolute()))
    lib.simulate.restype = None
    ptrs = [a.ctypes.data_as(ct.c_void_p) for a in (out, boxes, params)]
    lib.simulate(len(out), nx, ny, *ptrs)
    return out, boxes
