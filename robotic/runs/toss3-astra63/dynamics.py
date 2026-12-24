import numpy as np
from pathlib import Path
import ctypes as ct
from scene import KIN, trajectory, arm

# Normal spring k/m, dashpot c/m, friction coefficient, patch rolling & torsion radii (mm)
PHYS = dict(ground_k=48820.,ground_c=9.89,ground_mu=.1245,ground_roll=.04,ground_spin=.1,
            pad_k=62670.,pad_c=174.,pad_mu=.179,pad_roll=1.28,pad_spin=2.,
            iterations=7,black_inv_mass=1.77,inertia=1.527)
STEPS = 44
native = ct.CDLL(str(Path(__file__).with_name('mechanics.so').resolve())).integrate
ptr = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
native.argtypes = [ct.c_int,ct.c_int,ct.c_double,ct.c_int,ct.c_int] + [ptr]*6
native.restype = None


def run(start,sizes,links,halfsize,phys=PHYS,steps=STEPS,dt=None):
    nframes = (len(links)-1)//steps + 1
    state = np.empty((nframes,len(start),6,3),np.float64)
    params = np.array([phys[key] for key in PHYS],np.float64)
    native(nframes,steps,dt or 1/(30*steps),len(start),links.shape[1],
           *[np.ascontiguousarray(x,np.float64) for x in [start,sizes,links,halfsize]],params,state)
    return state


def simulate(record,start,sizes,k=KIN,phys=PHYS,steps=STEPS,retain_substeps=False):
    joints = trajectory(record, steps, k)
    links,halfsize = arm(joints,k)
    t = record['t']
    dt = (t[-1]-t[0])/max(1,len(joints)-1)
    # The same integration in both modes. For finite shutter times keep the
    # intermediate poses too; this changes only the output stride.
    stride = 1 if retain_substeps else steps
    result = run(start,sizes,links,halfsize,phys,stride,dt)
    return result,joints[::stride]
