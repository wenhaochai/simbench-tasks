import ctypes as ct
import os, subprocess, tempfile
import numpy as np
from pathlib import Path

# Material constants and contact dimensions. Geometry here is specified in
# mm, angles in degrees, other parameters in SI (kg, N, m, s, rad).
values=dict(
    loop_x=23.13,loop_drop=13.02,pad_half=4.7,loop_radius=7.94,pad_lead=5.94,pad_width=12.,
    grip_mu=1.12,flare=.153,grip_k=1328.,grip_d=3.2,wood_radius=5.,wood_k=900.,
    body_mass=.50,bin_mass=.14,loop_mass=.004,body_cg=45.55,bin_cgx=33.18,bin_cgz=20.53,
    lax_length=23.86,pull_k=1250.,pull_d=3.,bend_k=40.72,bend_d=.45,
    asym=.0346,table_k=4400.,table_d=24.,table_mu=.266,
    catch=.135,catch_width=3.67,hinge_d=.00774,hinge_mu=.0012,rock_d=.0668,dt=.000625,
    support=42.,load_shift=1.048,open_catch=.024,relax=7.36,recovery=.61,deflect=.426)


def _load():
    # core.so is built directly from the included C++ sources with the flags
    # below. Rebuild in scratch if the native library is missing or incompatible.
    src=Path(__file__).resolve().with_name('dynamics.cpp')
    try:
        return ct.CDLL(str(src.with_name('core.so')))
    except OSError:
        with tempfile.TemporaryDirectory() as loc:
            path=os.path.join(loc,'core.so')
            subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared','-Wl,-z,relro,-z,now',
                            '-o',path,str(src),str(src.with_name('raster.cpp'))],check=True)
            return ct.CDLL(path)


lib=_load()
ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib.run.argtypes=[ct.c_int]+[ptr]*5
lib.run.restype=None


def simulate(t,robot,start,**kwargs):
    n=len(t)
    result=np.zeros((n,13))
    p=values.copy();p.update(kwargs)
    assert p.keys()==values.keys()
    t=np.ascontiguousarray(t,dtype=np.float64)
    robot=np.ascontiguousarray(robot[:,:8],dtype=np.float64)
    start=np.ascontiguousarray(start,dtype=np.float64)
    lib.run(n,t,robot,start,np.array(list(p.values()),dtype=np.float64),result)
    return result
