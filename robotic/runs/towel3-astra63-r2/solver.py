"""CPU solver interface and material constants."""
import os, ctypes, subprocess, tempfile
import numpy as np
from pathlib import Path
import scene


def library(stem):
    folder=Path(__file__).resolve().parent
    source=folder/(stem+'.cpp')
    local=folder/(stem+'.so')
    if local.exists() and local.stat().st_mtime>=source.stat().st_mtime:
        return ctypes.CDLL(str(local))
    with tempfile.TemporaryDirectory() as t:
        lib=os.path.join(t,stem+'.so')
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared','-ffast-math',str(source),'-o',lib],check=True)
        return ctypes.CDLL(lib)


def run(mask, arms, nx=47, ny=35, steps=52, iters=5, radius=6.7, mu=.54,
        grip=1.75, friction=.84, diameter=11., pad=.455, air=6.5,
        damping=.05, bend=.000041, shear=.25, stretch=.96, sole=1.5, **kw):
    # mu: table; grip: rubber tread; friction: towel-towel; sole: finger ends.
    mesh=scene.rest_mesh(mask,scene.Camera(),nx,ny,radius)
    path=scene.pads(arms,**kw)
    cfg=np.array([steps,iters,radius,mu,grip,friction,diameter,pad,air,damping,bend,shear,stretch,sole],float)
    out=np.empty((len(path),ny,nx,3),float)
    fun=library('cloth').simulate
    arr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    fun.argtypes=[ctypes.c_int]*3+[arr]*4;fun.restype=None
    fun(nx,ny,len(path),mesh,np.ascontiguousarray(path),cfg,out)
    return out,path
