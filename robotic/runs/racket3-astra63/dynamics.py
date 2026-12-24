"""Native contact integration."""
import numpy as np
from ctypes import CDLL, c_int, c_void_p
from pathlib import Path
import subprocess, tempfile

ROOT=Path(__file__).resolve().parent

def getlib(base='mechanics'):
    name=ROOT/(base+'.so')
    if name.exists():
        return CDLL(str(name))
    with tempfile.TemporaryDirectory() as folder:
        name=Path(folder)/(base+'.so')
        subprocess.run(['g++','-fPIC','-O3','-std=c++17','-shared',str(ROOT/(base+'.cpp')),'-o',str(name)],check=True)
        return CDLL(str(name))

lib=getlib()
lib.simulate.argtypes=[c_int]*4+[c_void_p]*5
lib.simulate.restype=None

PARAMS=dict(mr=.080,mb=.008,gripK=2800.,gripD=4.,gripMu=.74,gripT=8.,gripS=280,
            ballK=180,ballD=.85,ballMu=1.25,ballT=1.8,ballS=140,ballRoll=.0003,
            netK=280.,netD=1.,netMu=.56,netT=2.6,netRoll=.00054,
            rimK=750,rimD=1.85,rimMu=.55,
            tableMu=.38,tableK=1800.,tableD=4.,floorMu=.52,floorRoll=.001,
            netZ=0.,sag=.001,ringR=.10845,rail=.0115,ballR=.0272,shaft=.0155,
            com=.065,handle0=.183,handle1=.258,edge=.294,
            indexNet=.04,indexRing=.04,indexFriction=.25,
            halfWidth=.017,bevel=.006,contour=.002)

def simulate(t,b,r,lhand,rhand,params=None,steps=400):
    c=PARAMS.copy()
    if params:
        assert params.keys()<=c.keys()
        c.update(params)
    out=np.zeros((len(t),32))
    arrays=[t,np.r_[b,r],list(c.values()),np.concatenate([lhand.pads,rhand.pads],axis=1)]
    arrays=[np.ascontiguousarray(a,np.float64) for a in arrays]
    lib.simulate(len(t),steps,lhand.pads.shape[1],rhand.pads.shape[1],*[a.ctypes.data for a in arrays],out.ctypes.data)
    return out
