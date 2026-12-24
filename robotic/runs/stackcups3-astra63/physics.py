"""Drive the hand and integrate free cups. World coordinates are in mm."""
import ctypes as C
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline, PchipInterpolator

# The public entry point of dynamics.cpp. Built with:
# g++ -std=c++17 -O3 -fPIC -fno-math-errno -ffp-contract=off -shared dynamics.cpp -o dynamics.so
_sim = C.CDLL(str(Path(__file__).resolve().with_name('dynamics.so'))).simulate
_array = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
_sim.argtypes = [C.c_int, C.c_int, C.c_double, _array, _array, _array, _array]
_sim.restype = None

# Distance between pad backing plates is given by the encoder. The soft
# lining extends further inward; contact compliance combines lining and wall.
PARAMS = dict(table=-4.65, height=106.24, lip=43.28, rTop=29.49, com=55.,
              tip=139.5, x0=-6.5, halfwidth=12., padR=3.1, separationScale=1., center=-6.85, skin=2.95,
              fingerK=1450., fingerC=12., mu=1.25, muFloor=.32, muCup=.25, iters=30.,
              It=1800., Iz=1200., lipsize=1.6, backMu=.35, stressLimit=1.6,
              backX=17., backY=17.5, backK=3.5)


def trajectory(robot, nsub):
    """Interpolate pose samples for the kinematic gripper; no object information."""
    t = robot['t']
    M = Rotation.from_euler('xyz', robot['hand_rot']).as_matrix()
    h = robot['hand']*1000.
    g = robot['gripper']*1000.
    if len(t)==1:
        return np.ascontiguousarray(np.c_[h, M.transpose(0,2,1).reshape(-1,9),g]), .1/nsub
    rq = Rotation.from_matrix(M).as_quat()
    sign = np.where((rq[:-1]*rq[1:]).sum(-1)<0,-1,1)
    rq[1:] *= np.cumprod(sign)[:,None]
    ts = np.linspace(t[0],t[-1],(len(t)-1)*nsub+1)
    p = CubicSpline(t,h)(ts)
    r = Rotation.from_quat(CubicSpline(t,rq)(ts)).as_matrix()
    w = PchipInterpolator(t,g)(ts)
    return np.ascontiguousarray(np.c_[p,r.transpose(0,2,1).reshape(-1,9),w], dtype='d'), ts[1]-ts[0]


def simulate(hands, dt, xy, nsub, params=PARAMS):
    nf = 1+(len(hands)-1)//nsub
    out = np.empty((nf,3,14),dtype='d')
    assert hands.shape == (len(hands),13) and xy.shape == (3,2)
    parameters = np.array([params[k] for k in PARAMS],dtype='d')
    assert len(parameters)==26
    _sim(nf,nsub,dt,hands,np.ascontiguousarray(xy, dtype='d'),parameters,out)
    return out
