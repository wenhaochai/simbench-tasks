"""One forward simulation of an elastic fabric loop on a pegboard."""
import os
for _k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
import argparse,ctypes
from pathlib import Path
import cv2
import numpy as np
from scene import fit_loop, robot, WALL, FLOOR, PEGS
cv2.setNumThreads(1)

# Same coefficients for every recording. Time in seconds, length in mm.
# The insertion order of these parameters matches Options in strip.cpp.
MODEL=dict(rate=5200.,width=9.5,radius=1.65,axial=2.e6,diagonal=1.e6,crossbar=2.2e6,
           bend=1.3e5,twist=6.1e5,native=.58,stretch_damp=230.,bend_damp=60.,twist_damp=60.,
           drag=3.,gravity=9810.,table_k=4.e6,mu_floor=.48,peg_k=18.e6,mu_peg=.15,
           pad_k=9.e6,mu_pad=.89,pad_width=23.,pad_len=11.,pad_back=17.,pad_depth=9.,
           pad_corner=1.0,cap_rad=15.5,shaft_rad=10.5,cap_len=10.5,floor=FLOOR,wall=WALL,
           mu_along=.18,compliance=.53,stiff_z=.6,flex_time=.022)
CFG=dict(**MODEL,n=48,latency=.045,tool_d=-1.,tool_v=12.8,tool_w=-2.,pitch=1.75,zero=.45)


def solve(folder,cfg=CFG):
    """Return the simulated edges [time, section, edge, xyz] and robot poses."""
    with np.load(Path(folder)/'robot.npz') as record:
        t=np.ascontiguousarray(record['t'],dtype=np.float64)
        arm=robot(record,cfg)
    m=cv2.imread(str(Path(folder)/'mask_band.png'),0)
    p=np.empty((len(t),cfg['n'],2,3),np.float64)
    p[0]=fit_loop(m,cfg['n'],cfg['width']*.5,cfg['radius'])
    options=np.array([cfg[k] for k in MODEL],dtype=np.float64)
    lib=ctypes.CDLL(str(Path(__file__).resolve().with_name('strip.so')))
    step=lib.simulate
    step.argtypes=[ctypes.c_int]*3+[np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')]*5
    ret=step(cfg['n'],len(t),arm.shape[1],t,arm,PEGS,options,p)
    if ret:raise ArithmeticError('Unstable integration at frame '+str(ret))
    return p,arm


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('input',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--render',action='store_true')
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    pos,arm=solve(args.input)
    import draw
    masks=draw.output(args.input,args.output,pos,arm,CFG,args.render)
    np.savez_compressed(args.output/'masks.npz',band=masks)

if __name__=='__main__':
    main()
