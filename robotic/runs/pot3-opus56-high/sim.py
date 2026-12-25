#!/usr/bin/env python
"""python sim.py IN OUT [--render] : simulate the pot from the first frame and the recorded robot motion."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys, json, numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.dont_write_bytecode=True
import cv2; cv2.setNumThreads(1)
import phys, init, render
from geom import *
from masks import MaskMaker

def sample_times(state,t,lag=-.10,sa=.05,sd=.25):
    """The robot log and the camera do not share a clock: the log runs ahead by a drifting fraction of a frame.
    The real arm moves smoothly, so choose per image the moment of the log (near frame+lag) that makes the arm motion smooth.
    This only selects when the camera looks at the simulation; it does not change the recorded path or the physics."""
    from scipy.optimize import least_squares
    from scipy.interpolate import interp1d
    X=state[:,:3]; n=len(X); k=np.arange(n)
    if n<4: return t.copy()
    f=interp1d(k,X,axis=0,bounds_error=False,fill_value='extrapolate')
    r=least_squares(lambda d:np.r_[(np.diff(f(k+d),2,axis=0)/sa).ravel(),(d-lag)/sd],np.full(n,lag),loss='soft_l1',max_nfev=25).x
    return np.maximum.accumulate(np.interp(np.clip(k+r,0,n-1),k,t))

def main(IN,OUT,do_render):
    os.makedirs(OUT,exist_ok=True)
    P=json.load(open(f'{HERE}/params.json')); D={**phys.DEF,**P.get('phys',{})}
    z=np.load(f'{IN}/robot.npz'); t=z['t'].astype(float); state=z['state'].astype(float)
    first=cv2.imread(f'{IN}/first.png'); mask=cv2.imread(f'{IN}/mask_pot.png',0)
    tt=sample_times(state,t); X,A=phys.tool_path(P,state,D); A=A.as_matrix(); tool=np.array([np.interp(tt,t,X[:,a]) for a in range(3)]).T; ai=np.clip(np.round(np.interp(tt,t,np.arange(len(t)))).astype(int),0,len(t)-1)
    mm=MaskMaker(P,D); r=render.robot_all(P,tool[0]*10,A[0],phys.half_gap(state[0,6])[0]*10,state[0,6],D); hid=raster(mm.cam,r.V,r.F,1)[1]>=0  # robot in the first image
    x,y,yaw,z0=init.start_pose(P,mask,first,hid&(mask==0))
    out=phys.simulate(P,D,state,t,(x*.1,y*.1,yaw,z0),tt)      # one run, first to last frame
    M=np.array([mm(p,R,tool[k],A[ai[k]],g) for k,(p,R,g) in enumerate(out)]); np.savez_compressed(f'{OUT}/masks.npz',pot=M)
    if not do_render: return
    cam=mm.cam; pot=mm.pot; plate=cv2.imread(f'{HERE}/plate.png'); T=tool*10; op=np.interp(tt,t,state[:,6])
    bg=render.clean_background(first,plate,P,D,mask,T[0],A[0],out[0][2]*10); C=render.fit_colors(first,P,pot,out[0][:2]); st=mm.st; ss=3; tex=render.PotTexture(first,mask,P,pot,out[0][:2])
    bd=raster(cam,st.V,st.F,ss)[0]
    nc=look([9.0,-4.4,6.2],[3.35,3.1,-.35],470,480,360); nb,nd=render.novel_background(nc,cam,bg,P,2); a,b=[],[]
    for k,(p,R,g) in enumerate(out):
        a.append(render.frame(cam,bg,bd,P,D,pot,(p,R),T[k],A[ai[k]],g*10,op[k],C,ss,tex=tex)); b.append(render.frame(nc,nb,nd,P,D,pot,(p,R),T[k],A[ai[k]],g*10,op[k],C,2,tex=tex))
    fps=1/np.median(np.diff(t)) if len(t)>1 else 5; render.write(f'{OUT}/camera.mp4',a,5); render.write(f'{OUT}/novel.mp4',b,5)

if __name__=='__main__':
    a=[v for v in sys.argv[1:] if not v.startswith('--')]; main(a[0],a[1],'--render' in sys.argv)
