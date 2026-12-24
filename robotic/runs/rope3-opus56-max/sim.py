"""python sim.py IN OUT [--render] : physical simulation of the rope scene (see NOTES.md)"""
import os,sys,time
T0=time.time()
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
os.environ.setdefault('MUJOCO_GL','egl'); sys.dont_write_bytecode=True
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,cv2
from physics import PAR,Sim
from startfit import fit
from silhouette import Masker,W,H
def simulate(img,mask,rob,P=PAR):
    """start state from the first frame, then one free run of the physics"""
    try: F=fit(img,mask,P)
    except Exception as e: print('start fit failed, rope laid along the mask:',e,file=sys.stderr); F=simple(mask,P)
    for k in (1,2,4):                       # only if the integrator diverges: the same run with a smaller time step
        S=Sim(dict(P,dt=P['dt']/k),rob,F['L']); S.start(F['X'],F['sb']); X,B,Q=S.run()
        if not S.bad: break
        print('integrator diverged, time step halved',file=sys.stderr)
    return S,X,B,Q
def simple(mask,P):
    """crude start state: rope along the main axis of the mask"""
    from physics import sections; from scene import on_plane
    L,_=sections(P); s=np.r_[0,np.cumsum(L)]; y,x=np.nonzero(mask); W_=on_plane(np.c_[x,y],np.full(len(x),.007)); c=np.median(W_,0); v=np.linalg.svd(W_-c,full_matrices=False)[2][0]; v[2]=0; v/=np.linalg.norm(v)
    return dict(X=c+(s-s[-1]/2)[:,None]*v,L=L,sb=s[-1]/2)
def pictures(img,mask,S,X,B,Q,out):
    import imageio_ffmpeg
    from render import Static,GL,Painter,arm_mask
    from startfit import refine
    P=S.P; st=Static(img,mask|refine(img,mask),arm_mask(Q[0],'arm'),arm_mask(Q[0],'base'))
    try:
        if os.environ.get('SIM_CPU_PAINTER'): raise RuntimeError('switched off')
        R=GL(P,S.K,st,X[0]); R.pose(X[0],B[0],Q[0]); R.layers()
    except Exception as e: print('no OpenGL, CPU painter:',e,file=sys.stderr); R=Painter(P,S.K,st)
    wr=[]
    for n in ('camera','novel'):
        w=imageio_ffmpeg.write_frames(f'{out}/{n}.mp4',(W,H),fps=10,codec='libx264',quality=8,macro_block_size=1,ffmpeg_log_level='error'); w.send(None); wr.append(w)
    plate=R.plate(X[0],B[0],Q[0])
    for k in range(len(X)):
        if time.time()-T0>380 and not isinstance(R,Painter): print('slow machine: rest of the videos by the CPU painter',file=sys.stderr); R=Painter(P,S.K,st)
        R.pose(X[k],B[k],Q[k]); rgb,a,sh=R.layers(); f=plate*sh[...,None]*(1-a[...,None])+rgb*a[...,None]
        wr[0].send(np.clip(f,0,255).astype(np.uint8)[...,::-1].copy(order='C')); wr[1].send(np.clip(R.novel(),0,255).astype(np.uint8)[...,::-1].copy(order='C'))
    for w in wr: w.close()
def main():
    a=[x for x in sys.argv[1:] if not x.startswith('--')]; IN,OUT=a[0],a[1]; os.makedirs(OUT,exist_ok=True); cv2.setNumThreads(1)
    img=cv2.imread(f'{IN}/first.png'); mask=cv2.imread(f'{IN}/mask_rope.png',0)>0; z=np.load(f'{IN}/robot.npz'); rob={k:z[k] for k in z.files}
    S,X,B,Q=simulate(img,mask,rob); M=Masker(S.P,S.K); m=np.array([M(X[k],B[k],Q[k]) for k in range(len(X))]); np.savez_compressed(f'{OUT}/masks.npz',rope=m)
    if '--render' in sys.argv: pictures(img,mask,S,X,B,Q,OUT)
if __name__=='__main__': main()
