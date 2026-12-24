"""python sim.py IN OUT [--render]   Physics simulation of the elastic band scene (see NOTES.md)."""
import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode=True
import numpy as np,cv2; cv2.setNumThreads(1)
from core import *
def main():
    a=[x for x in sys.argv[1:] if not x.startswith('--')]; IN,OUT=a[0],a[1]; os.makedirs(OUT,exist_ok=True)
    first=cv2.imread(os.path.join(IN,'first.png')); mask=cv2.imread(os.path.join(IN,'mask_band.png'),0)>127; z=np.load(os.path.join(IN,'robot.npz')); rob={k:z[k] for k in('t','joints','gripper')}
    for dt in (PRM['dt'],PRM['dt']/2,PRM['dt']/5):    # a smaller time step only if the integration diverges numerically (never needed so far)
        try: out,ex,A,dg,solids,p=run(first,mask,rob,dict(dt=dt)); break
        except FloatingPointError as e: print('time step',dt,e,file=sys.stderr)
    np.savez_compressed(os.path.join(OUT,'masks.npz'),band=masks(out,ex,A,solids,p))
    if '--render' in sys.argv:
        import render; render.camera_video(os.path.join(OUT,'camera.mp4'),first,mask,out,ex,A,solids,p); render.novel_video(os.path.join(OUT,'novel.mp4'),first,mask,out,ex,A,solids,p)
if __name__=='__main__': main()
