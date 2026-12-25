"""python sim.py IN OUT [--render]   peas, scoop, box and tray: particle simulation driven by the recorded robot motion"""
import sys,os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
sys.dont_write_bytecode=True
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,cv2,time
cv2.setNumThreads(1)
from physics import World,simulate,first_scoop
from raster import Masks
from register import tray_pose
def main():
    a=[x for x in sys.argv[1:] if not x.startswith('--')];render='--render' in sys.argv;IN,OUT=a[:2];os.makedirs(OUT,exist_ok=True);t0=time.time()
    first=cv2.imread(f'{IN}/first.png');region=cv2.imread(f'{IN}/region.png',0)>0;peas0=cv2.imread(f'{IN}/mask_peas.png',0);r=np.load(f'{IN}/robot.npz')
    t,joints,grip=(np.asarray(r[k],float) for k in('t','joints','gripper'))
    tray=tray_pose(first);w=World(tray,T=(t[-1]-t[0])/max(1,len(t)-1),first=first,scoop=first_scoop(joints,grip));mk=Masks(tray,region,w.p['r'],w.n)
    n=len(t);peas=np.zeros((n,)+region.shape,bool);grams=np.zeros(n);film=None
    if render:
        import video as V
        film=V.Movie(first,tray,V.Robot(joints,grip,t),peas0>0 if peas0 is not None else None,w.p['r'],w.n)
        film.view('camera',*V.scaled(2));film.view('novel',*V.novel_camera(2));wr=[V.writer(f'{OUT}/{k}.mp4') for k in('camera','novel')]
    def on_frame(k,x,q,M):
        peas[k]=mk(x,q,M);grams[k]=w.grams(x)
        if film:
            for o,im in zip(wr,film.frame(k,x,q)):o.send(np.ascontiguousarray(im))
    simulate(w,t,joints,grip,on_frame)
    np.savez_compressed(f'{OUT}/masks.npz',peas=peas);np.savez(f'{OUT}/scale.npz',grams=grams)
    if film:[o.close() for o in wr]
    print(f'{n} frames, {w.n} peas, tray {np.round(tray,4)}, {time.time()-t0:.0f} s')
if __name__=='__main__':main()
