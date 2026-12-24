"""python sim.py IN OUT [--render]   -- see NOTES.md"""
import os,sys,time
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MUJOCO_GL','egl')
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,cv2
def main():
    src,out=sys.argv[1],sys.argv[2];os.makedirs(out,exist_ok=True);t0=time.time()
    import scene,model,views
    img=cv2.imread(f'{src}/first.png');mask=cv2.imread(f'{src}/mask_rope.png',0);rob=dict(np.load(f'{src}/robot.npz'))
    q=scene.fit_start(img,mask,scene.P,deadline=t0+45);print('start state fitted',round(time.time()-t0,1),flush=True)
    s=model.Sim(q,rob);fr=s.run();print('simulated',round(time.time()-t0,1),flush=True)
    np.savez_compressed(f'{out}/masks.npz',rope=views.masks(s.m,fr));print('masks',round(time.time()-t0,1),flush=True)
    if '--render' in sys.argv:
        import film
        f=film.Film(img,mask,q,scene.P,fr[0][2])
        def paced(shot,end):   # stay inside the time limit on a slow machine: repeat pictures when late
            last=None
            for i,x in enumerate(fr):
                left=end-(time.time()-t0);need=(len(fr)-i)*paced.cost
                if last is None or left>need or i%3==0:
                    t=time.time();last=shot(x[2]);paced.cost=.9*paced.cost+.1*(time.time()-t)
                yield last
        paced.cost=.3
        film.write(f'{out}/camera.mp4',paced(f.camera,340),10);print('camera.mp4',round(time.time()-t0,1),flush=True)
        paced.cost=.2
        film.write(f'{out}/novel.mp4',paced(f.novel,520),10);print('novel.mp4',round(time.time()-t0,1),flush=True)
main()
