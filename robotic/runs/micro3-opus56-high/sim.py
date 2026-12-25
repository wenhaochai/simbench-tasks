"""python sim.py IN OUT [--render]   simulator of the microwave scene, see NOTES.md"""
import os,sys,time
T0=time.time();sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,cv2
cv2.setNumThreads(1)
import core,masks
def main():
    a=[x for x in sys.argv[1:] if not x.startswith('--')];IN,OUT=a[0],a[1];os.makedirs(OUT,exist_ok=True)
    img=cv2.imread(os.path.join(IN,'first.png'));dm=cv2.imread(os.path.join(IN,'mask_door.png'),cv2.IMREAD_GRAYSCALE)>127;z=np.load(os.path.join(IN,'robot.npz'));rob={k:np.asarray(z[k],float) for k in z.files}
    v,cost=core.locate_oven(img,dm);print('oven on the table: x %.4f y %.4f yaw %.4f (cost %.2f)'%(*v,cost))      # start state from the first frame
    m,Q=core.simulate(rob,v)                                                                                        # one run of the physics
    th=np.degrees(Q[:,m.joint('door').qposadr[0]]);print('door angle: start %.1f max %.1f end %.1f deg'%(th[0],th.max(),th[-1]))
    sh=core.sway(rob);M=masks.Masks(m);masks.save(os.path.join(OUT,'masks.npz'),door=np.stack([M.frame(q,s) for q,s in zip(Q,sh)]));print('masks done %.1f s'%(time.time()-T0),flush=True)
    if '--render' not in sys.argv: return
    import render
    s=render.Scene(m,Q,v,img,dm,sh,rob);nv=s.novel_view();n=len(Q);A,B=[render.Writer(os.path.join(OUT,f)) for f in ('camera.mp4','novel.mp4')];t1=time.time()
    for i in range(n):
        if i==20: t2=time.time()
        left=560-(time.time()-T0)                                                    # the run may take 600 s
        if i>=40 and s.cam.ss>1 and (time.time()-t2)/(i-20)*(n-i)>left: s.coarse();nv=s.novel_view();print('slow machine: drawing without supersampling from frame',i)
        A.add(s.camera(i))
        if left>40+(n-i)*.3 or i%4==0: f=s.novel(i,nv)                                # last resort: novel view at a lower rate
        B.add(f)
    A.close();B.close();print('pictures done %.1f s'%(time.time()-T0))
if __name__=='__main__': main()
