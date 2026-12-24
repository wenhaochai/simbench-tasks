"""python sim.py IN OUT [--render]"""
import os
for v in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(v,'1')
import sys, numpy as np, cv2
cv2.setNumThreads(1)
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode=True
import scene as S, physics as Ph, render as Rd
from scipy.optimize import minimize
def fit_start(door):
    """start pose of the box on the table (x, y, yaw) from the door mask of the first frame"""
    cam=S.real_cam(); p0=np.array(S.P['start']); sc=np.array([.006,.006,.03]); parts=[S.boxv(*S.box_parts()[n]) for n in('near','top','mid')]; dv=S.boxv(*S.door_lohi())
    dt=cv2.distanceTransform((~door).astype(np.uint8),cv2.DIST_L2,3)+cv2.distanceTransform(door.astype(np.uint8),cv2.DIST_L2,3)
    def m(p):
        r=S.Raster(cam); R=S.rz(p[2]); o=np.array([p[0],p[1],0])
        for V in parts:
            for f in S.FACES: r.poly((V@R.T+o)[list(f)],1)
        for f in S.FACES: r.poly((dv@R.T+o)[list(f)],2,bias=1e-4)
        return r.id==2
    def c(u,soft): 
        x=m(p0+np.asarray(u)*sc)^door; return (dt[x].sum()/200 if soft else x.sum()/100)+.01*np.square(u).sum()
    u=np.zeros(3)
    for soft in(1,0): u=minimize(c,u,args=(soft,),method='Powell',options=dict(maxfev=220,xtol=.02,ftol=1e-4)).x
    return p0+u*sc, float((m(p0+u*sc)^door).sum())
def main():
    IN,OUT=sys.argv[1:3]; ren='--render' in sys.argv[3:]; os.makedirs(OUT,exist_ok=True)
    first=cv2.imread(f'{IN}/first.png'); door=cv2.imread(f'{IN}/mask_door.png',0)>127; robot={k:v for k,v in np.load(f'{IN}/robot.npz').items()}
    pose,_=fit_start(door); sim=Ph.Sim(robot,pose); st=sim.run(); T=robot['t']
    K=[S.fk(S.joints_at(robot,t-S.P['phys']['lag']*.1)) for t in T]
    pic=Rd.Pic(); pic.fk0=None; M=np.stack([pic.mask(x,k) for x,k in zip(st,K)]); np.savez_compressed(f'{OUT}/masks.npz',door=M)
    if ren:
        import imageio_ffmpeg
        cv2.imwrite('/dev/null',first) if False else None
        pic=Rd.Pic(first,door,st[0],K[0]); nc=S.look_cam([-.62,.95,.62],[.17,0,.14],640)
        def wr(p): 
            w=imageio_ffmpeg.write_frames(p,(640,480),fps=10,codec='libx264',quality=8,macro_block_size=8); w.send(None); return w
        a,b=wr(f'{OUT}/camera.mp4'),wr(f'{OUT}/novel.mp4')
        for x,k in zip(st,K): a.send(pic.camera(x,k)[...,::-1].tobytes()); b.send(pic.novel(x,k,nc)[...,::-1].tobytes())
        a.close(); b.close()
if __name__=='__main__': main()
