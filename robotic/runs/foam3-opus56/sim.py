"""python sim.py IN OUT [--render]   Foam box tipped by two WidowX arms: rigid-body simulation of the recorded robot motion."""
import os,sys
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(v,'1')
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));sys.dont_write_bytecode=True
import numpy as np, cv2
cv2.setNumThreads(1)
from scipy.optimize import minimize
import scene, physics, raster
def robot_poses(rob):
    """Poses of the arm bodies in the first frame (box parked far away)."""
    return physics.simulate({k:v[:2] for k,v in rob.items()},[5,5,0])
def fit_start(mask,rob):
    """x, y, yaw of the box flat on the table: best overlap of its silhouette with the mask of the first frame."""
    P=robot_poses(rob);cam=scene.real_camera();foam=scene.foam_parts();rp=scene.robot_parts('l')+scene.robot_parts('r')
    zb0,_,_=raster.draw(cam,rp,P,0)
    def f(x):
        c,s=np.cos(x[2]),np.sin(x[2]);Q={'foam':(np.array([[x[0],x[1],scene.ZT]]),np.array([[[c,-s,0],[s,c,0],[0,0,1]]]))}
        ib=np.full(zb0.shape,-1,np.int32);raster.draw(cam,foam,Q,0,zb0.copy(),ib);return ((ib>=0)^mask).sum()/mask.sum()
    x0=np.array([.42,-.01,0.]);best=min((np.r_[x0[:2],a] for a in np.linspace(-.7,.7,8)),key=f)
    for d in (.02,.006): best=minimize(f,best,method='Nelder-Mead',options=dict(initial_simplex=best+np.array([[0,0,0],[d,0,0],[0,d,0],[0,0,4*d]]),xatol=1e-4,fatol=1e-5)).x
    return best,f(best)
def video(path,frames):
    import imageio_ffmpeg
    w=imageio_ffmpeg.write_frames(path,(640,480),fps=10,quality=8,macro_block_size=16,output_params=['-threads','1']);w.send(None)
    for f in frames: w.send(np.ascontiguousarray(f[:,:,::-1]))
    w.close()
def main(a,out,render):
    os.makedirs(out,exist_ok=True);rob=dict(np.load(f'{a}/robot.npz'));mask=cv2.imread(f'{a}/mask_foam.png',0)>127
    start,miss=fit_start(mask,rob);print('start x y yaw',start.round(4),'mismatch',round(miss,3))
    poses=physics.simulate(rob,start);n=len(rob['t'])
    cam=scene.real_camera();foam=scene.foam_parts();rp=scene.robot_parts('l')+scene.robot_parts('r')
    np.savez_compressed(f'{out}/masks.npz',foam=np.array([raster.foam_mask(cam,foam,rp,poses,k) for k in range(n)]))
    if render:
        import render as rd
        R=rd.Renderer(cv2.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)),'background.png')))
        A,B=[],[]
        for k in range(n):
            sm=R.shadow_map(poses,k);A.append(R.image('real',poses,k,sm));B.append(R.image('novel',poses,k,sm))
        video(f'{out}/camera.mp4',A);video(f'{out}/novel.mp4',B)
if __name__=='__main__': main(sys.argv[1],sys.argv[2],'--render' in sys.argv)
