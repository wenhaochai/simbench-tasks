"""python sim.py IN OUT [--render]
Forward simulation of the towel scene: first frame + recorded robot motion -> masks.npz (and camera.mp4, novel.mp4).
  robot.py   kinematics of the arms, camera and scene calibration, collision bodies
  towel.py   towel mesh from the first frame, material parameters, call of the engine
  cloth.c    cloth engine: gravity, elasticity, contact and Coulomb friction (compiled: cloth.so, see build.sh)
  render.py, armgeo.py, raster.c   camera model, visual arms, silhouettes and videos"""
import os
for k in('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(k,'1')
import sys,time,numpy as np,cv2
sys.dont_write_bytecode=True;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import robot,towel,render
def main(argv):
    a=[x for x in argv if not x.startswith('--')];src,dst=a[0],a[1];os.makedirs(dst,exist_ok=True);cv2.setNumThreads(1);t0=time.time()
    first=cv2.imread(os.path.join(src,'first.png'));mask=cv2.imread(os.path.join(src,'mask_towel.png'),0)
    motion=robot.Motion(os.path.join(src,'robot.npz'));par=dict(towel.PAR);X,tri=towel.mesh(mask,par)
    try:out,stat=towel.simulate(X,tri,motion,motion.t,par)
    except RuntimeError:  # numerical blow-up only: same physics, half the time step
        par['dt']/=2;out,stat=towel.simulate(X,tri,motion,motion.t,par)
    arms=render.Arms();pose=motion.at(motion.t);M=render.masks(out,tri,arms,pose)
    np.savez_compressed(os.path.join(dst,'masks.npz'),towel=M);print('simulated %d frames, %d substeps, %.0f s'%(len(M),stat[0],time.time()-t0),flush=True)
    if '--render' in argv:render.movies(dst,first,mask,out,tri,motion,arms);print('rendered, %.0f s'%(time.time()-t0))
if __name__=='__main__':main(sys.argv[1:])
