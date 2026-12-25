"""python sim.py IN OUT [--render]
One forward simulation of the scene from the first frame and the recorded motion of the robot; see NOTES.md."""
import os
for v in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import sys,numpy as np,cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));sys.dont_write_bytecode=True;cv2.setNumThreads(1)
from scipy.spatial.transform import Rotation as R
from model import load,simulate,hand_prims,Robot
from render import Cam,box_mask
from startpose import fit
def main(IN,OUT,render):
    P=load();os.makedirs(OUT,exist_ok=True);npz=dict(np.load(os.path.join(IN,'robot.npz')));cam=Cam(P['cam'])
    s,err=fit(cam,P,cv2.imread(os.path.join(IN,'mask_box.png'),0));h=np.array(P['dims'])/2
    m,xp,xm,_=simulate(P,npz,[s[0],s[1],P['zt']+h[2]],R.from_euler('z',s[2]).as_matrix())      # the only run: nothing is changed afterwards
    from video import arm_prims
    rb=Robot(npz,P);q=rb.at(rb.q,np.arange(rb.n,dtype=float));b=m.body('box').id
    M=np.stack([box_mask(cam,('box',xp[k,b],xm[k,b],h),hand_prims(m,xp[k],xm[k])+[a for a,_ in arm_prims(P,q[k])]) for k in range(rb.n)])
    np.savez_compressed(os.path.join(OUT,'masks.npz'),box=M);print(f'start x={s[0]:.3f} y={s[1]:.3f} yaw={s[2]:.3f} (outline error {err:.2f} px), {rb.n} frames')
    if render:
        import video;video.make(P,npz,cv2.imread(os.path.join(IN,'first.png')),m,xp,xm,OUT)
if __name__=='__main__':
    a=[x for x in sys.argv[1:] if not x.startswith('--')];main(a[0],a[1],'--render' in sys.argv)
