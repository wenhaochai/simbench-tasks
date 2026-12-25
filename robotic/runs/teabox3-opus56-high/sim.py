"""python sim.py IN OUT [--render]     see NOTES.md
first.png + mask_door.png -> start pose of the box;  robot.npz -> arm joints;  MuJoCo -> everything the box, door and strap do."""
import os, sys
sys.dont_write_bytecode=True
for k in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
cv2.setNumThreads(1)
from model import Calib, PHYS
from initpose import fit_pose
from physics import simulate
from scene import Scene, door_masks

def main(inp, out, render=False):
    os.makedirs(out,exist_ok=True)
    mask=cv2.imread(os.path.join(inp,'mask_door.png'),0)>127; r=np.load(os.path.join(inp,'robot.npz'))
    t,J,G=np.asarray(r['t'],float),np.asarray(r['joints'],float),np.asarray(r['gripper'],float).reshape(-1)
    cal=Calib(PHYS); pose=fit_pose(cal,mask)                    # x, y, yaw of the box on the table
    m,states=simulate(cal,pose,t,J,G,PHYS)                      # one run, first to last frame
    np.savez_compressed(os.path.join(out,'masks.npz'),door=door_masks(Scene(cal,m,PHYS),states))
    if render:
        from render import render_videos
        render_videos(cal,m,states,pose,cv2.imread(os.path.join(inp,'first.png')),mask,PHYS,out)

if __name__=='__main__':
    a=[x for x in sys.argv[1:] if not x.startswith('--')]; main(a[0],a[1],'--render' in sys.argv)
