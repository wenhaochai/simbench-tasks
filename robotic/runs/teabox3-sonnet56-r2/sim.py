"""python sim.py IN OUT [--render]"""
import os,sys,json
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np, cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import scene, physics
from scene import CAM, render, mesh
from scipy.optimize import minimize
cv2.setNumThreads(1)

def fit_start(mask):
    """box pose on the table (x, y, yaw) from the door mask of the first frame"""
    parts=[(q,mesh(q)) for q in scene.box_parts() if q['kind']!='hull']
    ids=[i+1 for i,(q,_) in enumerate(parts) if q['label']=='door']
    def f(v):
        m=np.isin(render(CAM,parts,scene.box_poses(*v)),ids)
        return 1-(m&mask).sum()/max(1,(m|mask).sum())
    best=None
    for x0 in ([-0.29,-0.12,-0.18],[-0.292,-0.095,-0.25]):
        x0=np.array(x0)
        r=minimize(f,x0,method='Nelder-Mead',options={'maxiter':250,'xatol':1e-4,'fatol':1e-5,
              'initial_simplex':np.vstack([x0,x0+np.diag([.02,.02,.08])])})
        if best is None or r.fun<best.fun: best=r
    return best.x

def main():
    inp,out=sys.argv[1],sys.argv[2]; os.makedirs(out,exist_ok=True)
    r=np.load(os.path.join(inp,'robot.npz')); t,j,g=r['t'],r['joints'],r['gripper']
    mask=cv2.imread(os.path.join(inp,'mask_door.png'),0)>127
    P=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'params.json')))
    x0=fit_start(mask)
    traj=physics.trajectory(t,j,g,np.array([P['ox'],P['oy'],P['oz']]))
    states=physics.simulate(P,x0,traj,t)
    pa=[(q,mesh(q)) for q in scene.box_parts()+scene.robot_parts()]
    ids=[i+1 for i,(q,_) in enumerate(pa) if q['label']=='door']
    frames=[]
    for k in range(len(t)):
        i=min(int(round((t[k]-t[0])/physics.DT)),len(traj[0])-1)
        poses=dict(states[k]); poses.update(scene.fk(traj[5][i],traj[6][i])); frames.append(poses)
    door=np.array([np.isin(render(CAM,pa,f),ids) for f in frames])
    np.savez_compressed(os.path.join(out,'masks.npz'),door=door)
    if '--render' in sys.argv:
        import video
        video.write(out,cv2.imread(os.path.join(inp,'first.png')),x0,frames,pa)

if __name__=='__main__': main()
