"""python sim.py IN OUT [--render]   -- simulates the two arms tipping the foam box (MuJoCo)."""
import os,sys,json
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import numpy as np,cv2,mujoco
from scipy.spatial.transform import Rotation as R
from geom import *
from raster import draw
cv2.setNumThreads(1)
HERE=os.path.dirname(os.path.abspath(__file__))
DT=0.002

# ---------------------------------------------------------------- robot as drawable boxes
def robot_verts(P,poses,k):
    parts=robot_parts(P,P['grip_gap']);out=[]
    for name,(p,M) in poses.items():
        out.append(local_verts(parts[name.split('_')[0]])@M[k].T+p[k])
    return np.concatenate(out)

def mounts(P):
    """Static arm bases (drawn only; the box never reaches them)."""
    out=[]
    for side in ('left','right'):
        t,B=base_pose(P,side)
        parts=[box(-0.045,0.045,-0.045,0.045,P['table_z'],0.052),segment((0,0,.05),(0.02,0,.105),.033)]
        out.append(local_verts(parts)@B.T+t)
    return np.concatenate(out)

# ---------------------------------------------------------------- start state from the first frame
def fit_start(P,cam,mask,rob_iz):
    local=local_verts(box_parts(P));zt=P['table_z'];H=P['box'][2]
    occ=rob_iz>0
    def render(q):
        x,y,yaw=q;V=local@R.from_euler('z',yaw).as_matrix().T+[x,y,zt]
        uv,_=cam.project(V);m=np.zeros((480,640),np.uint8)
        for u in uv: cv2.fillConvexPoly(m,cv2.convexHull(np.round(u*16).astype(np.int32)),1,8,4)
        return m>0
    def loss(q):
        m=render(q)&~occ;t=mask&~occ;return 1-(m&t).sum()/max((m|t).sum(),1)
    v,u=np.nonzero(mask);c=cam.on_plane([u.mean(),v.mean()],zt+H/2)[:2]
    starts=sorted(((loss([*c,a]),a) for a in np.linspace(-1.5,1.5,31)))[:3]
    best=None
    for _,a in starts:
        q=np.array([*c,a])
        for step in (1.0,0.3):
            simplex=q+np.vstack([np.zeros(3),np.diag([.03,.03,.15])*step])
            q,val=nelder(loss,simplex)
        if best is None or val<best[0]: best=(val,q)
    return best[1]

def nelder(f,simplex):
    from scipy.optimize import minimize
    r=minimize(f,simplex[0],method='Nelder-Mead',options={'initial_simplex':simplex,'maxiter':200,'xatol':2e-4,'fatol':1e-5})
    return r.x,r.fun

# ---------------------------------------------------------------- physics
def quat(M):
    q=R.from_matrix(M).as_quat();return q[...,[3,0,1,2]]

def build(P,start):
    x,y,yaw=start;L,W,H=P['box'];zt=P['table_z']
    parts=box_parts(P);vol=sum(8*np.prod(h) for _,h,_ in parts);rho=P['mass']/vol
    def geom(c,h,M,extra):
        q='' if M is None else ' quat="%f %f %f %f"'%tuple(quat(M))
        return '<geom type="box" pos="%f %f %f" size="%f %f %f"%s %s/>'%(*c,*h,q,extra)
    s=P['soft']
    foam=''.join(geom(c,h,M,f'density="{rho}" contype="1" conaffinity="3" friction="0.5 {P["torsion"]} 0.0005"') for c,h,M in parts)
    bodies='';rp=robot_parts(P,P['grip_gap'])
    names=[f'{n}_{side}' for side in ('left','right') for n in ('upper','fore','hand')]
    for n in names:
        g=''.join(geom(c,h,M,f'contype="2" conaffinity="0" priority="1" friction="{P["mu_robot"]} {P["torsion"]} 0.0005"') for c,h,M in rp[n.split('_')[0]])
        bodies+=f'<body name="{n}" gravcomp="1"><freejoint/><inertial pos="0 0 0" mass="500" diaginertia="20 20 20"/>{g}</body>'
    q=R.from_euler('z',yaw)
    xml=f'''<mujoco><option timestep="{DT}" integrator="implicitfast" cone="elliptic" impratio="{P["impratio"]}"/>
<default><geom condim="4" solref="{s} 1" solimp="0.9 0.97 {P["width"]}"/></default>
<worldbody><geom type="plane" pos="0 0 {zt}" size="3 3 .1" contype="1" conaffinity="0" priority="1" friction="{P['mu_table']} {P['torsion']} 0.0005"/>
<body name="foam" pos="{x} {y} {zt+0.0002}" quat="%f %f %f %f"><freejoint name="f"/>{foam}</body>{bodies}</worldbody></mujoco>'''%tuple(quat(q.as_matrix()))
    m=mujoco.MjModel.from_xml_string(xml)
    b=m.body('foam').id
    m.body_ipos[b,1]+=P['com_v'];m.body_ipos[b,2]+=P['com_w']
    mujoco.mj_setConst(m,mujoco.MjData(m))
    return m,names

def simulate(P,rob,poses,start,nframes=None):
    """Returns position (n,3) and rotation (n,3,3) of the box frame at each recorded time."""
    t=rob['t'];n=len(t) if nframes is None else nframes
    m,names=build(P,start);d=mujoco.MjData(m)
    adr=[(m.jnt_qposadr[m.body(k).jntadr[0]],m.jnt_dofadr[m.body(k).jntadr[0]]) for k in names]
    bid=m.body('foam').id;fq=m.jnt_qposadr[m.body(bid).jntadr[0]];fv=m.jnt_dofadr[m.body(bid).jntadr[0]]
    # piecewise linear motion of every robot body between the recorded frames
    tr=[]
    for k in names:
        p,M=poses[k]
        v=np.diff(p,axis=0);w=R.from_matrix(np.transpose(M[:-1],(0,2,1))@M[1:]).as_rotvec()
        tr.append((p,v,R.from_matrix(M[:-1]),w))
    pos=np.zeros((n,3));rot=np.zeros((n,3,3))
    def record(i):
        rot[i]=R.from_quat(d.qpos[fq+3:fq+7][[1,2,3,0]]).as_matrix();pos[i]=d.qpos[fq:fq+3]
    record(0)
    damp=P['roll_damp']
    for i in range(n-1):
        h=max(t[i+1]-t[i],1e-3);ns=max(int(round(h/DT)),1);s=np.arange(ns)/ns
        seg=[]
        for p,v,R0,w in tr:
            qq=(R0[i]*R.from_rotvec(np.outer(s,w[i]))).as_quat()[:,[3,0,1,2]]
            seg.append((np.c_[p[i]+np.outer(s,v[i]),qq],np.r_[v[i]/h,w[i]/h]))
        for j in range(ns):
            for (qa,va),(qs,vel) in zip(adr,seg):
                d.qpos[qa:qa+7]=qs[j];d.qvel[va:va+6]=vel
            if damp: d.qfrc_applied[fv+3:fv+6]=-damp*d.qvel[fv+3:fv+6]   # internal losses of soft foam
            mujoco.mj_step(m,d)
        record(i+1)
    return pos,rot

# ---------------------------------------------------------------- outputs
def masks_of(P,cam,poses,pos,rot,frames=None):
    local=local_verts(box_parts(P));extra=mounts(P)
    frames=range(len(pos)) if frames is None else frames
    out=[]
    static=np.zeros((480,640),np.float32);draw(cam,extra,0,static)
    for k in frames:
        zb=static.copy();draw(cam,robot_verts(P,poses,k),0,zb)
        ids=np.zeros((480,640),np.uint8);draw(cam,local@rot[k].T+pos[k],0,zb,ids=ids,tag=1)
        out.append(ids==1)
    return np.array(out)

def robot_buffer(P,cam,poses,k=0):
    zb=np.zeros((480,640),np.float32);draw(cam,mounts(P),0,zb);draw(cam,robot_verts(P,poses,k),0,zb);return zb

def load(indir):
    rob=dict(np.load(os.path.join(indir,'robot.npz')))
    first=cv2.imread(os.path.join(indir,'first.png'))
    mask=cv2.imread(os.path.join(indir,'mask_foam.png'),0)>127
    return rob,first,mask

def main():
    indir,outdir=sys.argv[1],sys.argv[2];os.makedirs(outdir,exist_ok=True)
    P=json.load(open(os.path.join(HERE,'params.json')))
    rob,first,mask=load(indir)
    cam=Camera.recorded(P);poses=arm_poses(P,rob)
    start=fit_start(P,cam,mask,robot_buffer(P,cam,poses))
    pos,rot=simulate(P,rob,poses,start)
    foam=masks_of(P,cam,poses,pos,rot)
    np.savez_compressed(os.path.join(outdir,'masks.npz'),foam=foam)
    if '--render' in sys.argv:
        from video import render
        render(P,outdir,first,mask,poses,pos,rot)

if __name__=='__main__': main()
