"""python sim.py IN OUT [--render]   Forward simulation of the scene, see NOTES.md"""
import os,sys,json
os.environ.setdefault('MUJOCO_GL','egl')
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ.setdefault(k,'1')
import numpy as np,cv2,mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R,Slerp
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import scene
W,H=640,480
def load_params(): return json.load(open(os.path.join(HERE,'params.json')))
class Cam:
    def __init__(s,P): c=P['cam']; s.f=c[0]; s.R=R.from_rotvec(c[1:4]).as_matrix(); s.t=np.array(c[4:7]); s.c=-s.R.T@s.t
    def proj(s,X): Y=X@s.R.T+s.t; return np.c_[s.f*Y[:,0]/Y[:,2]+W/2,s.f*Y[:,1]/Y[:,2]+H/2]
    def on_plane(s,u,v,z): d=s.R.T@np.array([(u-W/2)/s.f,(v-H/2)/s.f,1]); return (s.c+d*(z-s.c[2])/d[2])[:2]
    def xml(s,name='cam'): return f'<camera name="{name}" pos="{scene.v(s.c)}" xyaxes="{scene.v(np.r_[s.R[0],-s.R[1]])}" fovy="{np.degrees(2*np.arctan(H/2/s.f)):.6f}"/>'
CORN=np.array([[a,b,c] for a in(-.5,.5) for b in(-.5,.5) for c in(-.5,.5)])
def fit_start(mask,P,cam):
    """x, y, yaw of the box resting on the table from its silhouette in the first frame"""
    th=np.linspace(0,2*np.pi,120,endpoint=False); D=np.c_[np.cos(th),np.sin(th)]
    c=np.concatenate(cv2.findContours((mask>127).astype('u1'),0,1)[0])[:,0].astype(float); T=(c@D.T).max(0)
    X=CORN*P['dims']
    def pts(q): a,b=np.cos(q[2]),np.sin(q[2]); return np.c_[a*X[:,0]-b*X[:,1]+q[0],b*X[:,0]+a*X[:,1]+q[1],X[:,2]+P['dims'][2]/2+P['table_z']]
    g=lambda q:(cam.proj(pts(q))@D.T).max(0)-T
    o=cam.on_plane(*np.argwhere(mask>127).mean(0)[::-1],P['table_z']+P['dims'][2]/2)
    S=[least_squares(g,[*o,y],x_scale=.05,loss='soft_l1',max_nfev=40) for y in np.arange(0,3.1,.35)]
    b=min(S,key=lambda s:s.cost); return b.x,b.cost
def clean_log(rb):
    """the log can start with a few repeats of an old pose and then jump to the current one: use the current one from the start"""
    rb={k:np.array(v,float) for k,v in rb.items()}; s=np.abs(np.diff(rb['joints'],axis=0)).sum(1); j=int(np.argmax(s>1e-6)) if (s>1e-6).any() else 0
    if 0<j<15 and s[j]>.3:
        for k in ('joints','fingers','hand','hand_rot'): rb[k][:j+1]=rb[k][j+1]
    return rb
def commands(rb,P):
    n=len(rb['t']); t=np.asarray(rb['t'],float); sl=Slerp(np.arange(n),R.from_matrix(rb['hand_rot'])) if n>1 else None
    F=np.array(rb['fingers'],float); b=P['bias']; F[:,[1,5,9]]+=b[0]; F[:,[3,7,11]]+=b[1]; F[:,12]+=b[2]; F[:,13]+=b[3]; F[:,14]+=b[4]
    def at(A,s): s=min(max(s,0),n-1); i=min(int(s),n-2); w=s-i; return A[i]*(1-w)+A[i+1]*w
    return n,(lambda s:(at(rb['hand'],s),sl(min(max(s,0),n-1)))),(lambda s:at(F,s))
def simulate(rb,P,start):
    """one forward run; returns box pose, finger joints at every video frame"""
    m=mujoco.MjModel.from_xml_string(scene.build(P)); d=mujoco.MjData(m)
    m.body_gravcomp[:]=1; m.body_gravcomp[m.body('box').id]=0
    n,pose,fing=commands(rb,P); dt=np.median(np.diff(rb['t'])) if n>1 else .1; sub=int(round(dt/P['dt']))
    COL=np.array(scene.COL).ravel(); jq=np.array([m.joint(f'j{f}{j}').qposadr[0] for f in range(4) for j in range(4)])
    lo,hi=np.array(scene.RANGE).reshape(-1,2).T
    p,r=pose(-9); q=r.as_quat()[[3,0,1,2]]; d.mocap_pos[0]=p; d.mocap_quat[0]=q; pj=m.body('palm').jntadr[0]; pa=m.jnt_qposadr[pj]; d.qpos[pa:pa+7]=np.r_[p,q]
    d.qpos[jq]=np.clip(fing(-9)[COL],lo,hi)
    ba=m.jnt_qposadr[m.body('box').jntadr[0]]; d.qpos[ba:ba+7]=np.r_[start[:2],P['table_z']+P['dims'][2]/2,np.cos(start[2]/2),0,0,np.sin(start[2]/2)]
    B=[];Q=[];tm=P['tmax_over']
    # finger command low-pass is the motor itself
    for i in range(n):
        B.append(d.qpos[ba:ba+7].copy()); Q.append(d.qpos[jq].copy())
        for k in range(sub):
            if k%5==0:
                s=i+k/sub; p,r=pose(s-P['lag_arm']); q=r.as_quat()[[3,0,1,2]]; q=q*np.sign(q@d.mocap_quat[0]) ; d.mocap_pos[0]=p; d.mocap_quat[0]=q
                d.ctrl[:]=np.clip(fing(s-P['lag_fing'])[COL],lo-tm,hi+tm)
            mujoco.mj_step(m,d)
    return np.array(B),np.array(Q)
def interp_rows(A,s): n=len(A); s=np.clip(s,0,n-1); i=np.minimum(s.astype(int),max(n-2,0)); w=(s-i).reshape(-1,*[1]*(A.ndim-1)); return A[i]*(1-w)+A[np.minimum(i+1,n-1)]*w
class Viewer:
    """puts simulated states into the visual model"""
    def __init__(s,P,**k):
        s.m=mujoco.MjModel.from_xml_string(scene.build(P,visual=True,**k)); s.d=mujoco.MjData(s.m); s.P=P
        s.a=np.array([s.m.joint(f'q{i}').qposadr[0] for i in range(7)]); s.j=np.array([s.m.joint(f'j{f}{j}').qposadr[0] for f in range(4) for j in range(4)])
        s.b=s.m.jnt_qposadr[s.m.body('box').jntadr[0]]; s.r=mujoco.Renderer(s.m,H,W)
    def set(s,arm,f,box): s.d.qpos[s.a]=arm; s.d.qpos[s.j]=f; s.d.qpos[s.b:s.b+7]=box; mujoco.mj_forward(s.m,s.d)
def masks(V,A,Q,B):
    out=np.zeros((len(B),H,W),bool); V.r.enable_segmentation_rendering(); bid=V.m.body('box').id
    for i in range(len(B)):
        V.set(A[i],Q[i],B[i]); V.r.update_scene(V.d,camera='cam'); g=V.r.render()[:,:,0]; out[i]=(g>=0)&(np.r_[V.m.geom_bodyid,0][g]==bid)
    V.r.disable_segmentation_rendering(); return out
def main():
    I,O=sys.argv[1:3]; os.makedirs(O,exist_ok=True); P=load_params(); cam=Cam(P)
    rb=clean_log(np.load(os.path.join(I,'robot.npz'))); mk=cv2.imread(os.path.join(I,'mask_box.png'),0)
    st,_=fit_start(mk,P,cam); B,Q=simulate(rb,P,st); A=interp_rows(np.array(rb['joints'],float),np.arange(len(B))-P['lag_arm'])
    V=Viewer(P,world=cam.xml()); np.savez_compressed(os.path.join(O,'masks.npz'),box=masks(V,A,Q,B))
    V.r.close()
    if '--render' in sys.argv:
        import render; render.main(I,O,P,cam,A,Q,B)
if __name__=='__main__': main()
