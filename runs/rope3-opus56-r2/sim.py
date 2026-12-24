"""python sim.py IN OUT [--render] : rope pick-and-place simulator (MuJoCo rigid-body rope chain + friction contact)."""
import os,sys
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np, mujoco, cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import robot as rb, rope
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as R

Q=dict(dt=.0015,lag=0.05674,         # s; the video lags the joint log
  r=0.003005,rk=0.008035,rt=.0048,    # collision radii: rope, knot, frayed tail
  m_rope=.009,m_bead=0.009878,      # kg
  EI=7.985e-05,knotEI=5.458,damp=0.02732,  # bending stiffness N m^2, knots stiffer, damping = damp*stiffness
  mu_f=0.8616,mu_t=0.6279,mu_b=0.1555,   # friction finger, table, bead
  tors=.004,kf=3.946e+04,bf=397.3,grip=-0.4122,rest=0.7869,hole=.0064,hbp=.0045,dx=0.002846,dy=-0.001666,dz=-0.004759)

def build(s,X,sb,q=Q,sc=1.):
    """rope chain through the points X(s), bead threaded on it; fingers as kinematic convex bodies"""
    K,L=rope.layout(); N=rope.N; sn=np.linspace(0,L,N+1); V=np.c_[[np.interp(sn,s,X[:,k]) for k in range(3)]].T
    seg=np.linalg.norm(np.diff(V,axis=0),axis=1); l=L/N*sc; mid=(sn[1:]+sn[:-1])/2
    ismk=[int(np.abs(mid-k).argmin()) for k in K]
    # orientations: local x along the segment, minimal twist
    T=np.diff(V,axis=0)/seg[:,None]; rot=[]
    y=np.cross([0,0,1.],T[0]); y/=np.linalg.norm(y)
    for t in T:
        y=y-t*(y@t); y/=np.linalg.norm(y); rot.append(np.c_[t,y,np.cross(t,y)])
    qs=lambda M:' '.join('%.7g'%v for v in R.from_matrix(M).as_quat()[[3,0,1,2]]); st=lambda v:' '.join('%.7g'%x for x in v)
    den=q['m_rope']/L; x=[]
    k0=q['EI']/l
    def geom(i):
        r=q['rt'] if (mid[i]<K[0] or mid[i]>K[3]) else q['r']
        g=f'<geom name="r{i}" type="capsule" fromto="0 0 0 {l:.6g} 0 0" size="{r}" mass="{den*l:.6g}" class="rope"/>'
        if i in ismk:
            c=(K[ismk.index(i)]-sn[i])*sc
            g+=f'<geom name="k{i}" type="ellipsoid" pos="{c:.6g} 0 0" size="{q["rk"]*.95:.6g} {q["rk"]} {q["rk"]*.9:.6g}" mass="{den*l*1.5:.6g}" class="rope"/>'
        return g
    body=''
    for i in range(N):
        if i==0: body+=f'<body name="b0" pos="{st(V[0])}" quat="{qs(rot[0])}"><freejoint name="root"/>'+geom(0)
        else:
            near=min(abs(sn[i]-k) for k in K); f=q['knotEI'] if near<.008 else 1.
            f*=2. if (sn[i]<K[0] or sn[i]>K[3]) else 1.
            body+=f'<body name="b{i}" pos="{l:.7g} 0 0" quat="{qs(rot[i-1].T@rot[i])}"><joint name="j{i}" type="ball" stiffness="{k0*f:.6g}" damping="{k0*f*q["damp"]:.6g}" armature="1e-7"/>'+geom(i)
    body+='</body>'*N
    # bead: 8 boxes round a hole
    kb=int(np.clip(np.searchsorted(sn,sb)-1,0,N-1)); c=V[kb]+(sb-sn[kb])*T[kb]; c=c+np.array([0,0,max(0,rope.P['ro']+.0003-c[2])]); M=rot[kb]
    ho,hi=rope.P['ro'],q['hole']; w=(ho-hi)/2; rm=(ho+hi)/2; b=''
    for a in np.arange(8)*np.pi/4:
        b+=f'<geom type="box" class="bead" size="{q["hbp"]} {ho*np.tan(np.pi/8)*.93:.6g} {w:.6g}" pos="0 {rm*np.cos(a):.6g} {rm*np.sin(a):.6g}" quat="{qs(R.from_euler("x",a-np.pi/2).as_matrix())}" mass="{q["m_bead"]/8}"/>'
    ex=''.join(f'<exclude body1="b{i}" body2="b{j}"/>' for i in range(N) for j in range(i+1,min(N,i+4)))
    use=[i for i,p in enumerate(rb.PARTS) if p[0]>=5 and 'mark' not in p[1]]
    mesh=''.join(f'<mesh name="m{i}" vertex="{st(rb.PARTS[i][2].ravel())}"/>' for i in use); arm=['','']
    for i in use: arm[rb.PARTS[i][0]-5]+=f'<geom type="mesh" mesh="m{i}" class="arm" name="a{i}"/>'
    arms=''.join(f'<body name="arm{k}" gravcomp="1" pos="0 0 {1+k}"><freejoint name="f{k}"/><inertial pos="0 0 0" mass="1e4" diaginertia="1e3 1e3 1e3"/>{arm[k]}</body>' for k in(0,1))
    fr=lambda m:f'friction="{m} {q["tors"]} .0001"'
    xml=f'''<mujoco><option timestep="{q['dt']}" integrator="Euler" cone="elliptic" impratio="5" iterations="60" density="1.2" viscosity="1.8e-5"><flag multiccd="enable"/></option>
<compiler angle="radian" inertiafromgeom="auto" boundmass="1e-5" boundinertia="1e-9"/><size memory="50M"/>
<default><default class="rope"><geom {fr(q['mu_t'])} priority="1" solref=".004 1" condim="4" contype="1" conaffinity="7"/></default>
<default class="bead"><geom {fr(q['mu_b'])} priority="2" solref=".004 1" condim="4" contype="2" conaffinity="5"/></default>
<default class="arm"><geom {fr(q['mu_f'])} priority="3" solref="-{q['kf']} -{q['bf']}" solimp=".95 .99 .001" condim="6" contype="4" conaffinity="3"/></default></default>
<asset>{mesh}</asset><worldbody><geom name="table" type="plane" size="2 2 .1" friction="{q['mu_t']} .003 .0001" contype="4" conaffinity="3"/>
{body}<body name="bead" pos="{st(c)}" quat="{qs(M)}"><freejoint/>{b}</body>{arms}</worldbody><contact>{ex}</contact></mujoco>'''
    m=mujoco.MjModel.from_xml_string(xml)
    for i in range(1,N):   # relaxed shape: a share `rest` of the bends seen in the first frame, the remainder straight
        a=m.jnt_qposadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,f'j{i}')]
        m.qpos_spring[a:a+4]=R.from_rotvec(-(1-q['rest'])*R.from_matrix(rot[i-1].T@rot[i]).as_rotvec()).as_quat()[[3,0,1,2]]
    return m

class Arm:
    """recorded joints -> pose and velocity of the two gripper bodies"""
    def __init__(s,t,joints,grip,q=Q):
        s.f=PchipInterpolator(t,np.c_[joints,grip],extrapolate=False); s.t0,s.t1=t[0],t[-1]; s.q=q; s.seg=[]
    def links(s,t):
        v=s.f(np.clip(t,s.t0,s.t1)); F=rb.frames(v[:5],v[5]-s.q['grip']); 
        o=np.array([s.q['dx'],s.q['dy'],s.q['dz']]); return [(M,p+o) for M,p in F]   # residual calibration offset of the arm
    def pose(s,t): F=s.links(t); return F[5],F[6]

def simulate(s,X,sb,t,joints,grip,q=Q,settle=.4,hook=None,sc=None):
    """one forward run; returns node positions (frames,N+1,3), bead pose"""
    sc=np.linalg.norm(np.diff(X,axis=0),axis=1).sum()/rope.layout()[1] if sc is None else sc; m=build(s,X,sb,q,sc); d=mujoco.MjData(m); arm=Arm(t,joints,grip,q); dt=q['dt']; N=rope.N
    ids=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,f'f{k}') for k in(0,1)]; qa=[m.jnt_qposadr[i] for i in ids]; va=[m.jnt_dofadr[i] for i in ids]
    bi=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,n) for n in[f'b{i}' for i in range(N)]+['bead']]; L=rope.layout()[1]
    cur=[None]
    def drive(tm):
        # prescribed motion of the robot bodies only: pose now, velocity to reach the pose 5 steps later
        A=cur[0] or arm.pose(tm); B=arm.pose(tm+h); cur[0]=B
        for k in(0,1):
            (M0,p0),(M1,p1)=A[k],B[k]
            d.qpos[qa[k]:qa[k]+3]=p0; d.qpos[qa[k]+3:qa[k]+7]=R.from_matrix(M0).as_quat()[[3,0,1,2]]
            d.qvel[va[k]:va[k]+3]=(p1-p0)/h; d.qvel[va[k]+3:va[k]+6]=R.from_matrix(M0.T@M1).as_rotvec()/h
    out=[];bp=[];bR=[]
    tm=t[0]-q['lag']-settle; rec=t-q['lag']; k=n=0; h=5*dt
    while k<len(t):
        while tm<rec[k]-dt/2:
            if n%5==0: drive(tm)
            mujoco.mj_step(m,d); tm+=dt; n+=1
        mujoco.mj_kinematics(m,d); P=d.xpos[bi[:N]]; end=P[-1]+d.xmat[bi[N-1]].reshape(3,3)[:,0]*L/N*sc
        out.append(np.vstack([P,end])); bp.append(d.xpos[bi[N]].copy()); bR.append(d.xmat[bi[N]].reshape(3,3).copy()); arm.seg.append(d.xmat[bi[:N]].reshape(N,3,3).copy())
        if hook: hook(k,m,d)
        k+=1
    return np.array(out),np.array(bp),np.array(bR),arm

def main():
    import time; T0=time.time()
    I,O=sys.argv[1:3]; os.makedirs(O,exist_ok=True); img=cv2.imread(f'{I}/first.png'); mask=cv2.imread(f'{I}/mask_rope.png',0)>127; r=np.load(f'{I}/robot.npz')
    x,s,X,c,_=rope.fit(img,mask); t=r['t'].astype(float)
    P,bp,bR,arm=simulate(s,X,x[-1],t,r['joints'].astype(float),r['gripper'].astype(float))
    import render
    M=render.masks(P,bp,bR,[arm.links(v-Q['lag']) for v in t]); np.savez_compressed(f'{O}/masks.npz',rope=M); print('masks',time.time()-T0,flush=True)
    if '--render' in sys.argv: render.videos(O,img,P,bp,bR,arm,t-Q['lag'],deadline=540-(time.time()-T0)); print('render',time.time()-T0)
if __name__=='__main__': main()
