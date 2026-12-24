"""MuJoCo model. The robot follows its recorded motion through stiff springs (the servos); everything else
(box, door, handle loop) is moved only by contact, friction, gravity, the hinge and the door catch."""
import math, numpy as np, mujoco, scene as S
NSEG=4
def quat(R): q=np.zeros(4); mujoco.mju_mat2Quat(q,np.ascontiguousarray(R).ravel()); return q
f_=lambda v:' '.join(f'{x:.7g}' for x in np.atleast_1d(v))
def hand_geo():
    q=S.P['cal']; p=S.P['phys']; r=p['tipr']
    fx=np.array([q['fl'],q['fn'],-q['fb']]); pv=np.array([q['pl'],q['pn'],0])
    return fx,pv,r
def xml(pose):
    b=S.P['box']; p=S.P['phys']; q=S.P['cal']; W,H,D=b['W'],b['H'],b['D']; lo,hi=map(np.array,S.door_lohi()); pin=np.array([b['xp'],0,b['zp']])
    fx,pv,r=hand_geo(); L=p['hlen']/NSEG; hx=np.array([b['x0'],p['hy'],p['hz']])
    m=p['mb']; I=lambda m,a,c: m*(a*a+c*c)/12
    dc=(lo+hi)/2-pin; dh=(hi-lo)/2
    ab=p['abal']; r_=p['dr']; com=np.array([np.sin(ab),0,np.cos(ab)])*r_; md=p['md']; Iy=md*p['dk']**2
    seg=''; 
    for i in range(NSEG):
        ref=p['hdroop'] if i==0 else p['hbend']
        seg+=f'<body name="h{i}" pos="{f_(hx-pin if i==0 else [-L,0,0])}"><joint name="hy{i}" type="hinge" axis="0 -1 0" springref="{f_(np.degrees(ref))}" stiffness="{p["hk"]}" damping="{p["hd"]}" armature="2e-6"/><joint name="hz{i}" type="hinge" axis="0 0 1" stiffness="{p["hk"]}" damping="{p["hd"]}" armature="2e-6"/>'
        if i==0: seg+=f'<joint name="hx" type="hinge" axis="1 0 0" stiffness="{p["hk"]}" damping="{p["hd"]}" armature="2e-6"/>'
        seg+=f'<inertial pos="{-L/2} 0 0" mass=".0015" diaginertia="2e-7 2e-7 2e-7"/><geom name="hg{i}" class="loop" type="box" pos="{f_(-L/2)} 0 0" size="{f_(L/2)} {p["ht"]} {p["hh"]}"/>'
    seg+='</body>'*NSEG
    def fing(tip,root,cls):
        d=(tip-root)/np.linalg.norm(tip-root); a=tip-d*r; mid=a-d*.045
        # flat (toothed) pad at the tip, round and thicker towards the root
        z=np.array([0,0,1.]); R=np.stack([d,np.cross(z,d),z],1); c=tip-d*p['padl']
        return (f'<geom name="{cls}pad" class="{cls}" type="box" pos="{f_(c)}" quat="{f_(quat(R))}" size="{p["padl"]} {r} {p["padw"]}"/>'
                f'<geom class="{cls}" type="capsule" fromto="{f_(np.r_[mid-d*.004+np.array([0,(.006 if cls=="mov" else -.006),0]),root])}" size="{r*1.6}"/>')
    fr=np.array([q['pl']+.01,q['fn']-.012,-q['fb']])
    return f'''<mujoco><option timestep="{p['dt']}" gravity="0 0 -9.81" cone="elliptic" impratio="{p['impratio']}" integrator="implicitfast" iterations="30"/>
<compiler angle="degree" autolimits="true"/>
<default><geom contype="0" conaffinity="0" solref=".006 1" solimp=".9 .98 .001"/>
<default class="loop"><geom contype="2" conaffinity="4" friction="{p['mug']} .003 .0001" condim="4"/></default>
<default class="fix"><geom contype="4" conaffinity="10" friction="{p['mug']} .003 .0001" condim="4"/></default>
<default class="mov"><geom contype="4" conaffinity="10" friction="{p['mug']} .003 .0001" condim="4"/></default>
<default class="wood"><geom contype="8" conaffinity="4" friction="{p['muw']} .003 .0001"/></default></default>
<worldbody>
<geom name="table" type="plane" size="3 3 .1" contype="1" conaffinity="1" friction="{p['mut']} .003 .0001"/>
<body name="box" pos="{f_([pose[0],pose[1],0])}" quat="{f_(quat(S.rz(pose[2])))}"><freejoint/>
<inertial pos="{f_([p['xc'],p['yc'],p['zc']])}" mass="{m}" diaginertia="{f_([I(m,W,H),I(m,.2,H),I(m,W,.2)])}"/>
<geom name="foot" type="box" contype="1" conaffinity="1" friction="{p['mut']} .003 .0001" pos="{f_([p['fd']/2,0,b['t']/2])}" size="{f_([p['fd']/2,p['fw'],b['t']/2])}"/>
<geom class="wood" type="box" pos="{f_([D/2,0,H-b['t']/2])}" size="{f_([D/2,W/2,b['t']/2])}"/>
<body name="door" pos="{f_(pin)}"><joint name="hinge" type="hinge" axis="0 -1 0" range="0 {np.degrees(p['amax'])}" damping="{p['ddamp']}" frictionloss="{p['dfric']}" solreflimit="{p['stopt']} {p['stopz']}" solimplimit=".9 .99 .002"/>
<inertial pos="{f_(com)}" mass="{md}" diaginertia="{f_([Iy*1.3,Iy,Iy*1.3])}"/>
<geom name="slab" class="wood" type="box" pos="{f_(dc)}" size="{f_(dh)}"/>
{seg}</body></body>
<body name="hand" gravcomp="1"><freejoint/><inertial pos=".08 0 0" mass=".3" diaginertia="2e-3 2e-3 2e-3"/>
{fing(fx,fr,'fix')}
<body name="jaw" pos="{f_(pv)}" gravcomp="1"><joint name="jaw" type="hinge" axis="0 0 1" damping=".02" armature=".001"/><inertial pos=".05 0 0" mass=".05" diaginertia="2e-5 6e-5 6e-5"/>
{fing(np.array([q['ml'],0,-q['fb']]),np.array([.0,.0,-q['fb']]),'mov')}</body></body>
</worldbody>
<actuator><position name="jaw" joint="jaw" kp="{p['jkp']}" kv="{p['jkv']}" forcerange="-{p['jmax']} {p['jmax']}"/></actuator></mujoco>'''
def hand_target(robot,t):
    q=S.fk(S.joints_at(robot,t)); return q['W'],q['H']
class Sim:
    def __init__(s,robot,pose):
        s.robot=robot; s.p=p=S.P['phys']; s.m=mujoco.MjModel.from_xml_string(xml(pose)); s.d=mujoco.MjData(s.m)
        m=s.m; j=lambda n:mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n); B=lambda n:mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,n)
        s.bx,s.dr,s.hd=B('box'),B('door'),B('hand'); s.hb=[B(f'h{i}') for i in range(NSEG)]
        s.qh=m.jnt_qposadr[j('hinge')]; s.vh=m.jnt_dofadr[j('hinge')]; s.qj=m.jnt_qposadr[j('jaw')]
        s.qf=m.jnt_qposadr[m.body_jntadr[s.hd]]; s.vf=m.jnt_dofadr[m.body_jntadr[s.hd]]
        s.qloop=[m.jnt_qposadr[j(f'hy{i}')] for i in range(NSEG)]
        # recorded path of the hand on a fine grid (smooth interpolation between the 10 Hz samples)
        T=robot['t']; dt=p['dt']; s.n=int(round((T[-1]-T[0])/dt))+1
        from scipy.interpolate import PchipInterpolator
        J=np.c_[robot['joints'],robot['gripper']]; tt=np.clip(T[0]+np.arange(s.n+1)*dt-p['lag']*.1,T[0],T[-1]); JJ=PchipInterpolator(T,J)(tt)
        k=max(1,int(.01/dt)); ks=np.arange(0,s.n+k+1,k); ks=np.minimum(ks,s.n); W=[];Q=[]
        for i in ks:
            f=S.fk(JJ[i]); W.append(f['W']); Q.append(f['H'])
        from scipy.spatial.transform import Rotation as Ro, Slerp
        g=np.arange(len(ks))*k; x=np.arange(s.n+1); s.tW=np.stack([np.interp(x,g,np.array(W)[:,i]) for i in range(3)],1)
        s.tR=Slerp(g,Ro.from_matrix(np.array(Q)))(x).as_matrix(); s.g=np.radians(np.degrees(S.P['cal']['mn0']+S.P['cal']['mg']*JJ[:,5]))
        d=s.d; d.qpos[s.qf:s.qf+3]=s.tW[0]; d.qpos[s.qf+3:s.qf+7]=quat(s.tR[0]); d.qpos[s.qj]=s.g[0]
        d.qpos[s.qloop[0]]=p['hdroop']
        for a in s.qloop[1:]: d.qpos[a]=p['hbend']
        mujoco.mj_forward(m,d)
    def run(s,every=None):
        p=s.p; m,d=s.m,s.d; dt=p['dt']; T=s.robot['t']; fr=np.round((T-T[0])/dt).astype(int); out=[]; nx=0
        K,Dm,Kr,Dr=p['K'],p['Dm'],p['Kr'],p['Dr']; la,lt,g=p['la'],p['latch'],(s.g-p['squeeze']).tolist(); hd,vf,vh,qh,bx=s.hd,s.vf,s.vh,s.qh,s.bx
        V=np.vstack([np.diff(s.tW,axis=0),np.zeros((1,3))])/dt; Rn=np.concatenate([s.tR[1:],s.tR[-1:]])
        Wt=.5*sum(np.cross(s.tR[:,:,c],Rn[:,:,c]) for c in range(3))/dt      # speed of the recorded turn
        tW,tR,V,Wt=s.tW.tolist(),s.tR.tolist(),V.tolist(),Wt.tolist(); xm,xp,xi,qv,xf=d.xmat[hd],d.xpos[hd],d.xipos[hd],d.qvel[vf:vf+6],d.xfrc_applied[hd]
        for i in range(s.n+1):
            while nx<len(fr) and i>=fr[nx]:
                out.append(s.state()); nx+=1
            if nx>=len(fr): break
            # servos: springs that pull the hand to the recorded pose
            r=xm.tolist(); x=xp.tolist(); y=xi.tolist(); v=qv.tolist(); T_=tR[i]; w=tW[i]; vt=V[i]; wt=Wt[i]
            F=[K*(w[c]-x[c])+Dm*(vt[c]-v[c]) for c in(0,1,2)]; E=[0.,0.,0.]
            for c in(0,1,2):
                a0,a1,a2=r[c],r[3+c],r[6+c]; b0,b1,b2=T_[0][c],T_[1][c],T_[2][c]
                E[0]+=a1*b2-a2*b1; E[1]+=a2*b0-a0*b2; E[2]+=a0*b1-a1*b0
            M=[Kr*.5*E[c]+Dr*(wt[c]-(r[3*c]*v[3]+r[3*c+1]*v[4]+r[3*c+2]*v[5])) for c in(0,1,2)]
            l=[x[c]-y[c] for c in(0,1,2)]
            xf[:]=(F[0],F[1],F[2],M[0]+l[1]*F[2]-l[2]*F[1],M[1]+l[2]*F[0]-l[0]*F[2],M[2]+l[0]*F[1]-l[1]*F[0])
            d.ctrl[0]=g[i]
            # door catch: a force between door and box that dies out over the first degrees
            a=max(float(d.qpos[qh]),0.)/la; d.qfrc_applied[vh]=-lt*math.exp(-a*a)
            mujoco.mj_step(m,d)
        return out
    def state(s):
        d=s.d; return dict(o=d.xpos[s.bx].copy(),R=d.xmat[s.bx].reshape(3,3).copy(),a=float(d.qpos[s.qh]),
          hW=d.xpos[s.hd].copy(),hR=d.xmat[s.hd].reshape(3,3).copy(),jaw=float(d.qpos[s.qj]),
          loop=[(d.xpos[b].copy(),d.xmat[b].reshape(3,3).copy()) for b in s.hb],ncon=d.ncon)
