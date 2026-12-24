"""MuJoCo scene: kinematic arm fingers, flexible strap, hinged door, free box on a table. All object motion is computed by forces."""
import numpy as np, mujoco
from kin import *
DEF=dict(M=1.2,D=.18,cx=-.09,mut=.35,md=.35,rc=.045,phb=.9,fr=.03,damp=.004,T0=.12,phd=.05,wd=.03,muf=2.,L=.030,kb=2e-3,rs=.003,finr=.0065,imp=.998,finb=.003,tor=.002,fext=.004,finw=.009,pa=.7,pinc=0.,ks=800.,irat=50.,ya=-.003,lim=1.0,sol=.006,fdx=0.,fdz=0.,brk=0.)
def quat(R):
    q=np.zeros(4);mujoco.mju_mat2Quat(q,np.asarray(R,float).ravel());return q
def finger_geoms(p,P):
    # capsule-like pads: tip centre and backwards direction, in the frames of the fixed finger (G) and the jaw (J)
    return dict(G=[(np.array([p['fx'],p['fy'],p['fz']]),np.array([.055,.012,-.032]))],
                J=[(np.array([p['ax'],p['ay'],p['az']]),np.array([.015,-.008,-.008]))])
def build(p,P,pose):
    W,H,D=p['W'],p['H'],P['D'];t=.008;zh=p['zDb']+p['hz'];xh=-p['hx']
    yn,yf=-W/2+p['mN'],W/2-p['mF'];hd=(p['zDt']-p['zDb'])/2;th=max(p['th'],.006)
    n=4;l=P['L']/n
    f=lambda *a:' '.join(f'{x:.6g}' for x in np.ravel(a))
    q0=quat(rz(pose[2]))
    # door frame origin at hinge; COM of the tilt-out bin lies behind the hinge plane
    com=np.array([-P['rc']*np.sin(P['phb']),0,P['rc']*np.cos(P['phb'])])
    md=P['md'];I=md*np.array([.0022+.0020,.0016,.0048]);I=np.array([md*.0055,md*.0014,md*.0050])
    links='';close=''
    pitch=f'quat="{f(quat(ry(P["pa"])))}"'
    slide=f'<joint name="stretch" type="slide" axis="1 0 0" stiffness="{P["ks"]}" damping="{P["ks"]*.01}" range="-.001 .015" limited="true" armature=".001"/>'
    for i in range(n):
        pos=(-p['ins']-th/2-xh,P['ya'],p['zDt']-.002-zh) if i==0 else (l,0,0)
        links+=f'<body name="s{i}" pos="{f(pos)}" {pitch if i==0 else ""}>{slide if i==1 else ""}<joint name="sb{i}" type="ball" stiffness="{P["kb"]}" damping="{P["kb"]*.12+3e-6:.3g}" armature="2e-7"/><geom type="capsule" fromto="0 0 0 {l} 0 0" size="{P["rs"]}" mass=".002" priority="2" solref=".004 1" solimp="{P["imp"]} {P["imp"]} .001" friction="{P["muf"]} {P["tor"]} .0002" contype="2" conaffinity="0" rgba="1 1 1 1"/>'
        close+='</body>'
    fr=lambda T:f(T)
    fing=''
    for nme,G in finger_geoms(p,P).items():
        g=''
        for tip,back in G:
            b=tip+(back-tip)*.9;b=b+np.array([0,0,(1 if nme=='G' else -1)*P['pinc']*np.linalg.norm(b-tip)])
            mu=f'friction="{P["muf"]} {P["tor"]} .0002" mass="1"'
            e=(tip-b)/np.linalg.norm(tip-b);yv=np.array([0,1.,0]);yv=yv-e*(yv@e);yv/=np.linalg.norm(yv);RR=np.c_[e,yv,np.cross(e,yv)]
            o=tip+e*P['fext'];c=(o+b)/2;g+=f'<geom type="box" pos="{f(c)}" quat="{f(quat(RR))}" size="{f(np.linalg.norm(o-b)/2,P["finw"],P["finr"])}" contype="2" conaffinity="2" {mu}/>'
            g+=f'<geom type="capsule" fromto="{f(tip+(b-tip)*.05)} {f(b)}" size="{P["finb"]}" contype="1" conaffinity="1" friction=".4 .005 .0001" mass="1"/>'
        fing+=f'<body name="{nme}"><freejoint name="f{nme}"/><inertial pos="0 0 0" mass="60" diaginertia="1 1 1"/>{g}</body>'
    s=P['sol']
    return f'''<mujoco><compiler angle="radian"/><option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" impratio="{P["irat"]}" integrator="implicitfast" iterations="60" tolerance="1e-13"/>
<default><geom solref="{s} 1" condim="4"/></default>
<worldbody><geom name="table" type="plane" pos="0 0 {p['ztab']}" size="2 2 .1" friction="{P['mut']} .005 .0001" contype="4" conaffinity="4"/>
<body name="box" pos="{f(pose[0],pose[1],p['ztab'])}" quat="{f(q0)}"><freejoint name="fb"/>
<inertial pos="{f(P['cx'],0,H*.45)}" mass="{P['M']}" diaginertia="{f(P['M']*(W*W+H*H)/10,P['M']*(D*D+H*H)/10,P['M']*(D*D+W*W)/10)}"/>
<geom name="bottom" type="box" pos="{f(-D/2-.002,0,.004)}" size="{f(D/2-.002,W/2-.004,.004)}" friction="{P['mut']} .005 .0001" contype="4" conaffinity="4" mass="0"/>
<geom name="shelf" type="box" pos="{f(-D/2,0,p['zS']-.005)}" size="{f(D/2,W/2,.004)}" contype="1" conaffinity="1" mass="0"/>
<geom name="lower" type="box" pos="{f(-.01,0,p['zS']/2)}" size="{f(.008,W/2,p['zS']/2)}" contype="1" conaffinity="1" mass="0"/>
<geom name="top" type="box" pos="{f(-D/2,0,H-.004)}" size="{f(D/2,W/2,.004)}" contype="1" conaffinity="1" mass="0"/>
<body name="door" pos="{f(xh,0,zh)}"><joint name="hinge" type="hinge" axis="0 1 0" range="0 {P['lim']}" limited="true" damping="{P['damp']}" frictionloss="{P['fr']}" solreflimit="0.02 1"/>
<inertial pos="{f(com)}" mass="{md}" diaginertia="{f(I)}"/>
<geom name="slab" type="box" pos="{f(-p['ins']-th/2-xh,(yn+yf)/2,p['zDb']+hd-zh)}" size="{f(th/2,(yf-yn)/2,hd)}" contype="1" conaffinity="1" mass="0"/>
{links}{close}</body></body>{fing}</worldbody>
<contact><exclude body1="box" body2="door"/><exclude body1="G" body2="J"/></contact></mujoco>'''
def armpath(p,joints,grip,lag,sub,dt):
    """finger poses and velocities at every physics step, from the recorded joints only"""
    from scipy.interpolate import PchipInterpolator
    n=len(joints);Q=PchipInterpolator(np.arange(n),np.c_[joints,grip],axis=0)
    N=(n-1)*sub+1;qq=Q(np.clip(np.arange(N+1)/sub+lag,0,n-1));out={}
    F=[frames(p,q[:5],q[5]) for q in qq]
    for k in('G','J'):
        R=np.array([f[k][0] for f in F]);x=np.array([f[k][1] for f in F]);v=np.diff(x,axis=0)/dt
        d=np.einsum('nji,njk->nik',R[:-1],R[1:]);w=np.c_[d[:,2,1]-d[:,1,2],d[:,0,2]-d[:,2,0],d[:,1,0]-d[:,0,1]]/2/dt
        out[k]=(np.c_[x[:-1],np.array([quat(r) for r in R[:-1]])],np.c_[v,w])
    return N,out
def simulate(p,P,pose,tr,lag,joints,grip,sub=50,path=None):
    """One forward run. Box and door state per video frame; the finger bodies follow the recording, all else moves by forces."""
    P={**DEF,**P};m=mujoco.MjModel.from_xml_string(build(p,P,pose));d=mujoco.MjData(m);dt=m.opt.timestep
    N,path=path or armpath(p,joints,grip,lag,sub,dt)
    bid={k:mujoco.mj_name2id(m,1,k) for k in('box','s0','s1','s2','s3')};h=m.joint('hinge');hq,hv=h.qposadr[0],h.dofadr[0]
    fin=[(m.joint('f'+k).qposadr[0],m.joint('f'+k).dofadr[0],path[k][0],path[k][1]) for k in('G','J')]
    off=P['fdz'];out=[]
    for i in range(N):
        for a,b,x,v in fin:
            d.qpos[a:a+7]=x[i];d.qpos[a+2]+=off;d.qvel[b:b+6]=v[i]
        ph=d.qpos[hq]
        # catch in the hinge (side panels rubbing past the frame): an internal torque between door and box
        d.qfrc_applied[hv]=-P['T0']*np.exp(-((ph-P['phd'])/P['wd'])**2)
        if i%sub==0:
            mujoco.mj_kinematics(m,d);s3=bid['s3']
            out.append(dict(bR=d.xmat[bid['box']].reshape(3,3).copy(),bx=d.xpos[bid['box']].copy(),o=float(ph),
              strap=np.array([d.xpos[bid[f's{j}']] for j in range(4)]+[d.xpos[s3]+d.xmat[s3].reshape(3,3)[:,0]*P['L']/4]),ncon=d.ncon))
        mujoco.mj_step(m,d)
    return out
