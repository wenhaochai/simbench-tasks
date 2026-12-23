"""Rigid-body simulation in MuJoCo. The arm joints follow robot.npz (kinematic, very heavy); the foam is a free body
that only feels gravity, the table and contact with the robot."""
import numpy as np, mujoco
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as R
from scene import *
PAR=dict(mass=0.10974,mu_t=0.61277,mu_r=0.76189,tc=0.012149,damp=1.0,mu_tor=0.0055957,dt=0.002,comz=0.054008,comy=-0.0025777,imp=0.95,kf=818.73,mf=0.1,zf=2.0462,flex=0.035726,ax=5.1519,tcr=0.0095264)
def xml(par):
    q=lambda M:' '.join(f'{x:.7f}' for x in R.from_matrix(M).as_quat()[[3,0,1,2]])
    v=lambda a:' '.join(f'{x:.6f}' for x in np.ravel(a))
    assets=[];foam=foam_parts();solf,solr=(f'solref="{c} {par["damp"]}" solimp="{par["imp"]-.05} {par["imp"]} 0.002"' for c in (par["tc"],par["tcr"] or par["tc"]))
    def geoms(parts,name,extra):
        s='';sol=solr if name[0] in 'lr' else solf
        for i,p in enumerate(parts):
            if not p.hit: continue
            if p.tag=='foam':                             # axis-aligned block
                a,b=p.v.min(0),p.v.max(0);s+=f'<geom name="{name}_{i}" type="box" pos="{v((a+b)/2)}" size="{v((b-a)/2)}" {extra} {sol}/>';continue
            m=f'{name}_{i}';assets.append(f'<mesh name="{m}" vertex="{v(p.v)}"/>');s+=f'<geom name="{m}" type="mesh" mesh="{m}" {extra} {sol}/>'
        return s
    arms=''
    for s in 'lr':
        P=robot_parts(s);M=R.from_euler('z',LYAW[0]).as_matrix() if s=='l' else rot_base();b=LBASE if s=='l' else RBASE[1:4]
        arms+=f'<body name="{s}b" pos="{v(b)}" quat="{q(M)}" gravcomp="1">'
        for i in range(6):
            g=geoms([p if p.body==f'{s}{i}' else Part(p.body,p.v,p.f,p.col) for p in P],f'{s}{i}',f'mass="0" contype="2" conaffinity="1" friction="{par["mu_r"]} {par["mu_tor"]} 0.0001" condim="4" priority="1"')
            arms+=f'<body name="{s}{i}" pos="{v(OFF[i])}" gravcomp="1"><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/><joint name="{s}{i}" axis="{v(AX[i])}" armature="10000"/>{g}'
        w=lambda k:2*par['zf']*np.sqrt(k*par['mf'])                # the fingers flex a little against the hand (springs, damped)
        g=geoms([p if p.body==f'{s}6' else Part(p.body,p.v,p.f,p.col) for p in P],f'{s}6',f'mass="0" contype="2" conaffinity="1" friction="{par["mu_r"]} {par["mu_tor"]} 0.0001" condim="4" priority="1"')
        arms+=f'<body name="{s}6" gravcomp="1"><inertial pos=".1 0 0" mass="{par["mf"]}" diaginertia="1e-4 1e-4 1e-4"/>'
        for a,k in (('1 0 0',par['ax']*par['kf']),('0 1 0',par['kf']),('0 0 1',par['kf'])): arms+=f'<joint type="slide" axis="{a}" stiffness="{k}" damping="{w(k)}" limited="true" range="{-par['flex']} {par['flex']}" solreflimit="0.008 1.5"/>'
        arms+=g+'</body>'+'</body>'*7
    m=par['mass'];I=m/12*np.array([L*L+H*H,W*W+H*H,W*W+L*L])*1.15
    f=geoms(foam,'f',f'contype="1" conaffinity="3" friction="{par["mu_t"]} {par["mu_tor"]} 0.0001" condim="4"')
    return f'''<mujoco><compiler angle="radian" inertiafromgeom="false"/><option timestep="{par['dt']}" integrator="implicitfast" cone="elliptic" impratio="5"/>
<asset>{''.join(assets)}</asset><worldbody>
<geom name="table" type="plane" size="3 3 .1" pos="0 0 {ZT}" contype="1" conaffinity="1" friction="{par['mu_t']} {par['mu_tor']} 0.0001" condim="4" {solf}/>
{arms}<body name="foam"><freejoint name="foam"/><inertial pos="0 {par['comy']} {par['comz']}" mass="{m}" diaginertia="{v(I)}"/>{f}</body></worldbody></mujoco>'''
def simulate(rob,start,par=None):
    """start = x, y, yaw of the box, flat on the table. Returns {body: (frames,3),(frames,3,3)} at the image times."""
    par={**PAR,**(par or {})};m=mujoco.MjModel.from_xml_string(xml(par));d=mujoco.MjData(m)
    t=rob['t'];Q=PchipInterpolator(t,np.hstack([rob['joints_left'],rob['joints_right']]));V=Q.derivative()
    ja=[m.joint(f'{s}{i}').id for s in 'lr' for i in range(6)];qa=m.jnt_qposadr[ja];va=m.jnt_dofadr[ja]
    fa=m.jnt_qposadr[m.joint('foam').id];names=[f'{s}{i}' for s in 'lr' for i in 'b0123456']+['foam'];ids=[m.body(n).id for n in names]
    dt=par['dt'];ts=np.clip(t-LAG,t[0],None);n=int(round((ts[-1]-t[0])/dt));k=0
    T=np.clip(t[0]+np.arange(n+2)*dt,t[0],t[-1]);QQ=Q(T);VV=V(T)
    d.qpos[qa]=QQ[0];d.qpos[fa:fa+7]=[start[0],start[1],ZT,np.cos(start[2]/2),0,0,np.sin(start[2]/2)]
    P=np.zeros((len(t),len(ids),3));M=np.zeros((len(t),len(ids),3,3))
    for s in range(n+1):
        d.qpos[qa]=QQ[s];d.qvel[va]=VV[s]                 # only the robot is driven
        while k<len(t) and T[s]>=ts[k]-dt/2:
            mujoco.mj_kinematics(m,d);P[k]=d.xpos[ids];M[k]=d.xmat[ids].reshape(-1,3,3);k+=1
        if k==len(t): break
        mujoco.mj_step(m,d)
    return {a:(P[:,i],M[:,i]) for i,a in enumerate(names)}
