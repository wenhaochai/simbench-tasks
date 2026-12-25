"""Rigid-body simulation of block, table and gripper (MuJoCo). Units: m, s, kg, robot frame."""
import numpy as np, mujoco
from scipy.interpolate import PchipInterpolator

# ---- geometry and material constants, fitted on the dev videos (see NOTES.md) ----
PAR=dict(w=.0365,h=.0415,z0=-.1238,      # block across flats, height, table height (z measured from the palm mark)
         yf=-0.0099,yl=0.0425,ft=0.0138,tp=0.0024,sb=0.0038,       # finger: front edge y, depth, width; plate width, set-back of the body
         zb=-.1174,fh=.045,              # finger tip z at the holding opening, finger pad height
         inset=0.00136,                    # soft pads stand out of the metal finger by this much
         mass=.035,mu_t=0.298,mu_f=0.366,mu_tor=0.0061,rb=0.651,crown=.00015,
         kf=11800.,fmax=25.,kz=20000.,fzmax=40.,mf=.15,       # finger drive: stiffness N/m, force limit N (across and vertical), moving mass kg
         yv=-.002,lag=0.109,tick=.1487,dt=.001,rc=0.0038)

# ---- finger linkage of the xArm gripper (parallel four-bar) ----
def theta(g): return (8.5-np.asarray(g,float))/10
def lateral(g): t=theta(g); return .0082+.035465*np.cos(t)-.042039*np.sin(t)      # half opening
def drop(g):  t=theta(g); return -(.035465*np.sin(t)+.042039*np.cos(t))
G_REF=3.37
def tip_dz(g): return drop(g)-drop(G_REF)                                         # tip height change with opening

# ---- true time of each state row: the log holds the last value of a slower clock ----
def _rough(s,t):
    v=np.diff(s,axis=0)/np.diff(t)[:,None]; a=np.linalg.norm(np.diff(v,axis=0),axis=1); return np.sqrt(a*a+1e-4).sum()
def row_times(t,xyz,T):
    t=np.asarray(t,float)
    if len(t)<4: return t.copy()
    best=(_rough(xyz,t)*.9,t.copy())          # keep the given times unless the clock model is clearly smoother
    for ph in np.arange(0,T,.002):
        u=np.floor((t+ph)/T+1e-9)*T-ph
        if np.any(np.diff(u)<=1e-6): continue
        c=_rough(xyz,u)
        if c<best[0]: best=(c,u)
    return best[1]

class Motion:
    """robot joint targets as smooth functions of image time"""
    def __init__(s,t,state,P=PAR):
        s.t=np.asarray(t,float); xyz=state[:,:3]*.1; g=np.clip(state[:,6],-.5,8.5)
        s.rt=row_times(s.t,xyz,P['tick']); s.lag=P['lag'] if not np.array_equal(s.rt,s.t) else P['lag']-.05
        rt=s.rt
        s.f=PchipInterpolator(rt,np.c_[xyz,g],axis=0); s.lo,s.hi=rt[0],rt[-1]
    def __call__(s,t): return s.f(np.clip(np.asarray(t)-s.lag,s.lo,s.hi))

def hex_vertices(w,h):
    r=w/np.sqrt(3); a=np.pi/6+np.arange(6)*np.pi/3; x=np.c_[r*np.cos(a),r*np.sin(a)]
    return np.r_[np.c_[x,np.full(6,-h/2)],np.c_[x,np.full(6,h/2)]]

def model(P):
    # The full prism meets the fingers and, when tilted, the table. Lying flat it rests on a slightly crowned
    # base (inner hexagon), so that the friction torque is that of spread pressure and not of six corners.
    S=lambda X:' '.join('%.7f'%v for v in X.ravel())
    V=hex_vertices(P['w'],P['h']); U=V.copy(); U[:6,2]+=P['crown']; U[6:,2]-=P['crown']; I=V*[P['rb'],P['rb'],1]
    fh=P['fh']/2; y1=P['yf']+P['yl']
    def slab(s,x0,x1,y0,rc):
        # upright box with rounded edges, made of two boxes and four cylinders
        hx=(x1-x0)/2; hy=(y1-y0)/2; rc=min(rc,hx*.95); cx=s*(x0+x1)/2; cy=(y0+y1)/2; g=[]
        for sx,sy in ((hx-rc,hy),(hx,hy-rc)):
            if sx>1e-4: g.append(f'<geom class="f" type="box" size="{sx:.5f} {sy:.5f} {fh:.5f}" pos="{cx:.5f} {cy:.5f} {fh:.5f}"/>')
        for a in (-1,1):
            for b in (-1,1): g.append(f'<geom class="f" type="cylinder" size="{rc:.5f} {fh:.5f}" pos="{cx+a*(hx-rc):.5f} {cy+b*(hy-rc):.5f} {fh:.5f}"/>')
        return g
    def finger(n,s):
        # inner plate that carries the pad, and the finger body set back behind its front edge
        g=slab(s,0,P['tp'],P['yf'],.001)+slab(s,P['tp']-.0005,P['ft'],P['yf']+P['sb'],P['rc'])
        return f'''<body name="{n}" pos="0 0 0" gravcomp="1"><inertial pos="0 0 0" mass="{P['mf']}" diaginertia="1e-3 1e-3 1e-3"/>
          <joint name="{n}x" type="slide" axis="1 0 0" damping="{2*np.sqrt(P['kf']*P['mf']):.4f}"/><joint name="{n}z" type="slide" axis="0 0 1" damping="{2*np.sqrt(P['kz']*P['mf']):.4f}"/>{''.join(g)}</body>'''
    xml=f'''<mujoco><option timestep="{P['dt']}" gravity="0 0 -9.81" cone="elliptic" impratio="20" integrator="implicitfast" noslip_iterations="20" iterations="100" tolerance="1e-10"><flag multiccd="enable"/></option>
    <default><geom solref="0.004 1" solimp="0.95 0.99 0.0005"/><default class="f"><geom contype="1" conaffinity="2" condim="4" friction="{P['mu_f']} {P['mu_tor']} 0.0001" priority="1"/></default></default>
    <asset><mesh name="hex" vertex="{S(U)}"/><mesh name="base" vertex="{S(I)}"/></asset>
    <worldbody>
      <geom name="table" type="plane" size="2 2 .1" pos="0 0 {P['z0']}" contype="5" conaffinity="2" condim="3" friction="{P['mu_t']} {P['mu_tor']} 0.0001" priority="1"/>
      <body name="block"><freejoint name="blockj"/><geom name="block" type="mesh" mesh="hex" mass="{P['mass']}" contype="2" conaffinity="1" condim="4"/><geom name="base" type="mesh" mesh="base" mass="0" contype="2" conaffinity="4" condim="3"/></body>
      <body name="hand" gravcomp="1"><inertial pos="0 0 0" mass="1000" diaginertia="10 10 10"/>
        <joint name="hx" type="slide" axis="1 0 0"/><joint name="hy" type="slide" axis="0 1 0"/><joint name="hz" type="slide" axis="0 0 1"/>
        <geom class="f" type="box" size=".052 .03 .045" pos="0 .026 -.012"/>
        {finger('L',-1)}{finger('R',1)}
      </body>
    </worldbody></mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)

def simulate(motion,times,start,P=PAR,trace=None):
    """start=(x,y,yaw) of the resting block. Returns the block pose and finger pose at every requested time.
    The recorded motion sets only the robot joints; the block has a free joint and is never written after t=0."""
    m=model(P); d=mujoco.MjData(m); dt=m.opt.timestep
    q=lambda n:m.jnt_qposadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n)]
    v=lambda n:m.jnt_dofadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n)]
    b=q('blockj'); d.qpos[b:b+7]=[start[0],start[1],P['z0']+P['h']/2,np.cos(start[2]/2),0,0,np.sin(start[2]/2)]
    hq=[q(n) for n in ('hx','hy','hz')]; hv=[v(n) for n in ('hx','hy','hz')]
    Lx,Lz,Rx,Rz=(q(n) for n in ('Lx','Lz','Rx','Rz')); vLx,vLz,vRx,vRz=(v(n) for n in ('Lx','Lz','Rx','Rz'))
    n=int(round((times[-1]-times[0])/dt))+1; tt=times[0]+np.arange(n+1)*dt; M=motion(tt)
    X=M[:,:3]; lat=lateral(M[:,3])-P['inset']; dz=P['zb']+tip_dz(M[:,3])
    Xv=np.gradient(X,dt,axis=0); lv=np.gradient(lat,dt); zv=np.gradient(dz,dt)
    d.qpos[hq]=X[0]; d.qpos[Lx]=-lat[0]; d.qpos[Rx]=lat[0]; d.qpos[Lz]=d.qpos[Rz]=dz[0]
    out=[]; nxt=0
    for k in range(n+1):
        # robot bodies follow the recorded motion (position and speed)
        d.qpos[hq]=X[k]; d.qvel[hv]=Xv[k]
        # finger drives: springs to the recorded finger position (side and height), each with a force limit
        for jq,jv,g,gv,ks,fm in ((Lx,vLx,-lat[k],-lv[k],P['kf'],P['fmax']),(Rx,vRx,lat[k],lv[k],P['kf'],P['fmax']),
                                 (Lz,vLz,dz[k],zv[k],P['kz'],P['fzmax']),(Rz,vRz,dz[k],zv[k],P['kz'],P['fzmax'])):
            f=np.clip(ks*(g-d.qpos[jq]),-fm,fm); d.qfrc_applied[jv]=f+m.dof_damping[jv]*gv*(abs(f)<fm)
        if nxt<len(times) and tt[k]>=times[nxt]-dt/2:
            out.append(np.r_[d.qpos[b:b+7],X[k],d.qpos[Lx],d.qpos[Rx],d.qpos[Lz],M[k,3],d.qpos[Rz]]); nxt+=1
            if trace is not None: trace.append([(float(c.dist),mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,m.geom_bodyid[c.geom1])) for c in d.contact])
        if nxt>=len(times): break
        mujoco.mj_step(m,d)
    while len(out)<len(times): out.append(out[-1])
    return np.array(out)
